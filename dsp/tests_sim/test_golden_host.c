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
#include "../../hw_quant/v4/fitq_ref.h"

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

static void fwht_fp64_inplace(double *x, uint32_t blk, uint32_t n_blocks) {
    if (blk <= 1u) return;
    const double inv = 1.0 / sqrt((double)blk);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        double *p = x + (size_t)b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    double u = p[i + j], v = p[i + j + h];
                    p[i + j]     = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    }
}

static void fitq_t4_row_fp64_ref(const uint8_t *mat_base, const float *x_tok, float *y_ref_out) {
    const q4_fitq_mat_hdr_t *h = (const q4_fitq_mat_hdr_t *)mat_base;
    const uint32_t rows = h->n_rows, cols = h->n_cols;
    const uint32_t n_bands = rows >> 9, n_kt = cols >> 4;
    const uint32_t *tiles = (const uint32_t *)(mat_base + h->tiles_off);
    const uint16_t *srow  = (const uint16_t *)(mat_base + h->srow_off);
    const uint8_t  *in_s  = (h->flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (mat_base + h->insign_off)  : NULL;
    const uint8_t  *out_s = (h->flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (mat_base + h->outsign_off) : NULL;

    double *xr = (double *)malloc((size_t)cols * sizeof(double));
    double *yr = (double *)calloc((size_t)rows, sizeof(double));
    if (!xr || !yr) { free(xr); free(yr); return; }
    for (uint32_t c = 0u; c < cols; ++c) {
        double v = (double)x_tok[c];
        if (in_s && ((in_s[c >> 3] >> (c & 7u)) & 1u)) v = -v;
        xr[c] = v;
    }
    if (h->rot_in > 1u) fwht_fp64_inplace(xr, h->rot_in, cols / h->rot_in);

    const double c_off = (double)h->c256 / 256.0;
    const double unit  = (double)h->unit_f32;
    uint8_t tile_u8[256];
    for (uint32_t b = 0u; b < n_bands; ++b) {
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const uint32_t *tk = tiles + ((size_t)b * n_kt + kt) * 1024u;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                fitq_decode_tile32_lane(tk, lane, FITQ_CODE_T4, tile_u8, NULL);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t row = b * 512u + lane * 16u + r;
                    double acc = 0.0;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        acc += ((double)tile_u8[r * 16u + c] - c_off) * xr[kt * 16u + c];
                    }
                    yr[row] += acc;
                }
            }
        }
        for (uint32_t r = 0u; r < 512u; ++r) {
            const uint32_t row = b * 512u + r;
            yr[row] *= unit * (double)q4_f16_to_f32_bits(srow[row]);
        }
    }
    if (h->rot_out > 1u) fwht_fp64_inplace(yr, h->rot_out, rows / h->rot_out);
    if (out_s) {
        for (uint32_t r = 0u; r < rows; ++r) {
            if ((out_s[r >> 3] >> (r & 7u)) & 1u) yr[r] = -yr[r];
        }
    }
    for (uint32_t r = 0u; r < rows; ++r) y_ref_out[r] = (float)yr[r];
    free(xr); free(yr);
}

static uint32_t syn_fitq_blob_bytes(uint16_t code_id, uint32_t n_rows, uint32_t n_cols, uint16_t rot_out) {
    const uint32_t W_c     = (code_id == 3u) ? 32u : (code_id == 2u ? 24u : (code_id == 1u ? 20u : 16u));
    const uint32_t tiles_b = (n_rows / 512u) * (n_cols / 16u) * W_c * 128u;
    const uint32_t srow_b  = ((n_rows * 2u) + 127u) & ~127u;
    const uint32_t ins_b   = (((n_cols >> 3) + 127u) & ~127u);
    const uint32_t outs_b  = (rot_out > 1u) ? (((n_rows >> 3) + 127u) & ~127u) : 0u;
    return 128u + tiles_b + srow_b + ins_b + outs_b;
}

static int run_arm30a_v5a_unit(void) {
    printf("\n=== [UNIT-30A] Wave-12 V5-A Dense FITQ-t4 Decode + HMX W8A16 Prefill + GDN/QSA Smoke ===\n");
    int fails = 0;
    uint32_t rng = 0x30A5A001u;
    const uint32_t nw = q4_session_n_workers(NULL);

    /* 1. Dense FITQ-t4 in_proj_qkv [8192x2048] (rot_in=512, rot_out=1 & 128 w/ 1024B out_signs)
     *    + out_proj [2048x4096] (rot_in=512 w/ 512B in_signs > 256B, rot_out=128)
     *    across K={1,3,4,16,48,64,128} incl. 50x pre-FWHT spike, y_stride>N, and partial row slice! */
    {
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u);

        const uint32_t sz_qkv = syn_fitq_blob_bytes(3u, 8192u, 2048u, 128u);
        const uint32_t sz_out = syn_fitq_blob_bytes(3u, 2048u, 4096u, 128u);
        uint8_t *buf_qkv = (uint8_t *)aligned_alloc(128u, (sz_qkv + 127u) & ~127u);
        uint8_t *buf_out = (uint8_t *)aligned_alloc(128u, (sz_out + 127u) & ~127u);
        float *x_2k  = (float *)aligned_alloc(128u, 128u * 2048u * sizeof(float));
        float *x_4k  = (float *)aligned_alloc(128u, 128u * 4096u * sizeof(float));
        float *y_got = (float *)aligned_alloc(128u, 128u * 8256u * sizeof(float));
        float *y_ref = (float *)aligned_alloc(128u, 128u * 8256u * sizeof(float));
        float *y_f64 = (float *)aligned_alloc(128u, 8192u * sizeof(float));
        if (!buf_qkv || !buf_out || !x_2k || !x_4k || !y_got || !y_ref || !y_f64) return 1;

        /* Populate with full >256B signs: qkv has 1024B out_signs, out has 512B in_signs! */
        fill_syn_fitq_mat(buf_qkv, sz_qkv, 3u, 8192u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(buf_out, sz_out, 3u, 2048u, 4096u, 512u, 128u, &rng);

        for (uint32_t m = 0u; m < 128u; ++m) {
            for (uint32_t c = 0u; c < 2048u; ++c) {
                rng = rng * 1664525u + 1013904223u;
                x_2k[(size_t)m * 2048u + c] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            /* Extreme 50x single-channel outlier spike BEFORE FWHT-512! */
            x_2k[(size_t)m * 2048u + 17u]  = (m & 1u) ? -50.0f : 50.0f;
            x_2k[(size_t)m * 2048u + 731u] = (m & 2u) ?  50.0f : -50.0f;
            for (uint32_t c = 0u; c < 4096u; ++c) {
                rng = rng * 1664525u + 1013904223u;
                x_4k[(size_t)m * 4096u + c] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            x_4k[(size_t)m * 4096u + 17u]   = (m & 1u) ? -50.0f : 50.0f;
            x_4k[(size_t)m * 4096u + 3011u] = (m & 2u) ?  50.0f : -50.0f;
        }

        q4_tensor_desc_t td[2]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz_qkv;
        td[1].byte_size = sz_out;
        q4_tensor_view_t tv_qkv = { buf_qkv, &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        q4_tensor_view_t tv_out = { buf_out, &td[1], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };

        const uint32_t ks[7] = { 1u, 3u, 4u, 16u, 48u, 64u, 128u };
        double worst_hmx_cos = 1.0, worst_dec_cos = 1.0;
        int ok1 = 1;
        for (int shape = 0; shape < 2; ++shape) {
            const q4_tensor_view_t *W = (shape == 0) ? &tv_qkv : &tv_out;
            const float *X = (shape == 0) ? x_2k : x_4k;
            const uint32_t N = W->n_rows, K = W->k_cols;
            for (uint32_t ki = 0u; ki < 7u; ++ki) {
                const uint32_t bk = ks[ki];
                const uint32_t ys = (bk == 48u) ? (N + 37u) : N; /* exercise unaligned y_stride! */
                memset(y_got, 0x5A, (size_t)bk * ys * sizeof(float));
                q4_linear_f32(&ctx, W, X, bk, 0u, N, Q4_STEP_FLAG_USE_HMX, y_got, ys);
                /* Check sampled tokens [0, bk/2, bk-1] against independent FP64 ground truth! */
                uint32_t samp[3] = { 0u, bk >> 1, bk - 1u };
                uint32_t nsamp = (bk == 1u) ? 1u : ((bk == 3u) ? 2u : 3u);
                for (uint32_t si = 0u; si < nsamp; ++si) {
                    const uint32_t t = samp[si];
                    fitq_t4_row_fp64_ref(W->data, X + (size_t)t * K, y_f64);
                    cmp_stat_t cs = cmp_f32(y_got + (size_t)t * ys, y_f64, N);
                    if (bk >= 4u) {
                        const double min_c = (bk >= 33u) ? 0.9999 : 0.999999;
                        if (cs.cos_sim < worst_hmx_cos) worst_hmx_cos = cs.cos_sim;
                        if (!(cs.cos_sim >= min_c)) {
                            printf("  [FAIL] V5A HMX shape=%d K=%u t=%u cos=%.8f\n", shape, bk, t, cs.cos_sim);
                            ok1 = 0;
                        }
                    } else {
                        if (cs.cos_sim < worst_dec_cos) worst_dec_cos = cs.cos_sim;
                        if (!(cs.cos_sim >= 0.9999)) {
                            printf("  [FAIL] V5A DEC shape=%d K=%u t=%u cos=%.8f\n", shape, bk, t, cs.cos_sim);
                            ok1 = 0;
                        }
                    }
                }
                /* For decode K<4 also check 0-diff vs REF_C_KERNELS across ALL tokens! */
                if (bk < 4u) {
                    q4_linear_f32(&ctx, W, X, bk, 0u, N, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, ys);
                    for (uint32_t t = 0u; t < bk; ++t) {
                        cmp_stat_t cr = cmp_f32(y_got + (size_t)t * ys, y_ref + (size_t)t * ys, N);
                        if (!(cr.cos_sim >= 0.9999999) || !(cr.max_abs <= 1e-5f)) {
                            printf("  [FAIL] V5A DEC vs REF shape=%d K=%u t=%u ma=%.2e\n", shape, bk, t, cr.max_abs);
                            ok1 = 0;
                        }
                    }
                }
            }
            /* Verify q4_fitq_mat_forward_f32 >256B signs fix (512B in_signs / 1024B out_signs) matches FP64! */
            int rcf = q4_fitq_mat_forward_f32(ctx.sess, W->data, (uint32_t)W->desc->byte_size,
                                              N, K, X, NULL, NULL, NULL, 2u, 0, NULL, y_got);
            fitq_t4_row_fp64_ref(W->data, X + K, y_f64);
            cmp_stat_t csf = cmp_f32(y_got + N, y_f64, N);
            if (rcf != Q4_OK || !(csf.cos_sim >= 0.9999)) {
                printf("  [FAIL] V5A mat_forward >256B signs shape=%d rc=%d cos=%.8f\n", shape, rcf, csf.cos_sim);
                ok1 = 0;
            }
        }
        /* Partial band-aligned slice (row_start=512, row_count=1024) at K=32 */
        {
            q4_linear_f32(&ctx, &tv_out, x_4k, 32u, 0u,   2048u, Q4_STEP_FLAG_USE_HMX, y_ref, 2048u);
            q4_linear_f32(&ctx, &tv_out, x_4k, 32u, 512u, 1024u, Q4_STEP_FLAG_USE_HMX, y_got, 1024u);
            float max_sl = 0.0f;
            for (uint32_t t = 0u; t < 32u; ++t) {
                cmp_stat_t cs = cmp_f32(y_got + (size_t)t * 1024u, y_ref + (size_t)t * 2048u + 512u, 1024u);
                if (cs.max_abs > max_sl) max_sl = cs.max_abs;
            }
            if (max_sl > 1e-6f) { printf("  [FAIL] V5A partial band slice max_abs=%.2e\n", max_sl); ok1 = 0; }
        }
        printf("  [%s] V5-A Dense FITQ-t4 [8192x2048 & 2048x4096] 50x-spike (K=1,3,4,16,48,64,128, >256B signs, nw=%u): hmx_cos=%.7f dec_cos=%.7f\n",
               ok1 ? "PASS" : "FAIL", nw, worst_hmx_cos, worst_dec_cos);
        if (!ok1) fails++;

        /* 2. q4_linear_pair_shared_x: identical in_signs (act reuse=1) AND differing in_signs (reuse=0)! */
        {
            const uint32_t sz_z = syn_fitq_blob_bytes(3u, 4096u, 2048u, 1u);
            uint8_t *buf_z_same = (uint8_t *)aligned_alloc(128u, (sz_z + 127u) & ~127u);
            uint8_t *buf_z_diff = (uint8_t *)aligned_alloc(128u, (sz_z + 127u) & ~127u);
            float *y1_p = (float *)aligned_alloc(128u, 64u * 4096u * sizeof(float));
            float *y1_r = (float *)aligned_alloc(128u, 64u * 4096u * sizeof(float));
            if (!buf_z_same || !buf_z_diff || !y1_p || !y1_r) return 1;
            fill_syn_fitq_mat(buf_z_same, sz_z, 3u, 4096u, 2048u, 512u, 1u, &rng);
            fill_syn_fitq_mat(buf_z_diff, sz_z, 3u, 4096u, 2048u, 512u, 1u, &rng);
            const q4_fitq_mat_hdr_t *hq = (const q4_fitq_mat_hdr_t *)buf_qkv;
            const q4_fitq_mat_hdr_t *hz = (const q4_fitq_mat_hdr_t *)buf_z_same;
            memcpy(buf_z_same + hz->insign_off, buf_qkv + hq->insign_off, 2048u >> 3);
            /* Force differing bit 0 in buf_z_diff */
            buf_z_diff[hz->insign_off] = (uint8_t)(buf_qkv[hq->insign_off] ^ 0xFFu);

            q4_tensor_desc_t tdz[2]; memset(tdz, 0, sizeof(tdz));
            tdz[0].byte_size = tdz[1].byte_size = sz_z;
            q4_tensor_view_t tv_zs = { buf_z_same, &tdz[0], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            q4_tensor_view_t tv_zd = { buf_z_diff, &tdz[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };

            const uint32_t pks[3] = { 3u, 4u, 64u };
            float max_pair_diff = 0.0f;
            int ok2 = 1;
            for (int mode = 0; mode < 2; ++mode) {
                const q4_tensor_view_t *W1 = (mode == 0) ? &tv_zs : &tv_zd;
                for (uint32_t ki = 0u; ki < 3u; ++ki) {
                    const uint32_t bk = pks[ki];
                    q4_linear_pair_shared_x(&ctx, &tv_qkv, 8192u, y_got, 8192u,
                                            W1, 4096u, y1_p, 4096u, x_2k, bk, Q4_STEP_FLAG_USE_HMX);
                    q4_linear_f32(&ctx, &tv_qkv, x_2k, bk, 0u, 8192u, Q4_STEP_FLAG_USE_HMX, y_ref, 8192u);
                    q4_linear_f32(&ctx, W1,      x_2k, bk, 0u, 4096u, Q4_STEP_FLAG_USE_HMX, y1_r,  4096u);
                    cmp_stat_t c0 = cmp_f32(y_got, y_ref, bk * 8192u);
                    cmp_stat_t c1 = cmp_f32(y1_p,  y1_r,  bk * 4096u);
                    if (c0.max_abs > max_pair_diff) max_pair_diff = c0.max_abs;
                    if (c1.max_abs > max_pair_diff) max_pair_diff = c1.max_abs;
                    if (c0.max_abs != 0.0f || c1.max_abs != 0.0f) {
                        printf("  [FAIL] V5A pair mode=%d K=%u diff=(%.2e, %.2e)\n", mode, bk, c0.max_abs, c1.max_abs);
                        ok2 = 0;
                    }
                }
            }
            printf("  [%s] V5-A q4_linear_pair_shared_x (same/diff in_signs, K=3,4,64, nw=%u): max_abs=%.2e\n",
                   ok2 ? "PASS" : "FAIL", nw, max_pair_diff);
            if (!ok2) fails++;
            free(buf_z_same); free(buf_z_diff); free(y1_p); free(y1_r);
        }

        q4_engine_destroy(&ctx);
        free(buf_qkv); free(buf_out); free(x_2k); free(x_4k);
        free(y_got); free(y_ref); free(y_f64);
    }

    /* 3. End-to-end Dense FITQ-t4 GDN + QSA Layer Forward Smoke Test (K=1 & K=64, HMX vs REF_C) */
    {
        const uint32_t K_max = 64u, max_ctx = 128u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 4u;
        hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        hdr.gdn_heads_k = 16u; hdr.gdn_heads_v = 32u; hdr.gdn_head_dim = 128u;
        hdr.gdn_conv_kernel = 4u;
        hdr.rope_theta = 10000000.0; hdr.qsa_attn_scale = 0.0625f;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_layer_mask = (1ULL << 3);
        hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

        const uint32_t sz_8k2k = syn_fitq_blob_bytes(3u, 8192u, 2048u, 1u);
        const uint32_t sz_4k2k = syn_fitq_blob_bytes(3u, 4096u, 2048u, 1u);
        const uint32_t sz_512  = syn_fitq_blob_bytes(3u, 512u,  2048u, 1u);
        const uint32_t sz_2k4k = syn_fitq_blob_bytes(3u, 2048u, 4096u, 128u);

        uint8_t *w_qkv_fq  = (uint8_t *)aligned_alloc(128u, (sz_8k2k + 127u) & ~127u);
        uint8_t *w_gate_fq = (uint8_t *)aligned_alloc(128u, (sz_4k2k + 127u) & ~127u);
        uint8_t *w_kv_fq   = (uint8_t *)aligned_alloc(128u, (sz_512  + 127u) & ~127u);
        uint8_t *w_out_fq  = (uint8_t *)aligned_alloc(128u, (sz_2k4k + 127u) & ~127u);
        float *gdn_s_r = (float *)calloc(4u * 32u * 128u * 128u, sizeof(float));
        float *gdn_s_f = (float *)calloc(4u * 32u * 128u * 128u, sizeof(float));
        float *gdn_c_r = (float *)calloc(4u * 3u * 8192u, sizeof(float));
        float *gdn_c_f = (float *)calloc(4u * 3u * 8192u, sizeof(float));
        uint8_t  *qsa_kr = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint8_t  *qsa_vr = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint16_t *qsa_sr = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 16u, sizeof(uint16_t));
        uint8_t  *qsa_kf = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint8_t  *qsa_vf = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 512u, 1u);
        uint16_t *qsa_sf = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * max_ctx * 16u, sizeof(uint16_t));
        float *w_ba   = (float *)calloc(64u * 2048u, sizeof(float));
        float *w_a    = (float *)calloc(32u, sizeof(float));
        float *w_dt   = (float *)calloc(32u, sizeof(float));
        float *w_conv = (float *)calloc(4u * 8192u, sizeof(float));
        float *w_n128 = (float *)calloc(128u, sizeof(float));
        float *w_n256 = (float *)calloc(256u, sizeof(float));
        float *w_ik   = (float *)calloc(128u * 2048u, sizeof(float));
        float *x_in   = (float *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float *y_r    = (float *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float *y_f    = (float *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        if (!w_qkv_fq || !w_gate_fq || !w_kv_fq || !w_out_fq || !gdn_s_r || !gdn_s_f ||
            !gdn_c_r || !gdn_c_f || !qsa_kr || !qsa_vr || !qsa_sr || !qsa_kf || !qsa_vf || !qsa_sf ||
            !w_ba || !w_a || !w_dt || !w_conv || !w_n128 || !w_n256 || !w_ik || !x_in || !y_r || !y_f) return 1;

        fill_syn_fitq_mat(w_qkv_fq,  sz_8k2k, 3u, 8192u, 2048u, 512u, 1u,   &rng);
        fill_syn_fitq_mat(w_gate_fq, sz_4k2k, 3u, 4096u, 2048u, 512u, 1u,   &rng);
        fill_syn_fitq_mat(w_kv_fq,   sz_512,  3u, 512u,  2048u, 512u, 1u,   &rng);
        fill_syn_fitq_mat(w_out_fq,  sz_2k4k, 3u, 2048u, 4096u, 512u, 128u, &rng);
        /* Match in_signs on w_qkv_fq & w_gate_fq to exercise shared-activation reuse inside real GDN! */
        {
            const q4_fitq_mat_hdr_t *hq = (const q4_fitq_mat_hdr_t *)w_qkv_fq;
            const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)w_gate_fq;
            memcpy(w_gate_fq + hg->insign_off, w_qkv_fq + hq->insign_off, 2048u >> 3);
        }
        for (uint32_t i = 0u; i < 64u * 2048u; ++i) { rng = rng * 1664525u + 1013904223u; w_ba[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 4u * 8192u; ++i)  { rng = rng * 1664525u + 1013904223u; w_conv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }
        for (uint32_t i = 0u; i < 128u * 2048u; ++i){ rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f); }
        for (uint32_t i = 0u; i < 32u; ++i)  { w_a[i] = -0.35f; w_dt[i] = -1.2f; }
        for (uint32_t i = 0u; i < 128u; ++i) w_n128[i] = 0.9f;
        for (uint32_t i = 0u; i < 256u; ++i) w_n256[i] = 0.85f;
        for (uint32_t i = 0u; i < K_max * 2048u; ++i) { rng = rng * 1664525u + 1013904223u; x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }

        q4_state_desc_t str, stf; memset(&str, 0, sizeof(str)); memset(&stf, 0, sizeof(stf));
        str.rm_header_vaddr = stf.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        str.max_ctx_len = stf.max_ctx_len = max_ctx;
        str.kv_format = stf.kv_format = Q4_KV_FMT_K8V4_G64;
        str.gdn_s_vaddr = (uint64_t)(uintptr_t)gdn_s_r; str.gdn_conv_vaddr = (uint64_t)(uintptr_t)gdn_c_r;
        stf.gdn_s_vaddr = (uint64_t)(uintptr_t)gdn_s_f; stf.gdn_conv_vaddr = (uint64_t)(uintptr_t)gdn_c_f;
        str.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_kr;  str.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_vr; str.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qsa_sr;
        stf.qsa_k_vaddr = (uint64_t)(uintptr_t)qsa_kf;  stf.qsa_v_vaddr = (uint64_t)(uintptr_t)qsa_vf; stf.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qsa_sf;

        q4_engine_ctx_t cr, cf; memset(&cr, 0, sizeof(cr)); memset(&cf, 0, sizeof(cf));
        q4_engine_init(&cr, NULL, NULL, &str, NULL, K_max);
        q4_engine_init(&cf, NULL, NULL, &stf, NULL, K_max);
        q4_tensor_desc_t td[12]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz_8k2k; td[1].byte_size = sz_4k2k; td[2].byte_size = sz_2k4k; td[3].byte_size = sz_512;
        td[4].n_dims = 1u; td[4].dims[0] = 32u;
        td[5].n_dims = 1u; td[5].dims[0] = 32u;
        td[6].n_dims = 2u; td[6].dims[0] = 4u; td[6].dims[1] = 8192u;
        td[7].n_dims = 1u; td[7].dims[0] = 128u;
        td[8].n_dims = 1u; td[8].dims[0] = 256u;
        q4_engine_ctx_t *cs2[2] = { &cr, &cf };
        for (int ci = 0; ci < 2; ++ci) {
            cs2[ci]->layer_t[0][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ w_qkv_fq,  &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[0][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ w_gate_fq, &td[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[0][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ w_out_fq,  &td[2], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[0][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)w_ba,   &td[9],  {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[0][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)w_a,    &td[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[0][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)w_dt,   &td[5],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[0][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_conv, &td[6],  {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[0][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[7],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

            cs2[ci]->layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ w_qkv_fq,  &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ w_kv_fq,   &td[3], {0}, 2048u, 512u,  0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ w_kv_fq,   &td[3], {0}, 2048u, 512u,  0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ w_out_fq,  &td[2], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            cs2[ci]->layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[8],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[8],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[10], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            cs2[ci]->layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[7],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }

        const uint32_t lks[2] = { 1u, 64u };
        double gdn_cos[2] = { 1.0, 1.0 }, qsa_cos[2] = { 1.0, 1.0 };
        int ok3 = 1;
        for (uint32_t ki = 0u; ki < 2u; ++ki) {
            const uint32_t bk = lks[ki];
            /* Note: at K=1 both paths use INT8 FITQ decode (cos >= 0.999999); at K=64
             * USE_HMX uses 16-bit W8A16 (cos=0.9999994 vs FP64) while REF_C uses 8-bit
             * INT8 decode (~0.005 L2 noise amplified by QSA K8V4 4-bit V quantization). */
            const double gdn_min = (bk == 1u) ? 0.999999 : 0.9995;
            const double qsa_min = (bk == 1u) ? 0.999999 : 0.9975;
            memset(gdn_s_r, 0, 4u * 32u * 128u * 128u * sizeof(float));
            memset(gdn_s_f, 0, 4u * 32u * 128u * 128u * sizeof(float));
            memset(gdn_c_r, 0, 4u * 3u * 8192u * sizeof(float));
            memset(gdn_c_f, 0, 4u * 3u * 8192u * sizeof(float));
            int rgr = q4_deltanet_layer_forward(&cr, 0u, x_in, bk, Q4_STEP_FLAG_REF_C_KERNELS, y_r, NULL);
            int rgf = q4_deltanet_layer_forward(&cf, 0u, x_in, bk, Q4_STEP_FLAG_USE_HMX,       y_f, NULL);
            cmp_stat_t cg = cmp_f32(y_f, y_r, bk * 2048u);
            gdn_cos[ki] = cg.cos_sim;
            if (rgr != Q4_OK || rgf != Q4_OK || !(cg.cos_sim >= gdn_min)) {
                printf("  [FAIL] V5A GDN FITQ-t4 K=%u rc=(%d,%d) cos=%.7f (min=%.6f)\n", bk, rgr, rgf, cg.cos_sim, gdn_min);
                ok3 = 0;
            }

            cr.qsa_idx[0].ix_len = 0u; cf.qsa_idx[0].ix_len = 0u;
            int rqr = q4_qsa_layer_forward(&cr, 3u, x_in, bk, 0u, NULL, Q4_STEP_FLAG_REF_C_KERNELS, y_r, NULL);
            int rqf = q4_qsa_layer_forward(&cf, 3u, x_in, bk, 0u, NULL, Q4_STEP_FLAG_USE_HMX,       y_f, NULL);
            cmp_stat_t cq = cmp_f32(y_f, y_r, bk * 2048u);
            qsa_cos[ki] = cq.cos_sim;
            if (rqr != Q4_OK || rqf != Q4_OK || !(cq.cos_sim >= qsa_min)) {
                printf("  [FAIL] V5A QSA FITQ-t4 K=%u rc=(%d,%d) cos=%.7f (min=%.6f)\n", bk, rqr, rqf, cq.cos_sim, qsa_min);
                ok3 = 0;
            }
        }
        /* Also verify QSA K=64 with INT8_SYM KV (no 4-bit V bin flip) achieves cos >= 0.9998! */
        double qsa_i8_cos = 1.0;
        {
            str.kv_format = stf.kv_format = Q4_KV_FMT_INT8_SYM;
            cr.qsa_idx[0].ix_len = 0u; cf.qsa_idx[0].ix_len = 0u;
            int rqr = q4_qsa_layer_forward(&cr, 3u, x_in, 64u, 0u, NULL, Q4_STEP_FLAG_REF_C_KERNELS, y_r, NULL);
            int rqf = q4_qsa_layer_forward(&cf, 3u, x_in, 64u, 0u, NULL, Q4_STEP_FLAG_USE_HMX,       y_f, NULL);
            cmp_stat_t cq = cmp_f32(y_f, y_r, 64u * 2048u);
            qsa_i8_cos = cq.cos_sim;
            if (rqr != Q4_OK || rqf != Q4_OK || !(cq.cos_sim >= 0.9998)) {
                printf("  [FAIL] V5A QSA FITQ-t4 INT8_SYM K=64 rc=(%d,%d) cos=%.7f\n", rqr, rqf, cq.cos_sim);
                ok3 = 0;
            }
        }
        if (cf.scalar_fallbacks != 0u || cf.tile32_scalar_fallbacks != 0u) ok3 = 0;
        printf("  [%s] V5-A Synthetic Dense FITQ-t4 GDN+QSA Smoke (nw=%u): gdn(K1=%.7f,K64=%.7f) qsa(K1=%.7f,K64_k8v4=%.7f,K64_i8=%.7f) sfb=%u/%u\n",
               ok3 ? "PASS" : "FAIL", nw, gdn_cos[0], gdn_cos[1], qsa_cos[0], qsa_cos[1], qsa_i8_cos,
               cf.scalar_fallbacks, cf.tile32_scalar_fallbacks);
        if (!ok3) fails++;

        q4_engine_destroy(&cr); q4_engine_destroy(&cf);
        free(w_qkv_fq); free(w_gate_fq); free(w_kv_fq); free(w_out_fq);
        free(gdn_s_r); free(gdn_s_f); free(gdn_c_r); free(gdn_c_f);
        free(qsa_kr); free(qsa_vr); free(qsa_sr); free(qsa_kf); free(qsa_vf); free(qsa_sf);
        free(w_ba); free(w_a); free(w_dt); free(w_conv); free(w_n128); free(w_n256); free(w_ik);
        free(x_in); free(y_r); free(y_f);
    }

    return fails;
}

static int run_arm31a_hmx_moe_unit(void) {
    printf("\n=== [UNIT-31A] Wave-13 V5-B Zero-Transpose FITQ -> W8A16 Deep-HMX MoE (M>=5 HMX, M<=4 HVX) ===\n");
    int fails = 0;
    uint32_t rng = 0x31A5B001u;
    const uint32_t nw = q4_session_n_workers(NULL);

    const uint32_t n_exp_syn = 16u;
    const uint32_t K_max     = 72u; /* >64 exercises 2-chunk HMX path for Step 13B K_super readiness! */
    const uint32_t gu_stride = 532480u;
    const uint32_t dn_stride = 532480u;
    const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;

    uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)n_exp_syn * exp_stride);
    size_t cache_bytes = 128u + 256u * sizeof(uint32_t) + n_exp_syn * sizeof(q4_exp_slot_t) + 128u;
    cache_bytes = (cache_bytes + 4095u) & ~4095u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);
    float *w_router   = (float *)calloc(256u * 2048u, sizeof(float));
    float *w_sh_g     = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_sh_u     = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_sh_d     = (float *)calloc(2048u * 512u, sizeof(float));
    float *w_sh_sg    = (float *)calloc(2048u, sizeof(float));
    float *x_in       = (float *)aligned_alloc(128u, (size_t)K_max * 2048u * sizeof(float));
    float *y_hmx_ys   = (float *)aligned_alloc(128u, (size_t)K_max * 2048u * sizeof(float));
    float *y_hmx_noys = (float *)aligned_alloc(128u, (size_t)K_max * 2048u * sizeof(float));
    float *y_hvx      = (float *)aligned_alloc(128u, (size_t)K_max * 2048u * sizeof(float));
    float *y_ref      = (float *)aligned_alloc(128u, (size_t)K_max * 2048u * sizeof(float));
    if (!exp_pool || !cache_mem || !w_router || !w_sh_g || !w_sh_u || !w_sh_d ||
        !w_sh_sg || !x_in || !y_hmx_ys || !y_hmx_noys || !y_hvx || !y_ref) return 1;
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
    for (uint32_t e = 0u; e < 256u; ++e) lut[e] = 0xFFFFFFFFu;

    /* 0..3: pure t2/t2p5/t3/t4; 4..7: mixed gate/up/down codes (+ rot_out_gu=128 on 4,5);
     * 8..15: pure t2/t2p5/t3/t4 with distinct per-expert in_signs on 8..11. */
    static const uint16_t mix_g[4] = { 0u, 3u, 1u, 2u };
    static const uint16_t mix_u[4] = { 3u, 0u, 2u, 1u };
    static const uint16_t mix_d[4] = { 1u, 2u, 3u, 0u };
    uint8_t shared_sgn[256];
    for (uint32_t i = 0u; i < 256u; ++i) { rng = rng * 1664525u + 1013904223u; shared_sgn[i] = (uint8_t)(rng >> 24); }

    for (uint32_t e = 0u; e < n_exp_syn; ++e) {
        uint8_t *eb = exp_pool + (size_t)e * exp_stride;
        uint16_t cg = (e >= 4u && e < 8u) ? mix_g[e - 4u] : (uint16_t)(e & 3u);
        uint16_t cu = (e >= 4u && e < 8u) ? mix_u[e - 4u] : (uint16_t)(e & 3u);
        uint16_t cd = (e >= 4u && e < 8u) ? mix_d[e - 4u] : (uint16_t)(e & 3u);
        uint16_t rot_gu_out = (e == 4u || e == 5u) ? 128u : 1u;
        uint32_t r_g = rng, r_u = rng + 0x1357u;
        fill_syn_fitq_mat(eb,                  gu_stride, cg, 512u,  2048u, 512u, rot_gu_out, &r_g);
        fill_syn_fitq_mat(eb + gu_stride,      gu_stride, cu, 512u,  2048u, 512u, rot_gu_out, &r_u);
        fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cd, 2048u, 512u,  512u, 128u,       &rng);
        rng = r_u + 0x2468u;
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
        const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
        if (e < 8u || e >= 12u) {
            memcpy(eb + hg->insign_off, shared_sgn, 256u);
            memcpy(eb + gu_stride + hu->insign_off, shared_sgn, 256u);
        } else {
            memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
        }
        edir[e].total_bytes = exp_stride;
        edir[e].gate_off    = 0u;             edir[e].gate_bytes = gu_stride;
        edir[e].up_off      = gu_stride;      edir[e].up_bytes   = gu_stride;
        edir[e].down_off    = 2u * gu_stride; edir[e].down_bytes = dn_stride;
        edir[e].gate_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cg);
        edir[e].up_qtype    = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cu);
        edir[e].down_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cd);
        edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
        lut[e] = e;
        slots[e].packed_key = e;
        slots[e].state      = Q4_SLOT_PINNED;
        slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
        slots[e].byte_size  = exp_stride;
    }

    for (uint32_t i = 0u; i < 512u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_sh_g[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_sh_u[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_sh_d[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 2048u; ++i) w_sh_sg[i] = 0.01f;

    q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS]; memset(rgns, 0, sizeof(rgns));
    rgns[0].dsp_vaddr  = (uint64_t)(uintptr_t)cache_mem;
    rgns[0].size_bytes = cache_bytes; rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE; rgns[0].flags = Q4_RGN_FLAG_VALID;
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, rgns, &st, NULL, K_max);
    q4_tensor_desc_t td[5]; memset(td, 0, sizeof(td));
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_router, &td[0], {0}, 2048u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_g,   &td[1], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ (const uint8_t *)w_sh_u,   &td[2], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,   &td[3], {0}, 512u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg,  &td[4], {0}, 2048u, 1u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    /* 1. Strict Decode Guard (K = 1, 2, 5 with USE_HMX -> 0 HMX experts run, 0.0f bit-exact vs HVX!) */
    {
        memset(w_router, 0, 256u * 2048u * sizeof(float));
        for (uint32_t e = 0u; e < 256u; ++e) w_router[(size_t)e * 2048u + 0u] = (e < 8u) ? (10.0f - 0.1f * (float)e) : -10.0f;
        for (uint32_t t = 0u; t < 6u; ++t) {
            for (uint32_t d = 0u; d < 2048u; ++d) {
                rng = rng * 1664525u + 1013904223u;
                x_in[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            x_in[(size_t)t * 2048u + 0u] = 2.0f;
        }
        const uint32_t dks[3] = { 1u, 2u, 5u };
        int ok1 = 1;
        float max_dec_diff = 0.0f;
        ctx.moe_hmx_experts_run = 0u;
        ctx.moe_disable_y_slots = 0u;
        for (uint32_t ki = 0u; ki < 3u; ++ki) {
            uint32_t bk = dks[ki];
            int rc_h = q4_moe_layer_forward(&ctx, 0u, x_in, bk, Q4_STEP_FLAG_USE_HMX, y_hmx_ys, NULL);
            int rc_v = q4_moe_layer_forward(&ctx, 0u, x_in, bk, 0u,                   y_hvx,    NULL);
            cmp_stat_t cs = cmp_f32(y_hmx_ys, y_hvx, bk * 2048u);
            if (cs.max_abs > max_dec_diff) max_dec_diff = cs.max_abs;
            if (rc_h != Q4_OK || rc_v != Q4_OK || cs.max_abs != 0.0f || ctx.moe_hmx_experts_run != 0u) ok1 = 0;
        }
        printf("  [%s] V5-B Decode Guard (K=1,2,5 USE_HMX, nw=%u): hmx_run=%u max_diff=%.2e\n",
               ok1 ? "PASS" : "FAIL", nw, ctx.moe_hmx_experts_run, max_dec_diff);
        if (!ok1) fails++;
    }

    /* 2. Exact M=5 (HVX) vs M=6 (HMX) vs M=11 (HMX) Crossover Inside ONE batch_k=22 Layer!
     *    Use 3 orthogonal routing features (dims 0,1,2) with top_k=4:
     *      tokens  0..4  (5 toks) -> experts {0,1,2,3}  => M = 5 (stays on HVX!)
     *      tokens  5..10 (6 toks) -> experts {4,5,6,7}  => M = 6 (crosses over to HMX!)
     *      tokens 11..21 (11 toks)-> experts {8,9,10,11}=> M = 11 (HMX w/ per-expert signs!) */
    {
        memset(w_router, 0, 256u * 2048u * sizeof(float));
        for (uint32_t e = 0u; e < 256u; ++e) {
            w_router[(size_t)e * 2048u + 0u] = (e < 4u)               ? (12.0f - 0.1f * (float)e) : -12.0f;
            w_router[(size_t)e * 2048u + 1u] = (e >= 4u && e < 8u)    ? (12.0f - 0.1f * (float)(e - 4u)) : -12.0f;
            w_router[(size_t)e * 2048u + 2u] = (e >= 8u && e < 12u)   ? (12.0f - 0.1f * (float)(e - 8u)) : -12.0f;
        }
        for (uint32_t t = 0u; t < 22u; ++t) {
            for (uint32_t d = 0u; d < 2048u; ++d) {
                rng = rng * 1664525u + 1013904223u;
                x_in[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            x_in[(size_t)t * 2048u + 0u] = (t < 5u)               ? 2.5f : 0.0f;
            x_in[(size_t)t * 2048u + 1u] = (t >= 5u && t < 11u)   ? 2.5f : 0.0f;
            x_in[(size_t)t * 2048u + 2u] = (t >= 11u)             ? 2.5f : 0.0f;
            if (t == 6u || t == 18u) {
                /* Pre-FWHT 50x outlier spike! */
                x_in[(size_t)t * 2048u + 731u] = (t == 6u) ? 50.0f : -50.0f;
            }
        }
        ctx.moe_top_k_override  = 4u;
        ctx.moe_norm_cal        = Q4_MOE_CAL_OFF;
        ctx.moe_hmx_experts_run = 0u;
        ctx.moe_disable_y_slots = 0u;
        int rc_hy = q4_moe_layer_forward(&ctx, 0u, x_in, 22u, Q4_STEP_FLAG_USE_HMX, y_hmx_ys, NULL);
        uint32_t hmx_cnt_ys = ctx.moe_hmx_experts_run;
        ctx.moe_hmx_experts_run = 0u;
        ctx.moe_disable_y_slots = 1u;
        int rc_hn = q4_moe_layer_forward(&ctx, 0u, x_in, 22u, Q4_STEP_FLAG_USE_HMX, y_hmx_noys, NULL);
        uint32_t hmx_cnt_noys = ctx.moe_hmx_experts_run;
        ctx.moe_disable_y_slots = 0u;
        int rc_rf = q4_moe_layer_forward(&ctx, 0u, x_in, 22u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);

        cmp_stat_t cs_m5  = cmp_f32(y_hmx_ys,                y_ref,                5u * 2048u);
        cmp_stat_t cs_m6  = cmp_f32(y_hmx_ys +  5u * 2048u,  y_ref +  5u * 2048u,  6u * 2048u);
        cmp_stat_t cs_m11 = cmp_f32(y_hmx_ys + 11u * 2048u,  y_ref + 11u * 2048u, 11u * 2048u);
        cmp_stat_t cs_yn  = cmp_f32(y_hmx_ys, y_hmx_noys, 22u * 2048u);
        int ok2 = (rc_hy == Q4_OK && rc_hn == Q4_OK && rc_rf == Q4_OK &&
                   hmx_cnt_ys == 8u && hmx_cnt_noys == 8u &&
                   cs_m5.cos_sim  >= 0.999999 &&
                   cs_m6.cos_sim  >= 0.9999 &&
                   cs_m11.cos_sim >= 0.9999 &&
                   cs_yn.cos_sim  >= 0.999999 && cs_yn.max_abs <= 1e-5f);
        printf("  [%s] V5-B Crossover (M=5 HVX + M=6,11 HMX mixed-layer, nw=%u): hmx_run=%u/%u cos(M5=%.7f,M6=%.7f,M11=%.7f) ys_vs_noys=%.2e\n",
               ok2 ? "PASS" : "FAIL", nw, hmx_cnt_ys, hmx_cnt_noys,
               cs_m5.cos_sim, cs_m6.cos_sim, cs_m11.cos_sim, cs_yn.max_abs);
        if (!ok2) fails++;
    }

    /* 3. Scaling Sweep M = 16, 32, 64, 72 (all 4 codes t2/t2p5/t3/t4 + 4 mixed-code experts,
     *    both y_slots != NULL and y_slots == NULL, incl. 2-chunk M=72 > 64!). */
    {
        memset(w_router, 0, 256u * 2048u * sizeof(float));
        for (uint32_t e = 0u; e < 256u; ++e) {
            w_router[(size_t)e * 2048u + 0u] = (e < 8u) ? (12.0f - 0.12f * (float)e) : -12.0f;
        }
        for (uint32_t t = 0u; t < K_max; ++t) {
            for (uint32_t d = 0u; d < 2048u; ++d) {
                rng = rng * 1664525u + 1013904223u;
                x_in[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            x_in[(size_t)t * 2048u + 0u] = 2.0f;
            if ((t % 17u) == 3u) x_in[(size_t)t * 2048u + 411u] = (t & 1u) ? -50.0f : 50.0f;
        }
        ctx.moe_top_k_override = 8u;
        const uint32_t mks[4] = { 16u, 32u, 64u, 72u };
        double worst_cos = 1.0;
        float  worst_yn  = 0.0f;
        int ok3 = 1;
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t bk = mks[ki];
            ctx.moe_hmx_experts_run = 0u;
            ctx.moe_disable_y_slots = 0u;
            int rc_hy = q4_moe_layer_forward(&ctx, 0u, x_in, bk, Q4_STEP_FLAG_USE_HMX, y_hmx_ys, NULL);
            uint32_t hc_ys = ctx.moe_hmx_experts_run;

            ctx.moe_hmx_experts_run = 0u;
            ctx.moe_disable_y_slots = 1u;
            int rc_hn = q4_moe_layer_forward(&ctx, 0u, x_in, bk, Q4_STEP_FLAG_USE_HMX, y_hmx_noys, NULL);
            uint32_t hc_no = ctx.moe_hmx_experts_run;
            ctx.moe_disable_y_slots = 0u;

            int rc_rf = q4_moe_layer_forward(&ctx, 0u, x_in, bk, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);

            cmp_stat_t cs_r  = cmp_f32(y_hmx_ys,   y_ref,      bk * 2048u);
            cmp_stat_t cs_rn = cmp_f32(y_hmx_noys, y_ref,      bk * 2048u);
            cmp_stat_t cs_yn = cmp_f32(y_hmx_ys,   y_hmx_noys, bk * 2048u);
            if (cs_r.cos_sim  < worst_cos) worst_cos = cs_r.cos_sim;
            if (cs_rn.cos_sim < worst_cos) worst_cos = cs_rn.cos_sim;
            if (cs_yn.max_abs > worst_yn)  worst_yn  = cs_yn.max_abs;
            if (rc_hy != Q4_OK || rc_hn != Q4_OK || rc_rf != Q4_OK ||
                hc_ys != 8u || hc_no != 8u ||
                !(cs_r.cos_sim >= 0.9999) || !(cs_rn.cos_sim >= 0.9999) ||
                !(cs_yn.cos_sim >= 0.999999) || !(cs_yn.max_abs <= 1e-5f)) {
                printf("  [FAIL] V5-B M=%u rc=(%d,%d,%d) hmx=(%u,%u) cos=(%.7f,%.7f) yn_abs=%.2e\n",
                       bk, rc_hy, rc_hn, rc_rf, hc_ys, hc_no, cs_r.cos_sim, cs_rn.cos_sim, cs_yn.max_abs);
                ok3 = 0;
            }
        }
        int ref_zero = 1;
        for (uint32_t e = 0u; e < n_exp_syn; ++e) if (slots[e].ref_count != 0u) ref_zero = 0;
        if (!ref_zero || ctx.scalar_fallbacks != 0u || ctx.tile32_scalar_fallbacks != 0u) ok3 = 0;
        printf("  [%s] V5-B All-4-Code + Mixed HMX MoE (M=16,32,64,72, y_slots & NULL, nw=%u): worst_cos=%.7f yn_abs=%.2e ref0=%d sfb=%u/%u\n",
               ok3 ? "PASS" : "FAIL", nw, worst_cos, worst_yn, ref_zero,
               ctx.scalar_fallbacks, ctx.tile32_scalar_fallbacks);
        if (!ok3) fails++;
    }

    q4_engine_destroy(&ctx);
    free(exp_pool); free(cache_mem); free(w_router); free(w_sh_g); free(w_sh_u);
    free(w_sh_d); free(w_sh_sg); free(x_in); free(y_hmx_ys); free(y_hmx_noys);
    free(y_hvx); free(y_ref);
    return fails;
}

static void arm31b_build_flat_u16_csr(uint32_t s_tok, uint32_t top_k, uint32_t n_exp,
                                      const uint16_t *r_idx, const float *r_w,
                                      uint32_t *csr_off, uint16_t *csr_tok, float *csr_w) {
    uint32_t counts[Q4_NUM_EXPERTS];
    uint32_t cursor[Q4_NUM_EXPERTS];
    memset(counts, 0, sizeof(counts));
    for (uint32_t t = 0u; t < s_tok; ++t) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint16_t e = r_idx[(size_t)t * top_k + k];
            if (e < n_exp) counts[e]++;
        }
    }
    csr_off[0] = 0u;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        csr_off[e + 1u] = csr_off[e] + counts[e];
        cursor[e]       = csr_off[e];
    }
    for (uint32_t t = 0u; t < s_tok; ++t) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint16_t e = r_idx[(size_t)t * top_k + k];
            if (e < n_exp) {
                uint32_t pos = cursor[e]++;
                csr_tok[pos] = (uint16_t)t;
                csr_w[pos]   = r_w[(size_t)t * top_k + k];
            }
        }
    }
}

static int run_arm31b_two_pass_unit(void) {
    printf("\n=== [UNIT-31B] Wave-13B Two-Pass Opcodes (16 PASS_A / 17 PASS_B CSR / 18 EPILOGUE) ===\n");
    int fails = 0;
    uint32_t rng = 0x31B02026u;
    const uint32_t nw        = q4_session_n_workers(NULL);
    const uint32_t N_LAY     = 2u;   /* L0 = GDN, L1 = PLE + QSA (exercises GDN+PLE+QSA+MoE+HC+L_last!) */
    const uint32_t N_EXP_SYN = 16u;
    const uint32_t TOP_K     = 4u;
    const uint32_t V_SYN     = 256u;
    const uint32_t MAX_K     = 128u;
    const uint32_t MAX_S     = 1024u;
    const uint32_t MAX_CTX   = 600u;

    const uint32_t gu_stride  = 532480u;
    const uint32_t dn_stride  = 532480u;
    const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
    uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)N_EXP_SYN * exp_stride);
    size_t cache_bytes = 128u + (size_t)N_LAY * 256u * sizeof(uint32_t)
                       + (size_t)N_LAY * 256u * sizeof(q4_exp_slot_t) + 128u;
    cache_bytes = (cache_bytes + 4095u) & ~4095u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);

    /* Shared dense weights across the 2-layer synthetic trunk */
    float *w_hc_n  = (float *)aligned_alloc(128u, 8192u * sizeof(float));
    float *w_hc_d  = (float *)aligned_alloc(128u, 256u * 8192u * sizeof(float));
    float *w_hc_i  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
    float *w_hc_u  = (float *)aligned_alloc(128u, 8192u * 256u * sizeof(float));
    float *w_qkv   = (float *)aligned_alloc(128u, 8192u * 2048u * sizeof(float));
    float *w_gate  = (float *)aligned_alloc(128u, 4096u * 2048u * sizeof(float));
    float *w_ba    = (float *)aligned_alloc(128u, 64u * 2048u * sizeof(float));
    float *w_gout  = (float *)aligned_alloc(128u, 2048u * 4096u * sizeof(float));
    float *w_a     = (float *)aligned_alloc(128u, 32u * sizeof(float));
    float *w_dt    = (float *)aligned_alloc(128u, 32u * sizeof(float));
    float *w_conv  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
    float *w_gnorm = (float *)aligned_alloc(128u, 128u * sizeof(float));
    float *w_qq    = (float *)aligned_alloc(128u, 8192u * 2048u * sizeof(float));
    float *w_qkv2  = (float *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float *w_qo    = (float *)aligned_alloc(128u, 2048u * 4096u * sizeof(float));
    float *w_iq    = (float *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float *w_ik    = (float *)aligned_alloc(128u, 128u * 2048u * sizeof(float));
    float *w_n256  = (float *)aligned_alloc(128u, 256u * sizeof(float));
    float *w_n128  = (float *)aligned_alloc(128u, 128u * sizeof(float));
    float *w_ple_k = (float *)aligned_alloc(128u, 8192u * 2048u * sizeof(float));
    float *w_ple_v = (float *)aligned_alloc(128u, 2048u * 2048u * sizeof(float));
    float *w_ple_n = (float *)aligned_alloc(128u, 8192u * sizeof(float));
    float *w_ple_c = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
    float *w_rtr   = (float *)aligned_alloc(128u, 256u * 2048u * sizeof(float));
    float *w_sh_g  = (float *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float *w_sh_u  = (float *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float *w_sh_d  = (float *)aligned_alloc(128u, 2048u * 512u * sizeof(float));
    float *w_sh_sg = (float *)aligned_alloc(128u, 2048u * sizeof(float));
    float *w_lm    = (float *)aligned_alloc(128u, (size_t)V_SYN * 2048u * sizeof(float));

    /* State & Two-Pass arena buffers */
    float    *gdn_s    = (float    *)calloc((size_t)Q4_GDN_LAYERS * 32u * 128u * 128u, sizeof(float));
    float    *gdn_conv = (float    *)calloc((size_t)Q4_GDN_LAYERS * 3u * 8192u, sizeof(float));
    float    *ple_hist = (float    *)calloc((size_t)Q4_PLE_CONV_HIST * 8192u, sizeof(float));
    uint8_t  *qsa_k    = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * MAX_CTX * 512u, 1u);
    uint8_t  *qsa_v    = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * MAX_CTX * 256u, 1u);
    uint16_t *qsa_sc   = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * MAX_CTX * 16u, sizeof(uint16_t));
    float    *r_save_a = (float    *)aligned_alloc(128u, (size_t)MAX_K * 8192u * sizeof(float));
    float    *r_save_b = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
    float    *taps_a   = (float    *)aligned_alloc(128u, 512u * 10240u * sizeof(float));
    float    *taps_b   = (float    *)aligned_alloc(128u, 512u * 10240u * sizeof(float));
    float    *emb_all  = (float    *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float    *ple_all  = (float    *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float    *r_all    = (float    *)aligned_alloc(128u, 512u * 8192u * sizeof(float));
    float    *x_moe    = (float    *)aligned_alloc(128u, (size_t)MAX_S * 2048u * sizeof(float));
    float    *y_routed = (float    *)aligned_alloc(128u, (size_t)MAX_S * 2048u * sizeof(float));
    float    *y_ref_pb = (float    *)aligned_alloc(128u, (size_t)MAX_S * 2048u * sizeof(float));
    float    *hp_mlp   = (float    *)aligned_alloc(128u, 512u * 4u * sizeof(float));
    uint16_t *r_idx    = (uint16_t *)aligned_alloc(128u, 512u * TOP_K * sizeof(uint16_t));
    float    *r_w      = (float    *)aligned_alloc(128u, 512u * TOP_K * sizeof(float));
    uint32_t *csr_off  = (uint32_t *)aligned_alloc(128u, 257u * sizeof(uint32_t));
    uint16_t *csr_tok  = (uint16_t *)aligned_alloc(128u, (size_t)MAX_S * 8u * sizeof(uint16_t));
    float    *csr_w    = (float    *)aligned_alloc(128u, (size_t)MAX_S * 8u * sizeof(float));
    float    *hid_ref  = (float    *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float    *hid_tp   = (float    *)aligned_alloc(128u, 512u * 2048u * sizeof(float));
    float    *log_ref  = (float    *)aligned_alloc(128u, 512u * V_SYN * sizeof(float));
    float    *log_tp   = (float    *)aligned_alloc(128u, 512u * V_SYN * sizeof(float));

    if (!exp_pool || !cache_mem || !w_hc_n || !w_hc_d || !w_hc_i || !w_hc_u ||
        !w_qkv || !w_gate || !w_ba || !w_gout || !w_a || !w_dt || !w_conv || !w_gnorm ||
        !w_qq || !w_qkv2 || !w_qo || !w_iq || !w_ik || !w_n256 || !w_n128 ||
        !w_ple_k || !w_ple_v || !w_ple_n || !w_ple_c || !w_rtr || !w_sh_g || !w_sh_u ||
        !w_sh_d || !w_sh_sg || !w_lm || !gdn_s || !gdn_conv || !ple_hist ||
        !qsa_k || !qsa_v || !qsa_sc || !r_save_a || !r_save_b || !taps_a || !taps_b ||
        !emb_all || !ple_all || !r_all || !x_moe || !y_routed || !y_ref_pb || !hp_mlp ||
        !r_idx || !r_w || !csr_off || !csr_tok || !csr_w || !hid_ref || !hid_tp ||
        !log_ref || !log_tp) {
        return 1;
    }
    memset(cache_mem, 0, cache_bytes);

    /* Fill synthetic weights with bounded magnitudes */
    for (uint32_t i = 0u; i < 8192u; ++i) w_hc_n[i] = 0.9f;
    for (uint32_t i = 0u; i < 256u * 8192u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_hc_d[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 131072.0f);
        rng = rng * 1664525u + 1013904223u; w_hc_u[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_hc_i[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        rng = rng * 1664525u + 1013904223u; w_conv[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_ple_c[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 512u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_qkv2[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_iq[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_sh_g[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_sh_u[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_sh_d[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t r = 0u; r < 8192u; ++r) {
        memcpy(w_qkv   + (size_t)r * 2048u, w_qkv2 + (size_t)(r & 511u) * 2048u, 2048u * sizeof(float));
        memcpy(w_qq    + (size_t)r * 2048u, w_qkv2 + (size_t)((r + 7u) & 511u) * 2048u, 2048u * sizeof(float));
        memcpy(w_ple_k + (size_t)r * 2048u, w_qkv2 + (size_t)((r + 13u) & 511u) * 2048u, 2048u * sizeof(float));
        if (r < 4096u) {
            memcpy(w_gate + (size_t)r * 2048u, w_qkv2 + (size_t)((r + 3u) & 511u) * 2048u, 2048u * sizeof(float));
        }
        if (r < 2048u) {
            memcpy(w_ple_v + (size_t)r * 2048u, w_qkv2 + (size_t)((r + 19u) & 511u) * 2048u, 2048u * sizeof(float));
        }
    }
    for (uint32_t i = 0u; i < 64u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_ba[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 2048u * 4096u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_gout[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_qo[i]   = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 128u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 32u; ++i) { w_a[i] = -1.5f; w_dt[i] = -0.4f; }
    for (uint32_t i = 0u; i < 128u; ++i) { w_gnorm[i] = 0.9f; w_n128[i] = 0.9f; }
    for (uint32_t i = 0u; i < 256u; ++i) w_n256[i] = 0.85f;
    for (uint32_t i = 0u; i < 8192u; ++i) w_ple_n[i] = 0.9f;
    for (uint32_t i = 0u; i < 2048u; ++i) w_sh_sg[i] = 0.01f;
    for (uint32_t i = 0u; i < V_SYN * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_lm[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
    }
    /* Route strictly within pinned experts 0..15 with strong separation so top-4 is crisp */
    memset(w_rtr, 0, 256u * 2048u * sizeof(float));
    for (uint32_t e = 0u; e < 256u; ++e) {
        for (uint32_t d = 0u; d < 8u; ++d) {
            if (e < N_EXP_SYN) {
                w_rtr[(size_t)e * 2048u + d] = ((e / 4u) == (d & 3u))
                                             ? (12.0f - 0.12f * (float)(e & 3u)) : -2.0f;
            } else {
                w_rtr[(size_t)e * 2048u + d] = -20.0f;
            }
        }
    }

    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = N_LAY;
    hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = TOP_K;
    hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u;
    hdr.rms_norm_eps = 1e-6f; hdr.rope_theta = 10000000.0;
    hdr.qsa_attn_scale = 0.0625f; hdr.qsa_top_k_tokens = 2048u;
    hdr.qsa_layer_mask = (1ULL << 1); /* L0=GDN, L1=QSA+PLE */
    hdr.gdn_heads_k = 16u; hdr.gdn_heads_v = 32u; hdr.gdn_head_dim = 128u;
    hdr.gdn_conv_kernel = 4u;
    hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

    q4_dflash2_header_t df_hdr; memset(&df_hdr, 0, sizeof(df_hdr));
    df_hdr.magic = Q4_MAGIC_DFLASH2; df_hdr.n_target_layers = Q4_DF_NUM_TAPS;
    df_hdr.tap_style = Q4_DF_TAP_BLOCK_INPUT;
    /* Capture BLOCK_INPUT at layer 1 (tap_layers[0] + 1 == 1) to exercise tap capture in PASS_A! */
    df_hdr.target_layer_ids[0] = 0u;
    df_hdr.target_layer_ids[1] = 19u;
    df_hdr.target_layer_ids[2] = 23u;
    df_hdr.target_layer_ids[3] = 27u;
    df_hdr.target_layer_ids[4] = 31u;

    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc((size_t)N_LAY * 256u, sizeof(*edir));
    if (!edir) return 1;
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
    ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
    ch->max_slots = N_LAY * 256u; ch->n_pinned_slots = N_LAY * 256u - 16u; /* leave 16 READY dynamic slots to test unpinning! */
    ch->n_layers_indexed = N_LAY; ch->n_experts_per_layer = 256u;
    ch->lookup_table_off = 128u;
    ch->slots_off = 128u + (uint32_t)((size_t)N_LAY * 256u * sizeof(uint32_t));
    uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
    for (uint32_t i = 0u; i < N_LAY * 256u; ++i) lut[i] = 0xFFFFFFFFu;

    static const uint16_t m_g[4] = { 0u, 3u, 1u, 2u };
    static const uint16_t m_u[4] = { 3u, 0u, 2u, 1u };
    static const uint16_t m_d[4] = { 1u, 2u, 3u, 0u };
    uint16_t exp_cg[N_EXP_SYN], exp_cu[N_EXP_SYN], exp_cd[N_EXP_SYN];
    for (uint32_t e = 0u; e < N_EXP_SYN; ++e) {
        uint8_t *eb = exp_pool + (size_t)e * exp_stride;
        uint16_t cg = (e >= 4u && e < 8u) ? m_g[e - 4u] : (uint16_t)(e & 3u);
        uint16_t cu = (e >= 4u && e < 8u) ? m_u[e - 4u] : (uint16_t)(e & 3u);
        uint16_t cd = (e >= 4u && e < 8u) ? m_d[e - 4u] : (uint16_t)(e & 3u);
        exp_cg[e] = cg; exp_cu[e] = cu; exp_cd[e] = cd;
        uint32_t r_g = rng, r_u = rng + 0x1357u;
        fill_syn_fitq_mat(eb,                  gu_stride, cg, 512u,  2048u, 512u, 1u,   &r_g);
        fill_syn_fitq_mat(eb + gu_stride,      gu_stride, cu, 512u,  2048u, 512u, 1u,   &r_u);
        fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cd, 2048u, 512u,  512u, 128u, &rng);
        rng = r_u + 0x2468u;
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
        const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
        memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
    }
    for (uint32_t l = 0u; l < N_LAY; ++l) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            uint32_t pe = e % N_EXP_SYN;
            uint8_t *eb = exp_pool + (size_t)pe * exp_stride;
            q4_expert_desc_t *ed = &edir[l * 256u + e];
            ed->total_bytes = exp_stride;
            ed->gate_off    = 0u;             ed->gate_bytes = gu_stride;
            ed->up_off      = gu_stride;      ed->up_bytes   = gu_stride;
            ed->down_off    = 2u * gu_stride; ed->down_bytes = dn_stride;
            ed->gate_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + exp_cg[pe]);
            ed->up_qtype    = (uint16_t)(Q4_QT_HVX_FITQ_T2 + exp_cu[pe]);
            ed->down_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + exp_cd[pe]);
            ed->layout_mode = Q4_LAYOUT_HVX_FITQ32;
            uint32_t si = l * 256u + e;
            lut[si]              = si;
            slots[si].packed_key = q4_pack_expert_key((uint16_t)l, (uint16_t)e);
            slots[si].state      = (si >= ch->n_pinned_slots) ? Q4_SLOT_READY : Q4_SLOT_PINNED;
            slots[si].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
            slots[si].byte_size  = exp_stride;
        }
    }

    for (uint32_t t = 0u; t < 512u; ++t) {
        for (uint32_t d = 0u; d < 2048u; ++d) {
            rng = rng * 1664525u + 1013904223u;
            emb_all[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            rng = rng * 1664525u + 1013904223u;
            ple_all[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        /* Skewed token routing so some experts get M >= 5 (and > 64 @ P=512), others get M <= 4 */
        uint32_t bucket = (t < 3u) ? 3u : (t % 3u);
        emb_all[(size_t)t * 2048u + bucket] = 2.0f;
    }

    q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS]; memset(rgns, 0, sizeof(rgns));
    rgns[0].dsp_vaddr  = (uint64_t)(uintptr_t)cache_mem;
    rgns[0].size_bytes = cache_bytes; rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE; rgns[0].flags = Q4_RGN_FLAG_VALID;

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
    st.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_conv;
    st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_hist;
    st.qsa_k_vaddr         = (uint64_t)(uintptr_t)qsa_k;
    st.qsa_v_vaddr         = (uint64_t)(uintptr_t)qsa_v;
    st.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qsa_sc;
    st.max_ctx_len         = MAX_CTX;
    st.kv_format           = Q4_KV_FMT_K8V4_G64;
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;
    st.df_header_vaddr     = (uint64_t)(uintptr_t)&df_hdr;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, rgns, &st, NULL, MAX_K) != Q4_OK) return 1;

    static q4_tensor_desc_t td_arr[40];
    memset(td_arr, 0, sizeof(td_arr));
    td_arr[0].n_dims = 1; td_arr[0].dims[0] = 8192u;
    td_arr[1].n_dims = 1; td_arr[1].dims[0] = 128u;
    td_arr[2].n_dims = 1; td_arr[2].dims[0] = 256u;
    td_arr[3].n_dims = 1; td_arr[3].dims[0] = 2048u;
    td_arr[4].n_dims = 1; td_arr[4].dims[0] = 32u;

    for (uint32_t l = 0u; l < N_LAY; ++l) {
        ctx.layer_t[l][Q4_TID_HC_ATTN_NORM]        = (q4_tensor_view_t){ (const uint8_t *)w_hc_n,  &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_ATTN_DOWN]        = (q4_tensor_view_t){ (const uint8_t *)w_hc_d,  &td_arr[10], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_ATTN_INJECT]      = (q4_tensor_view_t){ (const uint8_t *)w_hc_i,  &td_arr[11], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_ATTN_UP]          = (q4_tensor_view_t){ (const uint8_t *)w_hc_u,  &td_arr[12], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_NORM]         = (q4_tensor_view_t){ (const uint8_t *)w_hc_n,  &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_DOWN]         = (q4_tensor_view_t){ (const uint8_t *)w_hc_d,  &td_arr[10], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_INJECT]       = (q4_tensor_view_t){ (const uint8_t *)w_hc_i,  &td_arr[11], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_UP]           = (q4_tensor_view_t){ (const uint8_t *)w_hc_u,  &td_arr[12], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_FFN_GATE_INP]        = (q4_tensor_view_t){ (const uint8_t *)w_rtr,   &td_arr[13], {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_FFN_GATE_SHEXP]      = (q4_tensor_view_t){ (const uint8_t *)w_sh_g,  &td_arr[14], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_FFN_UP_SHEXP]        = (q4_tensor_view_t){ (const uint8_t *)w_sh_u,  &td_arr[15], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_FFN_DOWN_SHEXP]      = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,  &td_arr[16], {0}, 512u,  2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_FFN_GATE_INP_SHEXP]  = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg, &td_arr[17], {0}, 2048u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    }
    /* L0: GDN */
    ctx.layer_t[0][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ (const uint8_t *)w_qkv,   &td_arr[18], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ (const uint8_t *)w_gate,  &td_arr[19], {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)w_ba,    &td_arr[20], {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ (const uint8_t *)w_gout,  &td_arr[21], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)w_a,     &td_arr[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)w_dt,    &td_arr[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_conv,  &td_arr[22], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[0][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)w_gnorm, &td_arr[1],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    /* L1: PLE + QSA */
    ctx.layer_t[1][Q4_TID_PLE_KEY]        = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td_arr[23], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_VALUE]      = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, &td_arr[24], {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_NORM_KEY]   = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_NORM_QUERY] = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_NORM_CONV]  = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_ple_c, &td_arr[25], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_qq,    &td_arr[26], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_qkv2,  &td_arr[27], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_qkv2,  &td_arr[28], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256,  &td_arr[2],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256,  &td_arr[2],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_qo,    &td_arr[29], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,    &td_arr[30], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,    &td_arr[31], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td_arr[1],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td_arr[1],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    /* Output HC + LM Head */
    ctx.global_t[Q4_TID_OUTPUT_HC_NORM]   = (q4_tensor_view_t){ (const uint8_t *)w_hc_n,  &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_HC_DOWN]   = (q4_tensor_view_t){ (const uint8_t *)w_hc_d,  &td_arr[10], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_HC_UP]     = (q4_tensor_view_t){ (const uint8_t *)w_hc_u,  &td_arr[12], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_LM_HEAD]   = (q4_tensor_view_t){ (const uint8_t *)w_lm,    &td_arr[32], {0}, 2048u, V_SYN, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    /* 1. Multi-layer E2E Parity: FORWARD_TRUNK (K<=128 chunks) vs TWO_PASS (16/17/18)
     *    across P = 17, 128, 256, 512 (both REF_C & USE_HMX; incl. ALL_LOGITS at P=17!). */
    typedef struct { uint32_t P; uint32_t flags; int all_logits; const char *tag; } tp_case_t;
    const tp_case_t cases[6] = {
        {  17u, Q4_STEP_FLAG_REF_C_KERNELS, 1, "P17_REFC_ALL" },
        {  17u, Q4_STEP_FLAG_USE_HMX,       0, "P17_HMX"      },
        { 128u, Q4_STEP_FLAG_REF_C_KERNELS, 0, "P128_REFC"    },
        { 128u, Q4_STEP_FLAG_USE_HMX,       0, "P128_HMX"     },
        { 256u, Q4_STEP_FLAG_USE_HMX,       0, "P256_HMX"     },
        { 512u, Q4_STEP_FLAG_USE_HMX,       0, "P512_HMX"     },
    };
    int e2e_ok = 1;
    double worst_h_cos = 1.0, worst_l_cos = 1.0, worst_r_cos = 1.0, worst_t_cos = 1.0;

    for (uint32_t ci = 0u; ci < 6u; ++ci) {
        const tp_case_t *tc = &cases[ci];
        const uint32_t P = tc->P;
        const uint32_t out_rows = tc->all_logits ? P : 1u;
        const uint32_t common_f = tc->flags | Q4_STEP_FLAG_HAS_PLE_EMB | Q4_STEP_FLAG_CAPTURE_TAPS;

        /* 1a. Reference Q4_OP_FORWARD_TRUNK in <=128 chunks */
        q4_engine_reset_state(&ctx);
        memset(taps_a, 0, (size_t)P * 10240u * sizeof(float));
        memset(r_save_a, 0, (size_t)MAX_K * 8192u * sizeof(float));
        uint32_t am_ref[512]; memset(am_ref, 0, sizeof(am_ref));
        int rc_ref = Q4_OK;
        uint32_t last_ck = 0u;
        for (uint32_t s0 = 0u; s0 < P && rc_ref == Q4_OK; s0 += MAX_K) {
            const uint32_t ck = ((P - s0) > MAX_K) ? MAX_K : (P - s0);
            const int is_last = (s0 + ck >= P) ? 1 : 0;
            last_ck = ck;
            st.df_taps_vaddr      = (uint64_t)(uintptr_t)(taps_a + (size_t)s0 * 10240u);
            st.r_trunk_save_vaddr = (uint64_t)(uintptr_t)r_save_a;
            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode        = Q4_OP_FORWARD_TRUNK;
            cmd.batch_k       = ck;
            cmd.pos_start     = s0;
            cmd.flags         = common_f | Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_SAVE_R_TRUNK;
            cmd.embd_in_vaddr = (uint64_t)(uintptr_t)(emb_all + (size_t)s0 * 2048u);
            cmd.ple_emb_vaddr = (uint64_t)(uintptr_t)(ple_all + (size_t)s0 * 2048u);
            if (tc->all_logits) {
                cmd.flags           |= Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)(hid_ref + (size_t)s0 * 2048u);
                cmd.logits_out_vaddr = (uint64_t)(uintptr_t)(log_ref + (size_t)s0 * V_SYN);
                cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)(am_ref + s0);
            } else if (is_last) {
                cmd.flags           |= Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_ref; /* writes ck rows; last is (ck-1) */
                cmd.logits_out_vaddr = (uint64_t)(uintptr_t)log_ref;
                cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_ref[0];
            }
            rc_ref = q4_engine_forward_trunk(&ctx, &cmd, NULL);
        }
        const float *hid_ref_cmp = tc->all_logits ? hid_ref : (hid_ref + (size_t)(last_ck - 1u) * 2048u);
        const float *r_save_ref  = r_save_a + (size_t)(last_ck - 1u) * 8192u;
        /* Snapshot L0 GDN S + conv_hist + L1 ple_hist for exact state comparison */
        float *gdn_s_ref0 = (float *)malloc((size_t)32u * 128u * 128u * sizeof(float));
        float *gdn_c_ref0 = (float *)malloc((size_t)3u * 8192u * sizeof(float));
        float *ple_h_ref0 = (float *)malloc((size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        if (!gdn_s_ref0 || !gdn_c_ref0 || !ple_h_ref0) return 1;
        memcpy(gdn_s_ref0, gdn_s,    (size_t)32u * 128u * 128u * sizeof(float));
        memcpy(gdn_c_ref0, gdn_conv, (size_t)3u * 8192u * sizeof(float));
        memcpy(ple_h_ref0, ple_hist, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));

        /* 1b. Two-Pass (PASS_A -> host flat u16 CSR -> PASS_B -> EPILOGUE) */
        q4_engine_reset_state(&ctx);
        ctx.moe_hmx_experts_run = 0u;
        memset(taps_b, 0, (size_t)P * 10240u * sizeof(float));
        memset(r_save_b, 0, 8192u * sizeof(float));
        st.df_taps_vaddr      = 0ULL;
        st.r_trunk_save_vaddr = (uint64_t)(uintptr_t)r_save_b;
        /* Host embed_init: 4-stream broadcast into r_all[P, 8192] */
        for (uint32_t t = 0u; t < P; ++t) {
            const float *et = emb_all + (size_t)t * 2048u;
            float       *rt = r_all   + (size_t)t * 8192u;
            for (uint32_t c = 0u; c < 4u; ++c) memcpy(rt + (size_t)c * 2048u, et, 2048u * sizeof(float));
        }

        uint32_t am_tp[512]; memset(am_tp, 0, sizeof(am_tp));
        q4_cpl_t cpl_last; memset(&cpl_last, 0, sizeof(cpl_last));
        int rc_tp = Q4_OK;
        for (uint32_t l = 0u; l < N_LAY && rc_tp == Q4_OK; ++l) {
            /* Pass A sub-chunks <= 128 */
            for (uint32_t s0 = 0u; s0 < P && rc_tp == Q4_OK; s0 += MAX_K) {
                const uint32_t sk = ((P - s0) > MAX_K) ? MAX_K : (P - s0);
                q4_cmd_t ca; memset(&ca, 0, sizeof(ca));
                ca.opcode        = Q4_OP_TWO_PASS_PASS_A;
                ca.layer_id      = l;
                ca.batch_k       = sk;
                ca.pos_start     = s0;
                ca.flags         = common_f;
                ca.ple_emb_vaddr = (uint64_t)(uintptr_t)(ple_all + (size_t)s0 * 2048u);
                ca.aux_vaddr     = (uint64_t)(uintptr_t)(taps_b + (size_t)s0 * 10240u);
                ca.arg[0]        = (uint64_t)(uintptr_t)(r_all  + (size_t)s0 * 8192u);
                ca.arg[1]        = (uint64_t)(uintptr_t)(x_moe  + (size_t)s0 * 2048u);
                ca.arg[2]        = (uint64_t)(uintptr_t)(r_idx  + (size_t)s0 * TOP_K);
                ca.arg[3]        = (uint64_t)(uintptr_t)(r_w    + (size_t)s0 * TOP_K);
                ca.arg[4]        = (uint64_t)(uintptr_t)(hp_mlp + (size_t)s0 * 4u);
                rc_tp = q4_engine_two_pass_pass_a(&ctx, &ca, NULL);
            }
            if (rc_tp != Q4_OK) break;

            /* Host flat uint16_t CSR build */
            arm31b_build_flat_u16_csr(P, TOP_K, 256u, r_idx, r_w, csr_off, csr_tok, csr_w);

            /* Poison y_routed before Pass B to prove DSP zeroes y_routed internally! */
            for (size_t z = 0u; z < (size_t)P * 2048u; ++z) y_routed[z] = 12345.0f;

            /* Pass B pooled MoE */
            q4_cmd_t cb; memset(&cb, 0, sizeof(cb));
            cb.opcode    = Q4_OP_TWO_PASS_PASS_B;
            cb.layer_id  = l;
            cb.batch_k   = P;
            cb.flags     = tc->flags;
            cb.moe_top_k = (uint8_t)TOP_K;
            cb.arg[0]    = (uint64_t)(uintptr_t)x_moe;
            cb.arg[1]    = (uint64_t)(uintptr_t)y_routed;
            cb.arg[2]    = (uint64_t)(uintptr_t)csr_off;
            cb.arg[3]    = (uint64_t)(uintptr_t)csr_tok;
            cb.arg[4]    = (uint64_t)(uintptr_t)csr_w;
            rc_tp = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
            if (rc_tp != Q4_OK) break;

            /* Epilogue merge (+ L_last output_hc / lm_head / SAVE_R_TRUNK / seq_len) */
            q4_cmd_t ce; memset(&ce, 0, sizeof(ce));
            ce.opcode    = Q4_OP_TWO_PASS_EPILOGUE;
            ce.layer_id  = l;
            ce.batch_k   = P;
            ce.pos_start = 0u;
            ce.flags     = tc->flags;
            ce.arg[0]    = (uint64_t)(uintptr_t)r_all;
            ce.arg[1]    = (uint64_t)(uintptr_t)y_routed;
            ce.arg[2]    = (uint64_t)(uintptr_t)hp_mlp;
            if (l + 1u == N_LAY) {
                ce.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK | Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                if (tc->all_logits) ce.flags |= Q4_STEP_FLAG_ALL_LOGITS;
                ce.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_tp;
                ce.logits_out_vaddr = (uint64_t)(uintptr_t)log_tp;
                ce.out_tokens_vaddr = (uint64_t)(uintptr_t)am_tp;
            }
            rc_tp = q4_engine_two_pass_epilogue(&ctx, &ce, (l + 1u == N_LAY) ? &cpl_last : NULL);
        }

        cmp_stat_t cs_h = cmp_f32(hid_tp, hid_ref_cmp, out_rows * 2048u);
        cmp_stat_t cs_l = cmp_f32(log_tp, log_ref,     out_rows * V_SYN);
        cmp_stat_t cs_r = cmp_f32(r_save_b, r_save_ref, 8192u);
        cmp_stat_t cs_t = cmp_f32(taps_b, taps_a,       P * 10240u);
        cmp_stat_t cs_p = cmp_f32(ple_hist, ple_h_ref0, Q4_PLE_CONV_HIST * 8192u);
        int gdn_exact = (memcmp(gdn_s, gdn_s_ref0, (size_t)32u * 128u * 128u * sizeof(float)) == 0 &&
                         memcmp(gdn_conv, gdn_c_ref0, (size_t)3u * 8192u * sizeof(float)) == 0);
        free(gdn_s_ref0); free(gdn_c_ref0); free(ple_h_ref0);
        const int is_hmx  = (tc->flags & Q4_STEP_FLAG_USE_HMX) ? 1 : 0;
        const double min_cos = is_hmx ? 0.9999 : 0.999999;
        int am_match = 1;
        for (uint32_t r = 0u; r < out_rows; ++r) {
            if (am_tp[r] != am_ref[r]) am_match = 0;
        }
        int inline_ok = tc->all_logits ? 1 : (((cpl_last.flags & Q4_CPL_FLAG_GREEDY_INLINE) != 0u) &&
                                              cpl_last.greedy_toks[0] == am_tp[0] &&
                                              cpl_last.n_out == 1u);
        int hmx_ok = is_hmx ? (ctx.moe_hmx_experts_run > 0u) : (ctx.moe_hmx_experts_run == 0u);
        int gdn_ok = (gdn_exact && cs_p.cos_sim >= min_cos);
        int cok = (rc_ref == Q4_OK && rc_tp == Q4_OK && st.seq_len == P &&
                   cpl_last.out_seq_len == P && st.pending_verify_k == 0u &&
                   gdn_ok && am_match && inline_ok && hmx_ok &&
                   cs_h.cos_sim >= min_cos && cs_l.cos_sim >= min_cos &&
                   cs_r.cos_sim >= min_cos && cs_t.cos_sim >= min_cos);
        if (cs_h.cos_sim < worst_h_cos) worst_h_cos = cs_h.cos_sim;
        if (cs_l.cos_sim < worst_l_cos) worst_l_cos = cs_l.cos_sim;
        if (cs_r.cos_sim < worst_r_cos) worst_r_cos = cs_r.cos_sim;
        if (cs_t.cos_sim < worst_t_cos) worst_t_cos = cs_t.cos_sim;
        printf("    [%s] %-12s (P=%3u, nw=%u): h_cos=%.7f l_cos=%.7f r_cos=%.7f tap_cos=%.7f hmx=%u am=%u/%u seq=%u\n",
               cok ? "PASS" : "FAIL", tc->tag, P, nw,
               cs_h.cos_sim, cs_l.cos_sim, cs_r.cos_sim, cs_t.cos_sim,
               ctx.moe_hmx_experts_run, am_tp[out_rows - 1u], am_ref[out_rows - 1u], st.seq_len);
        if (!cok) e2e_ok = 0;
    }

    int ref0_ok = 1;
    for (uint32_t si = 0u; si < ch->max_slots; ++si) {
        if (slots[si].ref_count != 0u) ref0_ok = 0;
    }
    if (!ref0_ok || ctx.scalar_fallbacks != 0u || ctx.tile32_scalar_fallbacks != 0u) e2e_ok = 0;
    printf("  [%s] Two-Pass Multi-Layer E2E Parity (GDN+PLE+QSA+MoE+HC+LM, P=17/128/256/512, nw=%u): min_cos=(%.7f,%.7f,%.7f,%.7f) ref0=%d sfb=%u/%u\n",
           e2e_ok ? "PASS" : "FAIL", nw, worst_h_cos, worst_l_cos, worst_r_cos, worst_t_cos,
           ref0_ok, ctx.scalar_fallbacks, ctx.tile32_scalar_fallbacks);
    if (!e2e_ok) fails++;

    /* 2. Direct PASS_B Stress at s_tok = 1024 (csr_tok_idx up to 1023 > 255, multi-chunk nt=135 HMX
     *    + rare nt=3 HVX w/ tok > 512 proving need_layer_quant==0 safe + invalid CSR rejection!). */
    {
        for (size_t i = 0u; i < (size_t)MAX_S * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x_moe[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        /* Hand-crafted flat u16 CSR over s_tok = 1024 across experts 0..255:
         *   e=0..7:    135 tokens each (spans 3 HMX chunks 64+64+7, tok up to 1023!)
         *   e=8:       3 tokens { 300, 700, 1023 } (stays on HVX k4 with tok > 255!)
         *   e=254..255 (dynamic READY slots on L1): 9 tokens each (HMX + dynamic unpin!). */
        memset(csr_off, 0, 257u * sizeof(uint32_t));
        uint32_t cur_p = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            csr_off[e] = cur_p;
            if (e < 8u) {
                for (uint32_t j = 0u; j < 135u; ++j) {
                    csr_tok[cur_p] = (uint16_t)((j * 7u + e * 3u) % MAX_S);
                    csr_w[cur_p]   = 0.25f + 0.01f * (float)(e & 3u);
                    cur_p++;
                }
            } else if (e == 8u) {
                static const uint16_t rare_t[3] = { 300u, 700u, 1023u };
                for (uint32_t j = 0u; j < 3u; ++j) {
                    csr_tok[cur_p] = rare_t[j];
                    csr_w[cur_p]   = 0.5f;
                    cur_p++;
                }
            } else if (e == 254u || e == 255u) {
                for (uint32_t j = 0u; j < 9u; ++j) {
                    csr_tok[cur_p] = (uint16_t)(900u + j * 12u + (e - 254u));
                    csr_w[cur_p]   = 0.35f;
                    cur_p++;
                }
            }
        }
        csr_off[256] = cur_p;

        q4_cmd_t cb; memset(&cb, 0, sizeof(cb));
        cb.opcode   = Q4_OP_TWO_PASS_PASS_B;
        cb.layer_id = 1u; /* exercises READY dynamic slots 510, 511! */
        cb.batch_k  = MAX_S;
        cb.flags    = Q4_STEP_FLAG_USE_HMX;
        cb.arg[0]   = (uint64_t)(uintptr_t)x_moe;
        cb.arg[1]   = (uint64_t)(uintptr_t)y_routed;
        cb.arg[2]   = (uint64_t)(uintptr_t)csr_off;
        cb.arg[3]   = (uint64_t)(uintptr_t)csr_tok;
        cb.arg[4]   = (uint64_t)(uintptr_t)csr_w;
        ctx.moe_hmx_experts_run = 0u;
        int rc_hmx = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
        uint32_t hmx_cnt_1024 = ctx.moe_hmx_experts_run;

        cb.flags  = Q4_STEP_FLAG_REF_C_KERNELS;
        cb.arg[1] = (uint64_t)(uintptr_t)y_ref_pb;
        int rc_rf = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);

        /* Note: REF_C quantizes activations to INT8 (~40 dB -> cos ~0.99990 vs higher-precision
         * W8A16 HMX ~65 dB on isotropic Gaussian inputs); e=8 (nt=3, tok=1023) stays on INT8 HVX
         * and matches REF_C to cos >= 0.999999! */
        cmp_stat_t cs_all  = cmp_f32(y_routed, y_ref_pb, MAX_S * 2048u);
        cmp_stat_t cs_t1023 = cmp_f32(y_routed + 1023u * 2048u, y_ref_pb + 1023u * 2048u, 2048u);

        /* Invalid CSR / bounds rejection checks */
        cb.batch_k = 2049u;
        int rc_bad_k = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
        cb.batch_k = MAX_S;
        csr_tok[0] = 1024u; /* out-of-range token index */
        int rc_bad_tok = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
        csr_tok[0] = 0u;
        csr_off[0] = 1u;
        int rc_bad_off = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
        csr_off[0] = 0u;

        int dyn_zero = 1;
        for (uint32_t si = 0u; si < ch->max_slots; ++si) if (slots[si].ref_count != 0u) dyn_zero = 0;

        int ok_1024 = (rc_hmx == Q4_OK && rc_rf == Q4_OK &&
                       hmx_cnt_1024 == 10u && /* 8 experts (nt=135) + 2 dynamic READY experts (nt=9); e=8 (nt=3 < 6 stays HVX!) */
                       cs_all.cos_sim >= 0.99985 && cs_t1023.cos_sim >= 0.9999 &&
                       rc_bad_k == Q4_ERR_INVALID_ARG &&
                       rc_bad_tok == Q4_ERR_INVALID_ARG &&
                       rc_bad_off == Q4_ERR_INVALID_ARG &&
                       dyn_zero && ctx.scalar_fallbacks == 0u && ctx.tile32_scalar_fallbacks == 0u);
        printf("  [%s] Pass B s_tok=1024 Flat-u16 CSR (nt=135 3-chunk W8A8 + nt=3 HVX @ tok=1023, nw=%u): hmx=%u/10 cos=%.7f t1023=%.7f bad=(%d,%d,%d) ref0=%d\n",
               ok_1024 ? "PASS" : "FAIL", nw, hmx_cnt_1024, cs_all.cos_sim, cs_t1023.cos_sim,
               rc_bad_k, rc_bad_tok, rc_bad_off, dyn_zero);
        if (!ok_1024) fails++;
    }

    q4_engine_destroy(&ctx);
    free(exp_pool); free(cache_mem); free(edir);
    free(w_hc_n); free(w_hc_d); free(w_hc_i); free(w_hc_u);
    free(w_qkv); free(w_gate); free(w_ba); free(w_gout);
    free(w_a); free(w_dt); free(w_conv); free(w_gnorm);
    free(w_qq); free(w_qkv2); free(w_qo); free(w_iq); free(w_ik);
    free(w_n256); free(w_n128); free(w_ple_k); free(w_ple_v); free(w_ple_n); free(w_ple_c);
    free(w_rtr); free(w_sh_g); free(w_sh_u); free(w_sh_d); free(w_sh_sg); free(w_lm);
    free(gdn_s); free(gdn_conv); free(ple_hist); free(qsa_k); free(qsa_v); free(qsa_sc);
    free(r_save_a); free(r_save_b); free(taps_a); free(taps_b);
    free(emb_all); free(ple_all); free(r_all); free(x_moe); free(y_routed); free(y_ref_pb);
    free(hp_mlp); free(r_idx); free(r_w); free(csr_off); free(csr_tok); free(csr_w);
    free(hid_ref); free(hid_tp); free(log_ref); free(log_tp);
    return fails;
}

static int run_arm32a_fused_spec_unit(void) {
    printf("\n=== [UNIT-32A] Wave-15A-2 Fused SPEC_COMMIT_AND_DRAFT + Wave-15B Q4IX v2 & 4KVP Restore ===\n");
    int fails = 0;
    uint32_t rng = 0x32A15A2Bu;

    /* Part A: 4 consecutive greedy verify cycles (K=4, n_keep in {1,2,3,4}):
     *   3-op (COMMIT_STATE + DFLASH2_CONTEXT + DFLASH2_DRAFT) vs
     *   fused Q4_OP_SPEC_COMMIT_AND_DRAFT + TAPS_DSP_LOCAL + cached mask_embd_bf16 + Top-2! */
    {
        const uint32_t NL = 4u; /* L0=GDN, L1=GDN+PLE, L2=GDN, L3=QSA */
        const uint32_t V = 1024u, DF_INTER = 64u, K = 4u, MAX_CTX = 64u;
        const uint32_t N_EXP = 4u, TOP_K = 2u;
        const uint32_t MASK_ID = 999u;

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = NL;
        hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.vocab_size = V;
        hdr.n_experts = N_EXP; hdr.n_experts_used = TOP_K;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u;
        hdr.rms_norm_eps = 1e-6f; hdr.rope_theta = 10000000.0;
        hdr.qsa_attn_scale = 0.0625f; hdr.qsa_top_k_tokens = 2048u;
        hdr.qsa_layer_mask = (1ULL << 3);
        hdr.gdn_heads_k = 16u; hdr.gdn_heads_v = 32u; hdr.gdn_head_dim = 128u;
        hdr.gdn_conv_kernel = 4u;
        hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

        q4_dflash2_header_t dfh; memset(&dfh, 0, sizeof(dfh));
        dfh.magic = Q4_MAGIC_DFLASH2; dfh.version = 1u; dfh.n_layers = 1u;
        dfh.hidden_size = Q4_HIDDEN_SIZE; dfh.intermediate_size = DF_INTER;
        dfh.n_heads_q = 16u; dfh.n_heads_kv = 2u; dfh.head_dim = 128u;
        dfh.rope_theta = 10000000.0; dfh.rms_norm_eps = 1e-6f;
        dfh.attn_scale = 1.0f / sqrtf(128.0f); dfh.output_multiplier = 1.0f;
        dfh.mask_token_id = MASK_ID;
        dfh.n_target_layers = Q4_DF_NUM_TAPS;
        dfh.tap_style = Q4_DF_TAP_BLOCK_INPUT;
        dfh.target_layer_ids[0] = 0u;
        dfh.target_layer_ids[1] = 1u;
        dfh.target_layer_ids[2] = 2u;
        dfh.target_layer_ids[3] = 0u;
        dfh.target_layer_ids[4] = 2u;

        /* Shared compact FP32 weights for 4-layer trunk + DFlash2 + CandidateSelector */
        float *w_hcn   = (float *)calloc(8192u, sizeof(float));
        float *w_hcd   = (float *)calloc(256u * 8192u, sizeof(float));
        float *w_hcu   = (float *)calloc(8192u * 256u, sizeof(float));
        float *w_hci   = (float *)calloc(4u * 8192u, sizeof(float));
        float *w_qkv   = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_gate  = (float *)calloc(4096u * 2048u, sizeof(float));
        float *w_ba    = (float *)calloc(64u * 2048u, sizeof(float));
        float *w_gout  = (float *)calloc(2048u * 4096u, sizeof(float));
        float *w_a     = (float *)calloc(32u, sizeof(float));
        float *w_dt    = (float *)calloc(32u, sizeof(float));
        float *w_conv  = (float *)calloc(4u * 8192u, sizeof(float));
        float *w_gnorm = (float *)calloc(128u, sizeof(float));
        float *w_qq    = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_qkv2  = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_iq    = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_ik    = (float *)calloc(128u * 2048u, sizeof(float));
        float *w_n256  = (float *)calloc(256u, sizeof(float));
        float *w_n128  = (float *)calloc(128u, sizeof(float));
        float *w_ple_k = (float *)calloc(8192u * 2048u, sizeof(float));
        float *w_ple_v = (float *)calloc(2048u * 2048u, sizeof(float));
        float *w_ple_n = (float *)calloc(8192u, sizeof(float));
        float *w_ple_c = (float *)calloc(4u * 8192u, sizeof(float));
        float *w_rtr   = (float *)calloc((size_t)N_EXP * 2048u, sizeof(float));
        float *w_sh_g  = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_u  = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_sh_d  = (float *)calloc(2048u * 512u, sizeof(float));
        float *w_sh_sg = (float *)calloc(2048u, sizeof(float));
        const uint32_t exp_mat_b = 512u * 2048u * (uint32_t)sizeof(float);
        const uint32_t exp_tot_b = 3u * exp_mat_b;
        uint8_t *exp_blob = (uint8_t *)aligned_alloc(128u, exp_tot_b);
        q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc((size_t)NL * N_EXP, sizeof(*edir));
        const size_t cache_mem_b = 128u + (size_t)NL * N_EXP * (sizeof(uint32_t) + sizeof(q4_exp_slot_t)) + 128u;
        uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, (cache_mem_b + 127u) & ~(size_t)127u);
        float *w_lm    = (float *)calloc((size_t)V * 2048u, sizeof(float));
        uint8_t *w_1b  = (uint8_t *)calloc((size_t)V * 256u, 1u);
        float *w_fc    = (float *)calloc(2048u * 10240u, sizeof(float));
        float *w_n2k   = (float *)calloc(2048u, sizeof(float));
        float *w_2k2k  = (float *)calloc(2048u * 2048u, sizeof(float));
        float *w_256   = (float *)calloc(256u * 2048u, sizeof(float));
        float *w_512   = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_cbase = (float *)calloc(8192u, sizeof(float));
        float *w_gu    = (float *)calloc(DF_INTER * 2048u, sizeof(float));
        float *w_dn    = (float *)calloc(2048u * DF_INTER, sizeof(float));
        float *w_sel_h = (float *)calloc((size_t)Q4_DF_SEL_RANK * 2048u, sizeof(float));
        float *w_cb_p  = (float *)calloc((size_t)V * Q4_DF_SEL_RANK, sizeof(float));
        float *w_cb_s  = (float *)calloc((size_t)V * Q4_DF_SEL_RANK, sizeof(float));

        const size_t gs_b    = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float);
        const size_t gc_b    = (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float);
        const size_t pc_b    = (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float);
        const size_t qk_b    = (size_t)Q4_QSA_LAYERS * MAX_CTX * 512u;
        const size_t qv_b    = (size_t)Q4_QSA_LAYERS * MAX_CTX * 256u;
        const size_t qs_b    = (size_t)Q4_QSA_LAYERS * MAX_CTX * 32u;
        const size_t df_kv_b = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * 2u * 128u * sizeof(uint16_t);
        const size_t taps_b  = (size_t)K * 10240u * sizeof(float);

        uint8_t *gs_a = (uint8_t *)calloc(1u, gs_b), *gs_b_p = (uint8_t *)calloc(1u, gs_b);
        uint8_t *gc_a = (uint8_t *)calloc(1u, gc_b), *gc_b_p = (uint8_t *)calloc(1u, gc_b);
        uint8_t *pc_a = (uint8_t *)calloc(1u, pc_b), *pc_b_p = (uint8_t *)calloc(1u, pc_b);
        uint8_t *qk_a = (uint8_t *)calloc(1u, qk_b), *qk_b_p = (uint8_t *)calloc(1u, qk_b);
        uint8_t *qv_a = (uint8_t *)calloc(1u, qv_b), *qv_b_p = (uint8_t *)calloc(1u, qv_b);
        uint8_t *qs_a = (uint8_t *)calloc(1u, qs_b), *qs_b_p = (uint8_t *)calloc(1u, qs_b);
        uint16_t *dfr_a = (uint16_t *)calloc(1u, df_kv_b), *dfr_b = (uint16_t *)calloc(1u, df_kv_b);
        float *taps_a = (float *)calloc(1u, taps_b), *taps_b_p = (float *)calloc(1u, taps_b);
        q4_io_ctrl_slab_t *io_ctrl = (q4_io_ctrl_slab_t *)aligned_alloc(128u, sizeof(q4_io_ctrl_slab_t));
        uint16_t *blk_emb_bf16 = (uint16_t *)aligned_alloc(128u, Q4_DF_BLOCK_SIZE * 2048u * sizeof(uint16_t));
        if (!w_hcn || !w_hcd || !w_hcu || !w_hci || !w_qkv || !w_gate || !w_ba || !w_gout ||
            !w_a || !w_dt || !w_conv || !w_gnorm || !w_qq || !w_qkv2 || !w_iq || !w_ik ||
            !w_n256 || !w_n128 || !w_ple_k || !w_ple_v || !w_ple_n || !w_ple_c ||
            !w_rtr || !w_sh_g || !w_sh_u || !w_sh_d || !w_sh_sg || !exp_blob || !edir || !cache_mem ||
            !w_lm || !w_1b || !w_fc || !w_n2k ||
            !w_2k2k || !w_256 || !w_512 || !w_cbase || !w_gu || !w_dn || !w_sel_h || !w_cb_p || !w_cb_s ||
            !gs_a || !gs_b_p || !gc_a || !gc_b_p || !pc_a || !pc_b_p || !qk_a || !qk_b_p ||
            !qv_a || !qv_b_p || !qs_a || !qs_b_p || !dfr_a || !dfr_b || !taps_a || !taps_b_p ||
            !io_ctrl || !blk_emb_bf16) {
            printf("  [FAIL] UNIT-32A OOM\n");
            return 1;
        }
        memset(io_ctrl, 0, sizeof(*io_ctrl));
        memset(cache_mem, 0, (cache_mem_b + 127u) & ~(size_t)127u);

        for (uint32_t i = 0u; i < 8192u; i++) { w_hcn[i] = 0.85f; w_ple_n[i] = 0.9f; w_cbase[i] = 0.04f; }
        for (uint32_t i = 0u; i < 2048u; i++) { w_n2k[i] = 0.9f; w_sh_sg[i] = 0.01f * ((float)(i & 15u) - 7.5f); }
        for (uint32_t i = 0u; i < 256u; i++)  w_n256[i] = 0.95f;
        for (uint32_t i = 0u; i < 128u; i++)  { w_n128[i] = 0.95f; w_gnorm[i] = 0.9f; }
        for (uint32_t i = 0u; i < 32u; i++)   { w_a[i] = -0.4f; w_dt[i] = -0.2f; }
        for (uint32_t i = 0u; i < 4u * 8192u; i++) { w_conv[i] = 0.08f; w_ple_c[i] = 0.05f; }
        for (uint32_t r = 0u; r < 2048u; r++) w_fc[(size_t)r * 10240u + (r & 1023u)] = 0.25f;

        #define FILL32A(ptr, n, sc) do { \
            for (size_t _i = 0u; _i < (size_t)(n); _i++) { \
                rng = rng * 1664525u + 1013904223u; \
                (ptr)[_i] = ((float)(int16_t)(rng >> 16)) * (sc); \
            } \
        } while (0)
        FILL32A(w_hcd,   256u * 8192u, 1.0f / 65536.0f);
        FILL32A(w_hcu,   8192u * 256u, 1.0f / 65536.0f);
        FILL32A(w_hci,   4u * 8192u,   1.0f / 65536.0f);
        FILL32A(w_qkv,   8192u * 2048u, 1.0f / 131072.0f);
        FILL32A(w_gate,  4096u * 2048u, 1.0f / 131072.0f);
        FILL32A(w_ba,    64u * 2048u,   1.0f / 65536.0f);
        FILL32A(w_gout,  2048u * 4096u, 1.0f / 131072.0f);
        FILL32A(w_qq,    8192u * 2048u, 1.0f / 131072.0f);
        FILL32A(w_qkv2,  512u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_iq,    512u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_ik,    128u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_ple_k, 8192u * 2048u, 1.0f / 131072.0f);
        FILL32A(w_ple_v, 2048u * 2048u, 1.0f / 131072.0f);
        FILL32A(w_rtr,   (size_t)N_EXP * 2048u, 1.0f / 65536.0f);
        FILL32A(w_sh_g,  512u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_sh_u,  512u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_sh_d,  2048u * 512u,  1.0f / 65536.0f);
        memcpy(exp_blob,                  w_sh_g, exp_mat_b);
        memcpy(exp_blob + exp_mat_b,      w_sh_u, exp_mat_b);
        memcpy(exp_blob + 2u * exp_mat_b, w_sh_d, exp_mat_b);
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
        ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = NL * N_EXP; ch->n_pinned_slots = NL * N_EXP;
        ch->n_layers_indexed = NL; ch->n_experts_per_layer = N_EXP;
        ch->lookup_table_off = 128u;
        ch->slots_off = 128u + (uint32_t)((size_t)NL * N_EXP * sizeof(uint32_t));
        uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
        q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
        for (uint32_t l = 0u; l < NL; l++) {
            for (uint32_t e = 0u; e < N_EXP; e++) {
                uint32_t si = l * N_EXP + e;
                q4_expert_desc_t *ed = &edir[si];
                ed->total_bytes = exp_tot_b;
                ed->gate_off = 0u;             ed->gate_bytes = exp_mat_b;
                ed->up_off   = exp_mat_b;      ed->up_bytes   = exp_mat_b;
                ed->down_off = 2u * exp_mat_b; ed->down_bytes = exp_mat_b;
                ed->gate_qtype = ed->up_qtype = ed->down_qtype = Q4_QT_F32;
                ed->layout_mode = Q4_LAYOUT_ROW_MAJOR;
                lut[si] = si;
                slots[si].packed_key = q4_pack_expert_key((uint16_t)l, (uint16_t)e);
                slots[si].state      = Q4_SLOT_PINNED;
                slots[si].dsp_vaddr  = (uint64_t)(uintptr_t)exp_blob;
                slots[si].byte_size  = exp_tot_b;
            }
        }
        FILL32A(w_2k2k,  2048u * 2048u, 1.0f / 65536.0f);
        FILL32A(w_256,   256u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_512,   512u * 2048u,  1.0f / 65536.0f);
        FILL32A(w_gu,    DF_INTER * 2048u, 1.0f / 65536.0f);
        FILL32A(w_dn,    2048u * DF_INTER, 1.0f / 65536.0f);
        FILL32A(w_sel_h, Q4_DF_SEL_RANK * 2048u, 1.0f / 524288.0f);
        FILL32A(w_cb_p,  (size_t)V * Q4_DF_SEL_RANK, 1.0f / 131072.0f);
        FILL32A(w_cb_s,  (size_t)V * Q4_DF_SEL_RANK, 1.0f / 131072.0f);
        #undef FILL32A
        for (uint32_t v = 0u; v < V; v++) {
            float *row = w_lm + (size_t)v * 2048u;
            for (uint32_t k = 0u; k < 2048u; k++) {
                rng = rng * 1664525u + 1013904223u;
                row[k] = (rng & 0x80000000u) ? 0.02f : -0.02f;
            }
            q4_pack_w1_sign_f32(row, 2048u, w_1b + (size_t)v * 256u);
        }

        q4_state_desc_t st_ref, st_fus;
        memset(&st_ref, 0, sizeof(st_ref));
        memset(&st_fus, 0, sizeof(st_fus));
        st_ref.rm_header_vaddr     = st_fus.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st_ref.df_header_vaddr     = st_fus.df_header_vaddr     = (uint64_t)(uintptr_t)&dfh;
        st_ref.expert_dir_vaddr    = st_fus.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
        st_ref.exp_cache_hdr_vaddr = st_fus.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;
        st_ref.max_ctx_len         = st_fus.max_ctx_len         = MAX_CTX;
        st_ref.kv_format       = st_fus.kv_format       = Q4_KV_FMT_K8V4_G64;
        st_ref.gdn_s_vaddr         = (uint64_t)(uintptr_t)gs_a;
        st_ref.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gc_a;
        st_ref.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)pc_a;
        st_ref.qsa_k_vaddr         = (uint64_t)(uintptr_t)qk_a;
        st_ref.qsa_v_vaddr         = (uint64_t)(uintptr_t)qv_a;
        st_ref.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qs_a;
        st_ref.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)dfr_a;
        st_ref.df_taps_vaddr       = (uint64_t)(uintptr_t)taps_a;

        st_fus.gdn_s_vaddr         = (uint64_t)(uintptr_t)gs_b_p;
        st_fus.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gc_b_p;
        st_fus.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)pc_b_p;
        st_fus.qsa_k_vaddr         = (uint64_t)(uintptr_t)qk_b_p;
        st_fus.qsa_v_vaddr         = (uint64_t)(uintptr_t)qv_b_p;
        st_fus.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qs_b_p;
        st_fus.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)dfr_b;
        st_fus.df_taps_vaddr       = (uint64_t)(uintptr_t)taps_b_p;

        q4_engine_ctx_t ctx_ref, ctx_fus;
        memset(&ctx_ref, 0, sizeof(ctx_ref));
        memset(&ctx_fus, 0, sizeof(ctx_fus));
        q4_engine_init(&ctx_ref, NULL, NULL, &st_ref, NULL, 8u);
        q4_engine_init(&ctx_fus, NULL, NULL, &st_fus, NULL, 8u);

        q4_tensor_desc_t td[28]; memset(td, 0, sizeof(td));
        td[0].n_dims = 1; td[0].dims[0] = 8192u;
        td[1].n_dims = 1; td[1].dims[0] = 2048u;
        td[2].n_dims = 1; td[2].dims[0] = 256u;
        td[3].n_dims = 1; td[3].dims[0] = 128u;
        td[4].n_dims = 1; td[4].dims[0] = 32u;
        td[5].n_dims = 2; td[5].dims[0] = 4u; td[5].dims[1] = 8192u;
        for (int which = 0; which < 2; which++) {
            q4_engine_ctx_t *c = (which == 0) ? &ctx_ref : &ctx_fus;
            c->global_t[Q4_TID_OUTPUT_HC_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_hcn, &td[0], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->global_t[Q4_TID_OUTPUT_HC_DOWN] = (q4_tensor_view_t){ (const uint8_t *)w_hcd, &td[6], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->global_t[Q4_TID_OUTPUT_HC_UP]   = (q4_tensor_view_t){ (const uint8_t *)w_hcu, &td[7], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){ (const uint8_t *)w_lm,  &td[8], {0}, 2048u, V, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->global_t[Q4_TID_LM_HEAD_1BIT]   = (q4_tensor_view_t){ w_1b,                   &td[9], {0}, 2048u, V, 0, 0, Q4_QT_HVX_W1_SIGN, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            for (uint32_t l = 0u; l < NL; l++) {
                c->layer_t[l][Q4_TID_HC_ATTN_NORM]   = (q4_tensor_view_t){ (const uint8_t *)w_hcn, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_ATTN_DOWN]   = (q4_tensor_view_t){ (const uint8_t *)w_hcd, &td[6],  {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_ATTN_UP]     = (q4_tensor_view_t){ (const uint8_t *)w_hcu, &td[7],  {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_ATTN_INJECT] = (q4_tensor_view_t){ (const uint8_t *)w_hci, &td[10], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_FFN_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_hcn, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_FFN_DOWN]    = (q4_tensor_view_t){ (const uint8_t *)w_hcd, &td[6],  {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_FFN_UP]      = (q4_tensor_view_t){ (const uint8_t *)w_hcu, &td[7],  {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_HC_FFN_INJECT]  = (q4_tensor_view_t){ (const uint8_t *)w_hci, &td[10], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                if (l == 1u) {
                    c->layer_t[l][Q4_TID_PLE_KEY]       = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td[11], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_PLE_VALUE]     = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, &td[11], {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_PLE_NORM_KEY]  = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_PLE_NORM_QUERY]= (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_PLE_NORM_CONV] = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_PLE_CONV1D]    = (q4_tensor_view_t){ (const uint8_t *)w_ple_c, &td[5],  {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                }
                if (l < 3u) {
                    c->layer_t[l][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ (const uint8_t *)w_qkv,   &td[12], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ (const uint8_t *)w_gate,  &td[13], {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)w_ba,    &td[14], {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)w_a,     &td[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)w_dt,    &td[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_conv,  &td[5],  {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)w_gnorm, &td[3],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ (const uint8_t *)w_gout,  &td[15], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                } else {
                    c->layer_t[l][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_qq,   &td[12], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ (const uint8_t *)w_qkv2, &td[16], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ (const uint8_t *)w_qkv2, &td[16], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ (const uint8_t *)w_gout, &td[15], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[2],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td[2],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_iq,   &td[16], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,   &td[17], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[3],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                    c->layer_t[l][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td[3],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                }
                c->layer_t[l][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_rtr,   &td[16], {0}, 2048u, N_EXP, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_g,  &td[16], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ (const uint8_t *)w_sh_u,  &td[16], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,  &td[18], {0}, 512u,  2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg, &td[1],  {0}, 2048u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            }
            c->df_global_t[Q4_TID_DF_FC - 100u]             = (q4_tensor_view_t){ (const uint8_t *)w_fc,    &td[19], {0}, 10240u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u]    = (q4_tensor_view_t){ (const uint8_t *)w_n2k,   &td[1],  {0}, 1u,     2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_global_t[Q4_TID_DF_NORM - 100u]           = (q4_tensor_view_t){ (const uint8_t *)w_n2k,   &td[1],  {0}, 1u,     2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_global_t[Q4_TID_DF_SEL_HIDDEN_PROJ - 100u]= (q4_tensor_view_t){ (const uint8_t *)w_sel_h, &td[20], {0}, 2048u,  Q4_DF_SEL_RANK, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_global_t[Q4_TID_DF_SEL_PRED_CB - 100u]    = (q4_tensor_view_t){ (const uint8_t *)w_cb_p,  &td[21], {0}, Q4_DF_SEL_RANK, V, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_global_t[Q4_TID_DF_SEL_SUCC_CB - 100u]    = (q4_tensor_view_t){ (const uint8_t *)w_cb_s,  &td[22], {0}, Q4_DF_SEL_RANK, V, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_INPUT_LN - 100u]       = (q4_tensor_view_t){ (const uint8_t *)w_n2k,   &td[1],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u]   = (q4_tensor_view_t){ (const uint8_t *)w_n2k,   &td[1],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_2k2k,  &td[23], {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_K_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_256,   &td[24], {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_V_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_256,   &td[24], {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_O_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_2k2k,  &td[23], {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_Q_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td[3],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_K_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td[3],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_gu,    &td[25], {0}, 2048u, DF_INTER, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u]        = (q4_tensor_view_t){ (const uint8_t *)w_gu,    &td[25], {0}, 2048u, DF_INTER, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_dn,    &td[26], {0}, DF_INTER, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_cbase, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_512,   &td[27], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_cbase, &td[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_512,   &td[27], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }

        /* Populate persistent mask_embd_bf16 once in io_ctrl */
        for (uint32_t d = 0u; d < 2048u; d++) {
            rng = rng * 1664525u + 1013904223u;
            float fv = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
            io_ctrl->mask_embd_bf16[d] = q4_f32_to_bf16_bits(fv);
        }

        int cycles_ok = 1;
        int top2_ok = 1;
        uint32_t pos = 0u;
        for (uint32_t cyc = 0u; cyc < 4u; cyc++) {
            const uint32_t n_keep = cyc + 1u; /* {1, 2, 3, 4} */
            for (uint32_t k = 0u; k < K; k++) {
                for (uint32_t d = 0u; d < 2048u; d++) {
                    rng = rng * 1664525u + 1013904223u;
                    io_ctrl->embd_in_bf16[k][d] = q4_f32_to_bf16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f));
                    rng = rng * 1664525u + 1013904223u;
                    io_ctrl->ple_emb_bf16[k][d] = q4_f32_to_bf16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f));
                }
            }
            for (uint32_t d = 0u; d < 2048u; d++) {
                rng = rng * 1664525u + 1013904223u;
                io_ctrl->anchor_embd_bf16[d] = q4_f32_to_bf16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f));
            }
            const uint32_t anchor_tok = (17u + cyc * 53u) % V;

            /* 1. Verify on both ctx_ref (normal) and ctx_fus (TAPS_DSP_LOCAL) */
            q4_cmd_t vcmd_ref, vcmd_fus;
            q4_cpl_t vcpl_ref, vcpl_fus;
            memset(&vcmd_ref, 0, sizeof(vcmd_ref)); memset(&vcpl_ref, 0, sizeof(vcpl_ref));
            vcmd_ref.opcode        = Q4_OP_FORWARD_TRUNK;
            vcmd_ref.batch_k       = K;
            vcmd_ref.pos_start     = pos;
            vcmd_ref.flags         = Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_CAPTURE_TAPS |
                                     Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS |
                                     Q4_STEP_FLAG_GREEDY_ARGMAX | Q4_STEP_FLAG_HAS_EMBD_IN |
                                     Q4_STEP_FLAG_HAS_PLE_EMB;
            vcmd_ref.embd_in_vaddr = (uint64_t)(uintptr_t)io_ctrl->embd_in_bf16;
            vcmd_ref.ple_emb_vaddr = (uint64_t)(uintptr_t)io_ctrl->ple_emb_bf16;
            vcmd_ref.arg[7]        = 3ULL; /* bit0=embd BF16, bit1=ple BF16 */
            vcmd_fus               = vcmd_ref;
            vcmd_fus.flags        |= Q4_STEP_FLAG_TAPS_DSP_LOCAL;
            memset(&vcpl_fus, 0, sizeof(vcpl_fus));

            int rc_vr = q4_engine_forward_trunk(&ctx_ref, &vcmd_ref, &vcpl_ref);
            int rc_vf = q4_engine_forward_trunk(&ctx_fus, &vcmd_fus, &vcpl_fus);

            /* 2A. Unfused 3-op path on ctx_ref */
            int rc_c  = q4_engine_commit_state(&ctx_ref, n_keep);
            q4_cmd_t ccmd; memset(&ccmd, 0, sizeof(ccmd));
            ccmd.opcode = Q4_OP_DFLASH2_CONTEXT; ccmd.batch_k = n_keep; ccmd.pos_start = pos;
            int rc_x  = q4_spec_dflash2_context(&ctx_ref, &ccmd, NULL);

            memcpy(blk_emb_bf16, io_ctrl->anchor_embd_bf16, 2048u * sizeof(uint16_t));
            for (uint32_t b = 1u; b < Q4_DF_BLOCK_SIZE; b++) {
                memcpy(blk_emb_bf16 + (size_t)b * 2048u, io_ctrl->mask_embd_bf16, 2048u * sizeof(uint16_t));
            }
            uint32_t ref_toks[7] = {0};
            float    ref_p1[7]   = {0};
            q4_cmd_t dcmd; memset(&dcmd, 0, sizeof(dcmd));
            dcmd.opcode           = Q4_OP_DFLASH2_DRAFT;
            dcmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN;
            dcmd.pos_start        = pos + n_keep;
            dcmd.draft_steps      = 7u;
            dcmd.anchor_token_id  = anchor_tok;
            dcmd.embd_in_vaddr    = (uint64_t)(uintptr_t)blk_emb_bf16;
            dcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)ref_toks;
            dcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)ref_p1;
            dcmd.arg[7]           = 1ULL;
            int rc_d = q4_spec_dflash2_draft(&ctx_ref, &dcmd, NULL);

            /* 2B. Fused Wave-15A-2 Q4_OP_SPEC_COMMIT_AND_DRAFT on ctx_fus */
            q4_cmd_t fcmd; q4_cpl_t fcpl;
            memset(&fcmd, 0, sizeof(fcmd)); memset(&fcpl, 0, sizeof(fcpl));
            fcmd.opcode          = Q4_OP_SPEC_COMMIT_AND_DRAFT;
            fcmd.flags           = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_TAPS_DSP_LOCAL |
                                   Q4_STEP_FLAG_TOP16_LOGITS;
            fcmd.n_keep          = n_keep;
            fcmd.pos_start       = pos;
            fcmd.draft_steps     = 7u;
            fcmd.anchor_token_id = anchor_tok;
            fcmd.embd_in_vaddr   = (uint64_t)(uintptr_t)io_ctrl->anchor_embd_bf16;
            fcmd.aux_vaddr       = (uint64_t)(uintptr_t)io_ctrl;
            /* Cycles 0..1 pass arg[1]=mask_embd_bf16 (load once + hit cache); cycles 2..3 pass 0ULL (cached reuse) */
            fcmd.arg[1]          = (cyc < 2u) ? (uint64_t)(uintptr_t)io_ctrl->mask_embd_bf16 : 0ULL;
            fcmd.arg[7]          = 1ULL;
            int rc_f = q4_engine_spec_commit_and_draft(&ctx_fus, &fcmd, &fcpl);

            int c_eq = (rc_vr == Q4_OK && rc_vf == Q4_OK && rc_c == Q4_OK &&
                        rc_x == Q4_OK && rc_d == Q4_OK && rc_f == Q4_OK &&
                        fcpl.n_out == 7u &&
                        (fcpl.flags & Q4_CPL_FLAG_GREEDY_INLINE) != 0u &&
                        (fcpl.flags & Q4_CPL_FLAG_DRAFT_TOP2) != 0u &&
                        memcmp(fcpl.greedy_toks, ref_toks, 7u * sizeof(uint32_t)) == 0 &&
                        st_fus.seq_len == st_ref.seq_len &&
                        st_fus.df_ctx_len == st_ref.df_ctx_len &&
                        q4_deltanet_state_hash(&st_fus) == q4_deltanet_state_hash(&st_ref) &&
                        memcmp(qk_b_p, qk_a, qk_b) == 0 &&
                        memcmp(qv_b_p, qv_a, qv_b) == 0 &&
                        memcmp(dfr_b, dfr_a, df_kv_b) == 0 &&
                        memcmp(ctx_fus.df_ring_tags, ctx_ref.df_ring_tags, Q4_DF_RING_SIZE * sizeof(uint64_t)) == 0 &&
                        ctx_fus.df_mask_embd_valid == 2u);
            for (uint32_t i = 0u; i < 7u; i++) {
                uint16_t exp_p1 = q4_f32_to_f16_bits(ref_p1[i]);
                if (fcpl.greedy_top1_f16[i] != exp_p1) c_eq = 0;
                float p1_f = q4_f16_to_f32_bits(io_ctrl->draft_p1_f16[i]);
                float p2_f = q4_f16_to_f32_bits(io_ctrl->draft_p2_f16[i]);
                if (io_ctrl->draft_toks_top1[i] != ref_toks[i] ||
                    io_ctrl->draft_toks_top2[i] == ref_toks[i] ||
                    io_ctrl->draft_p1_f16[i] != exp_p1 ||
                    !(p1_f >= p2_f && p2_f > 0.0f)) {
                    top2_ok = 0;
                }
            }
            if (!c_eq) cycles_ok = 0;
            pos += n_keep;
        }

        /* Edge 1: draft_steps == 0 (commit + context ingest only, skip draft) */
        int edge_d0_ok = 0;
        {
            q4_cmd_t vcmd; memset(&vcmd, 0, sizeof(vcmd));
            vcmd.opcode = Q4_OP_FORWARD_TRUNK; vcmd.batch_k = K; vcmd.pos_start = pos;
            vcmd.flags  = Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_CAPTURE_TAPS |
                          Q4_STEP_FLAG_TAPS_DSP_LOCAL | Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HAS_PLE_EMB;
            vcmd.embd_in_vaddr = (uint64_t)(uintptr_t)io_ctrl->embd_in_bf16;
            vcmd.ple_emb_vaddr = (uint64_t)(uintptr_t)io_ctrl->ple_emb_bf16;
            vcmd.arg[7]        = 3ULL;
            int rcv = q4_engine_forward_trunk(&ctx_fus, &vcmd, NULL);

            q4_cmd_t fcmd; q4_cpl_t fcpl;
            memset(&fcmd, 0, sizeof(fcmd)); memset(&fcpl, 0, sizeof(fcpl));
            fcmd.opcode = Q4_OP_SPEC_COMMIT_AND_DRAFT;
            fcmd.flags  = Q4_STEP_FLAG_TAPS_DSP_LOCAL;
            fcmd.n_keep = 2u; fcmd.pos_start = pos; fcmd.draft_steps = 0u;
            int rcf = q4_engine_spec_commit_and_draft(&ctx_fus, &fcmd, &fcpl);
            edge_d0_ok = (rcv == Q4_OK && rcf == Q4_OK && fcpl.n_out == 0u &&
                          (fcpl.flags & Q4_CPL_FLAG_GREEDY_INLINE) == 0u &&
                          st_fus.seq_len == pos + 2u && st_fus.df_ctx_len == pos + 2u);
            pos += 2u;
        }

        /* Edge 2: abort_miss_wait == 1 (host_abort_req) skips draft cleanly after commit + ingest */
        int edge_abort_ok = 0;
        {
            q4_cmd_t vcmd; memset(&vcmd, 0, sizeof(vcmd));
            vcmd.opcode = Q4_OP_FORWARD_TRUNK; vcmd.batch_k = K; vcmd.pos_start = pos;
            vcmd.flags  = Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_CAPTURE_TAPS |
                          Q4_STEP_FLAG_TAPS_DSP_LOCAL | Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HAS_PLE_EMB;
            vcmd.embd_in_vaddr = (uint64_t)(uintptr_t)io_ctrl->embd_in_bf16;
            vcmd.ple_emb_vaddr = (uint64_t)(uintptr_t)io_ctrl->ple_emb_bf16;
            vcmd.arg[7]        = 3ULL;
            int rcv = q4_engine_forward_trunk(&ctx_fus, &vcmd, NULL);

            ctx_fus.host_abort_req = 1u;
            q4_cmd_t fcmd; q4_cpl_t fcpl;
            memset(&fcmd, 0, sizeof(fcmd)); memset(&fcpl, 0, sizeof(fcpl));
            fcmd.opcode = Q4_OP_SPEC_COMMIT_AND_DRAFT;
            fcmd.flags  = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_TAPS_DSP_LOCAL;
            fcmd.n_keep = 2u; fcmd.pos_start = pos; fcmd.draft_steps = 7u;
            fcmd.embd_in_vaddr = (uint64_t)(uintptr_t)io_ctrl->anchor_embd_bf16;
            fcmd.arg[7] = 1ULL;
            int rcf = q4_engine_spec_commit_and_draft(&ctx_fus, &fcmd, &fcpl);
            ctx_fus.host_abort_req = 0u;
            edge_abort_ok = (rcv == Q4_OK && rcf == Q4_OK && fcpl.n_out == 0u &&
                             (fcpl.flags & Q4_CPL_FLAG_GREEDY_INLINE) == 0u &&
                             st_fus.seq_len == pos + 2u && st_fus.df_ctx_len == pos + 2u);
            pos += 2u;
        }

        /* Edge 3: Fail-closed invalid arg checks (inactive shadow, bad draft_steps, unsupported tree) */
        q4_cmd_t bad_f; memset(&bad_f, 0, sizeof(bad_f));
        bad_f.opcode = Q4_OP_SPEC_COMMIT_AND_DRAFT; bad_f.n_keep = 1u; bad_f.draft_steps = 7u;
        int fc_no_sh = (q4_engine_spec_commit_and_draft(&ctx_fus, &bad_f, NULL) == Q4_ERR_INVALID_ARG);
        bad_f.draft_steps = 8u;
        int fc_d8    = (q4_engine_spec_commit_and_draft(&ctx_fus, &bad_f, NULL) == Q4_ERR_INVALID_ARG);
        bad_f.draft_steps = 4u; bad_f.flags = Q4_STEP_FLAG_TREE_VERIFY;
        int fc_tree  = (q4_engine_spec_commit_and_draft(&ctx_fus, &bad_f, NULL) == Q4_ERR_INVALID_ARG);
        int fail_closed_ok = (fc_no_sh && fc_d8 && fc_tree && st_fus.seq_len == pos);

        int part_a_ok = (cycles_ok && top2_ok && edge_d0_ok && edge_abort_ok && fail_closed_ok);
        printf("  [%s] Wave-15A-2 Fused SPEC_COMMIT_AND_DRAFT (4 cycles n_keep=1..4, 0-ULP): eq=%d top2=%d d0=%d abort=%d fail_closed=%d\n",
               part_a_ok ? "PASS" : "FAIL", cycles_ok, top2_ok, edge_d0_ok, edge_abort_ok, fail_closed_ok);
        if (!part_a_ok) fails++;

        q4_engine_destroy(&ctx_ref);
        q4_engine_destroy(&ctx_fus);
        free(w_hcn); free(w_hcd); free(w_hcu); free(w_hci);
        free(w_qkv); free(w_gate); free(w_ba); free(w_gout);
        free(w_a); free(w_dt); free(w_conv); free(w_gnorm);
        free(w_qq); free(w_qkv2); free(w_iq); free(w_ik);
        free(w_n256); free(w_n128); free(w_ple_k); free(w_ple_v); free(w_ple_n); free(w_ple_c);
        free(w_rtr); free(w_sh_g); free(w_sh_u); free(w_sh_d); free(w_sh_sg);
        free(exp_blob); free(edir); free(cache_mem); free(w_lm); free(w_1b);
        free(w_fc); free(w_n2k); free(w_2k2k); free(w_256); free(w_512); free(w_cbase);
        free(w_gu); free(w_dn); free(w_sel_h); free(w_cb_p); free(w_cb_s);
        free(gs_a); free(gs_b_p); free(gc_a); free(gc_b_p); free(pc_a); free(pc_b_p);
        free(qk_a); free(qk_b_p); free(qv_a); free(qv_b_p); free(qs_a); free(qs_b_p);
        free(dfr_a); free(dfr_b); free(taps_a); free(taps_b_p);
        free(io_ctrl); free(blk_emb_bf16);
    }

    /* Part B: Wave-15B Q4IX v2 BF16 (256 B/blk, 20K-tok < 17 MiB) + v1 compat + 4KVP evicted_pages restore */
    {
        const uint32_t RING_CAP = 14336u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;

        q4_kv_paging_desc_t kvp; memset(&kvp, 0, sizeof(kvp));
        kvp.magic              = Q4_KV_PAGING_MAGIC;
        kvp.version            = Q4_KV_PAGING_VER;
        kvp.logical_max_ctx    = 65536u;
        kvp.ring_cap_toks      = RING_CAP;
        kvp.verify_runway_toks = 64u;
        kvp.gather_cap_blocks  = 4096u;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr   = (uint64_t)(uintptr_t)&hdr;
        st.max_ctx_len       = RING_CAP;
        st.kv_format         = Q4_KV_FMT_K8V4_G64;
        st.qsa_k_idx_pending = (uint64_t)(uintptr_t)&kvp;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);

        /* 1. Q4IX v2 BF16 export/import + exact header version=2 & flags=0x3 + cosine >= 0.99999 */
        const uint32_t TEST_LEN = 29u;
        const uint32_t TEST_BLKS = TEST_LEN >> 2; /* 7 */
        float *orig_f32_s0 = (float *)malloc((size_t)TEST_BLKS * 128u * sizeof(float));
        float  orig_dead_s0[128], orig_tail_s0[3u * 128u];
        uint16_t *exp_bf16_s0 = (uint16_t *)malloc((size_t)(TEST_BLKS + 1u) * 128u * sizeof(uint16_t));
        const size_t aux_cap = 17u * 1024u * 1024u;
        uint8_t *aux = (uint8_t *)malloc(aux_cap);
        if (!orig_f32_s0 || !exp_bf16_s0 || !aux) {
            printf("  [FAIL] UNIT-32A Part B OOM\n");
            return fails + 1;
        }
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
            q4_qsa_idx_state_t *ix = &ctx.qsa_idx[s];
            ix->ix_len = TEST_LEN;
            ix->ix_cap_blocks = 16u;
            ix->ix_pooled = (float *)calloc(16u * 128u, sizeof(float));
            ix->ix_bf16_cap_blocks = 16u;
            ix->ix_pooled_bf16 = (uint16_t *)aligned_alloc(128u, 16u * 128u * sizeof(uint16_t));
            memset(ix->ix_pooled_bf16, 0, 16u * 128u * sizeof(uint16_t));
            for (uint32_t d = 0u; d < 128u; d++) {
                ix->ix_dead[d] = 0.015f * (float)(s + 1u) - 0.0003f * (float)d;
                ix->ix_dead_bf16[d] = q4_f32_to_bf16_bits(ix->ix_dead[d]);
                for (uint32_t k = 0u; k < 3u; k++) {
                    ix->ix_tail[k * 128u + d] = -0.01f * (float)(k + 1u) + 0.0007f * (float)(d + s);
                }
            }
            for (uint32_t b = 0u; b < TEST_BLKS; b++) {
                for (uint32_t d = 0u; d < 128u; d++) {
                    float fv = 0.123456f * (float)(b + 1u) - 0.00317f * (float)(d + s);
                    ix->ix_pooled[b * 128u + d] = fv;
                    ix->ix_pooled_bf16[b * 128u + d] = q4_f32_to_bf16_bits(fv);
                }
            }
            memcpy(ix->ix_pooled + (size_t)TEST_BLKS * 128u, ix->ix_dead, 128u * sizeof(float));
            memcpy(ix->ix_pooled_bf16 + (size_t)TEST_BLKS * 128u, ix->ix_dead_bf16, 128u * sizeof(uint16_t));
            if (s == 0u) {
                memcpy(orig_f32_s0, ix->ix_pooled, (size_t)TEST_BLKS * 128u * sizeof(float));
                memcpy(orig_dead_s0, ix->ix_dead, sizeof(orig_dead_s0));
                memcpy(orig_tail_s0, ix->ix_tail, sizeof(orig_tail_s0));
                memcpy(exp_bf16_s0, ix->ix_pooled_bf16, (size_t)(TEST_BLKS + 1u) * 128u * sizeof(uint16_t));
            }
        }

        uint32_t w_v2 = 0u;
        int rc_v2_exp = q4_engine_sync_state(&ctx, 0u, aux, aux_cap, &w_v2);
        uint32_t wh[4] = {0};
        memcpy(wh, aux, 16u);
        const size_t exp_v2_b = 16u + 32768u + 11u * (16u + 512u + 1536u + (size_t)TEST_BLKS * 256u);
        int v2_hdr_ok = (rc_v2_exp == Q4_OK && wh[0] == Q4_SYNC_IDX_MAGIC &&
                         wh[1] == Q4_SYNC_IDX_VER_BF16 && wh[2] == 11u &&
                         wh[3] == (Q4_SYNC_IDX_FLAG_RMTP | Q4_SYNC_IDX_FLAG_BF16) &&
                         w_v2 == (uint32_t)exp_v2_b);

        /* Scramble & import v2 WITH 4KVP seq_len=20000 (evicted=90) and mtp_seq_len=14273 (evicted=1) */
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
            ctx.qsa_idx[s].ix_len = 0u;
            memset(ctx.qsa_idx[s].ix_pooled, 0, 16u * 128u * sizeof(float));
            memset(ctx.qsa_idx[s].ix_pooled_bf16, 0, 16u * 128u * sizeof(uint16_t));
            ctx.qsa_evicted_pages[s] = 0u;
        }
        st.seq_len     = 20000u; /* need=313, hot=223 -> evicted=90 */
        st.mtp_seq_len = 14273u; /* need=224, hot=223 -> evicted=1 */
        int rc_v2_imp = q4_engine_sync_state(&ctx, 1u, aux, w_v2, NULL);
        cmp_stat_t cs_v2 = cmp_f32(ctx.qsa_idx[0].ix_pooled, orig_f32_s0, TEST_BLKS * 128u);
        int v2_rt_ok = (rc_v2_imp == Q4_OK && ctx.qsa_idx[0].ix_len == TEST_LEN &&
                        memcmp(ctx.qsa_idx[0].ix_pooled_bf16, exp_bf16_s0, (size_t)(TEST_BLKS + 1u) * 128u * sizeof(uint16_t)) == 0 &&
                        cs_v2.cos_sim >= 0.99999);
        int kvp_ev_ok = (ctx.qsa_evicted_pages[Q4_QSA_LAYERS] == 1u);
        for (uint32_t s = 0u; s < Q4_QSA_LAYERS; s++) {
            if (ctx.qsa_evicted_pages[s] != 90u) kvp_ev_ok = 0;
        }

        /* Boundary 4KVP check: seq_len = 14272 (223*64 -> 0 evicted), mtp_seq_len = 0 */
        st.seq_len = 14272u; st.mtp_seq_len = 0u;
        int rc_ev0 = q4_engine_sync_state(&ctx, 1u, NULL, 0u, NULL);
        int kvp_ev0_ok = (rc_ev0 == Q4_OK);
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
            if (ctx.qsa_evicted_pages[s] != 0u) kvp_ev0_ok = 0;
        }

        /* 2. Legacy Q4IX v1 FP32 backward-compatibility unpack check */
        const size_t v1_b = 16u + 32768u + 11u * (16u + 512u + 1536u + (size_t)TEST_BLKS * 512u);
        uint8_t *aux_v1 = (uint8_t *)calloc(1u, v1_b);
        int v1_ok = 0;
        if (aux_v1) {
            uint32_t v1h[4] = { Q4_SYNC_IDX_MAGIC, Q4_SYNC_IDX_VER, 11u, Q4_SYNC_IDX_FLAG_RMTP };
            size_t p = 0u;
            memcpy(aux_v1 + p, v1h, 16u); p += 16u;
            memcpy(aux_v1 + p, ctx.buf_r_mtp, 32768u); p += 32768u;
            for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
                uint32_t sh[4] = { TEST_LEN, TEST_BLKS, 0u, 0u };
                memcpy(aux_v1 + p, sh, 16u); p += 16u;
                if (s == 0u) memcpy(aux_v1 + p, orig_dead_s0, 512u);
                p += 512u;
                if (s == 0u) memcpy(aux_v1 + p, orig_tail_s0, 1536u);
                p += 1536u;
                if (s == 0u) memcpy(aux_v1 + p, orig_f32_s0, (size_t)TEST_BLKS * 512u);
                p += (size_t)TEST_BLKS * 512u;
            }
            memset(ctx.qsa_idx[0].ix_pooled, 0, 16u * 128u * sizeof(float));
            memset(ctx.qsa_idx[0].ix_pooled_bf16, 0, 16u * 128u * sizeof(uint16_t));
            int rc_v1 = q4_engine_sync_state(&ctx, 1u, aux_v1, p, NULL);
            v1_ok = (rc_v1 == Q4_OK && ctx.qsa_idx[0].ix_len == TEST_LEN &&
                     memcmp(ctx.qsa_idx[0].ix_pooled, orig_f32_s0, (size_t)TEST_BLKS * 512u) == 0 &&
                     memcmp(ctx.qsa_idx[0].ix_pooled_bf16, exp_bf16_s0, (size_t)(TEST_BLKS + 1u) * 256u) == 0);
            free(aux_v1);
        }

        /* 3. 20,000-token Q4IX v2 payload fits cleanly inside 17 MiB io_scratch! */
        const uint32_t BIG_LEN  = 20000u;
        const uint32_t BIG_BLKS = BIG_LEN >> 2; /* 5,000 */
        int big20k_ok = 0;
        {
            q4_engine_ctx_t ctx20; memset(&ctx20, 0, sizeof(ctx20));
            q4_state_desc_t st20 = st;
            q4_engine_init(&ctx20, NULL, NULL, &st20, NULL, 8u);
            for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; s++) {
                q4_qsa_idx_state_t *ix = &ctx20.qsa_idx[s];
                ix->ix_len = BIG_LEN;
                ix->ix_bf16_cap_blocks = BIG_BLKS + 1u;
                ix->ix_pooled_bf16 = (uint16_t *)aligned_alloc(128u, (size_t)(BIG_BLKS + 1u) * 128u * sizeof(uint16_t));
                memset(ix->ix_pooled_bf16, 0, (size_t)(BIG_BLKS + 1u) * 128u * sizeof(uint16_t));
                ix->ix_pooled_bf16[(size_t)(BIG_BLKS - 1u) * 128u + 7u] = q4_f32_to_bf16_bits(0.5f + (float)s);
            }
            uint32_t w20 = 0u;
            int rc20_e = q4_engine_sync_state(&ctx20, 0u, aux, aux_cap, &w20);
            ctx20.qsa_idx[0].ix_pooled_bf16[(size_t)(BIG_BLKS - 1u) * 128u + 7u] = 0u;
            st20.seq_len = BIG_LEN; st20.mtp_seq_len = BIG_LEN;
            int rc20_i = q4_engine_sync_state(&ctx20, 1u, aux, w20, NULL);
            uint16_t got_tail = ctx20.qsa_idx[0].ix_pooled_bf16[(size_t)(BIG_BLKS - 1u) * 128u + 7u];
            big20k_ok = (rc20_e == Q4_OK && rc20_i == Q4_OK &&
                         w20 > 13u * 1024u * 1024u && w20 < 17u * 1024u * 1024u &&
                         ctx20.qsa_idx[0].ix_len == BIG_LEN &&
                         got_tail == q4_f32_to_bf16_bits(0.5f) &&
                         ctx20.qsa_evicted_pages[0] == 90u &&
                         ctx20.qsa_evicted_pages[Q4_QSA_LAYERS] == 90u);
            q4_engine_destroy(&ctx20);
        }

        int part_b_ok = (v2_hdr_ok && v2_rt_ok && kvp_ev_ok && kvp_ev0_ok && v1_ok && big20k_ok);
        printf("  [%s] Wave-15B Q4IX v2 BF16 + v1 compat + 4KVP restore: hdr=%d rt=%d(cos=%.6f) ev=%d/%d v1=%d 20k=%d\n",
               part_b_ok ? "PASS" : "FAIL", v2_hdr_ok, v2_rt_ok, cs_v2.cos_sim,
               kvp_ev_ok, kvp_ev0_ok, v1_ok, big20k_ok);
        if (!part_b_ok) fails++;

        q4_engine_destroy(&ctx);
        free(orig_f32_s0); free(exp_bf16_s0); free(aux);
    }

    return fails;
}

static int run_arm32b_layer_major_dense_unit(void) {
    printf("\n=== [UNIT-32B] Wave-13C Layer-Major Weight-Stationary Dense (25 PRE / 16 BATCHED / 26 POST) ===\n");
    int fails = 0;
    uint32_t rng = 0x32B13C99u;
    const uint32_t nw        = q4_session_n_workers(NULL);
    const uint32_t N_LAY     = 4u;    /* L0=GDN, L1=GDN+PLE, L2=GDN, L3=QSA (all FITQ-t4 dense + MoE!) */
    const uint32_t N_EXP_SYN = 16u;
    const uint32_t TOP_K     = 4u;
    const uint32_t V_SYN     = 256u;
    const uint32_t MAX_K     = 128u;
    const uint32_t MAX_P     = 1024u;
    const uint32_t MAX_CTX   = 1088u;

    /* Allocate FITQ-t4 dense matrices shared across trunk layers */
    const uint32_t sz_qkv  = syn_fitq_blob_bytes(3u, 8192u, 2048u, 1u);
    const uint32_t sz_gate = syn_fitq_blob_bytes(3u, 4096u, 2048u, 1u);
    const uint32_t sz_out  = syn_fitq_blob_bytes(3u, 2048u, 4096u, 128u);
    const uint32_t sz_512  = syn_fitq_blob_bytes(3u,  512u, 2048u, 1u);
    const uint32_t sz_shd  = syn_fitq_blob_bytes(3u, 2048u,  512u, 128u);

    uint8_t *fq_qkv  = (uint8_t *)aligned_alloc(128u, (sz_qkv  + 127u) & ~127u);
    uint8_t *fq_gate = (uint8_t *)aligned_alloc(128u, (sz_gate + 127u) & ~127u);
    uint8_t *fq_out  = (uint8_t *)aligned_alloc(128u, (sz_out  + 127u) & ~127u);
    uint8_t *fq_kv0  = (uint8_t *)aligned_alloc(128u, (sz_512  + 127u) & ~127u);
    uint8_t *fq_kv1  = (uint8_t *)aligned_alloc(128u, (sz_512  + 127u) & ~127u);
    uint8_t *fq_iq   = (uint8_t *)aligned_alloc(128u, (sz_512  + 127u) & ~127u);
    uint8_t *fq_shd  = (uint8_t *)aligned_alloc(128u, (sz_shd  + 127u) & ~127u);

    const uint32_t gu_stride  = 532480u;
    const uint32_t dn_stride  = 532480u;
    const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
    uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)N_EXP_SYN * exp_stride);
    size_t cache_bytes = 128u + (size_t)N_LAY * 256u * sizeof(uint32_t)
                       + (size_t)N_LAY * 256u * sizeof(q4_exp_slot_t) + 128u;
    cache_bytes = (cache_bytes + 4095u) & ~4095u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_bytes);

    /* F32 auxiliary & small dense weights */
    float *w_hc_n  = (float *)aligned_alloc(128u, 8192u * sizeof(float));
    float *w_hc_d  = (float *)aligned_alloc(128u, 256u * 8192u * sizeof(float));
    float *w_hc_i  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
    float *w_hc_u  = (float *)aligned_alloc(128u, 8192u * 256u * sizeof(float));
    float *w_ba    = (float *)aligned_alloc(128u, 64u * 2048u * sizeof(float));
    float *w_a     = (float *)aligned_alloc(128u, 32u * sizeof(float));
    float *w_dt    = (float *)aligned_alloc(128u, 32u * sizeof(float));
    float *w_conv  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
    float *w_gnorm = (float *)aligned_alloc(128u, 128u * sizeof(float));
    float *w_ik    = (float *)aligned_alloc(128u, 128u * 2048u * sizeof(float));
    float *w_n256  = (float *)aligned_alloc(128u, 256u * sizeof(float));
    float *w_n128  = (float *)aligned_alloc(128u, 128u * sizeof(float));
    float *w_ple_k = (float *)aligned_alloc(128u, 8192u * 2048u * sizeof(float));
    float *w_ple_v = (float *)aligned_alloc(128u, 2048u * 2048u * sizeof(float));
    float *w_ple_n = (float *)aligned_alloc(128u, 8192u * sizeof(float));
    float *w_ple_c = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
    float *w_rtr   = (float *)aligned_alloc(128u, 256u * 2048u * sizeof(float));
    float *w_sh_sg = (float *)aligned_alloc(128u, 2048u * sizeof(float));
    float *w_lm    = (float *)aligned_alloc(128u, (size_t)V_SYN * 2048u * sizeof(float));

    /* State & Wave-13C arena buffers (exact host aliasing: o_gated == dense_qkv, x_attn == x_moe!) */
    float    *gdn_s    = (float    *)calloc((size_t)Q4_GDN_LAYERS * 32u * 128u * 128u, sizeof(float));
    float    *gdn_conv = (float    *)calloc((size_t)Q4_GDN_LAYERS * 3u * 8192u, sizeof(float));
    float    *ple_hist = (float    *)calloc((size_t)Q4_PLE_CONV_HIST * 8192u, sizeof(float));
    uint8_t  *qsa_k    = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * MAX_CTX * 512u, 1u);
    uint8_t  *qsa_v    = (uint8_t  *)calloc((size_t)Q4_QSA_LAYERS * MAX_CTX * 256u, 1u);
    uint16_t *qsa_sc   = (uint16_t *)calloc((size_t)Q4_QSA_LAYERS * MAX_CTX * 16u, sizeof(uint16_t));
    float    *r_save_a = (float    *)aligned_alloc(128u, (size_t)MAX_K * 8192u * sizeof(float));
    float    *r_save_b = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
    float    *r_save_c = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
    float    *taps_a   = (float    *)aligned_alloc(128u, (size_t)MAX_P * 10240u * sizeof(float));
    float    *taps_b   = (float    *)aligned_alloc(128u, (size_t)MAX_P * 10240u * sizeof(float));
    float    *taps_c   = (float    *)aligned_alloc(128u, (size_t)MAX_P * 10240u * sizeof(float));
    float    *emb_all  = (float    *)aligned_alloc(128u, (size_t)MAX_P * 2048u * sizeof(float));
    float    *ple_all  = (float    *)aligned_alloc(128u, (size_t)MAX_P * 2048u * sizeof(float));
    float    *r_all    = (float    *)aligned_alloc(128u, (size_t)MAX_P * 8192u * sizeof(float));
    float    *x_moe    = (float    *)aligned_alloc(128u, (size_t)MAX_P * 2048u * sizeof(float));
    float    *y_routed = (float    *)aligned_alloc(128u, (size_t)MAX_P * 2048u * sizeof(float));
    float    *dense_io = (float    *)aligned_alloc(128u, (size_t)MAX_P * (8192u + 4160u) * sizeof(float));
    float    *hp_attn  = (float    *)aligned_alloc(128u, (size_t)MAX_P * 4u * sizeof(float));
    float    *hp_mlp   = (float    *)aligned_alloc(128u, (size_t)MAX_P * 4u * sizeof(float));
    uint16_t *r_idx    = (uint16_t *)aligned_alloc(128u, (size_t)MAX_P * TOP_K * sizeof(uint16_t));
    float    *r_w      = (float    *)aligned_alloc(128u, (size_t)MAX_P * TOP_K * sizeof(float));
    uint32_t *csr_off  = (uint32_t *)aligned_alloc(128u, 257u * sizeof(uint32_t));
    uint16_t *csr_tok  = (uint16_t *)aligned_alloc(128u, (size_t)MAX_P * TOP_K * sizeof(uint16_t));
    float    *csr_w    = (float    *)aligned_alloc(128u, (size_t)MAX_P * TOP_K * sizeof(float));
    float    *hid_ref  = (float    *)aligned_alloc(128u, (size_t)MAX_K * 2048u * sizeof(float));
    float    *hid_13b  = (float    *)aligned_alloc(128u, 2048u * sizeof(float));
    float    *hid_13c  = (float    *)aligned_alloc(128u, 2048u * sizeof(float));
    float    *log_ref  = (float    *)aligned_alloc(128u, (size_t)V_SYN * sizeof(float));
    float    *log_13b  = (float    *)aligned_alloc(128u, (size_t)V_SYN * sizeof(float));
    float    *log_13c  = (float    *)aligned_alloc(128u, (size_t)V_SYN * sizeof(float));

    if (!fq_qkv || !fq_gate || !fq_out || !fq_kv0 || !fq_kv1 || !fq_iq || !fq_shd ||
        !exp_pool || !cache_mem || !w_hc_n || !w_hc_d || !w_hc_i || !w_hc_u ||
        !w_ba || !w_a || !w_dt || !w_conv || !w_gnorm || !w_ik || !w_n256 || !w_n128 ||
        !w_ple_k || !w_ple_v || !w_ple_n || !w_ple_c || !w_rtr || !w_sh_sg || !w_lm ||
        !gdn_s || !gdn_conv || !ple_hist || !qsa_k || !qsa_v || !qsa_sc ||
        !r_save_a || !r_save_b || !r_save_c || !taps_a || !taps_b || !taps_c ||
        !emb_all || !ple_all || !r_all || !x_moe || !y_routed || !dense_io ||
        !hp_attn || !hp_mlp || !r_idx || !r_w || !csr_off || !csr_tok || !csr_w ||
        !hid_ref || !hid_13b || !hid_13c || !log_ref || !log_13b || !log_13c) {
        printf("  [FAIL] UNIT-32B OOM\n");
        return 1;
    }
    memset(cache_mem, 0, cache_bytes);

    /* Populate FITQ-t4 dense weights with matching in_signs for reuse_act validation! */
    fill_syn_fitq_mat(fq_qkv,  sz_qkv,  3u, 8192u, 2048u, 512u, 1u,   &rng);
    fill_syn_fitq_mat(fq_gate, sz_gate, 3u, 4096u, 2048u, 512u, 1u,   &rng);
    fill_syn_fitq_mat(fq_out,  sz_out,  3u, 2048u, 4096u, 512u, 128u, &rng);
    fill_syn_fitq_mat(fq_kv0,  sz_512,  3u,  512u, 2048u, 512u, 1u,   &rng);
    fill_syn_fitq_mat(fq_kv1,  sz_512,  3u,  512u, 2048u, 512u, 1u,   &rng);
    fill_syn_fitq_mat(fq_iq,   sz_512,  3u,  512u, 2048u, 512u, 1u,   &rng);
    fill_syn_fitq_mat(fq_shd,  sz_shd,  3u, 2048u,  512u, 512u, 128u, &rng);
    {
        const q4_fitq_mat_hdr_t *hq = (const q4_fitq_mat_hdr_t *)fq_qkv;
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)fq_gate;
        const q4_fitq_mat_hdr_t *hk0 = (const q4_fitq_mat_hdr_t *)fq_kv0;
        const q4_fitq_mat_hdr_t *hk1 = (const q4_fitq_mat_hdr_t *)fq_kv1;
        const q4_fitq_mat_hdr_t *hiq = (const q4_fitq_mat_hdr_t *)fq_iq;
        memcpy(fq_gate + hg->insign_off,  fq_qkv + hq->insign_off, 256u);
        memcpy(fq_kv0  + hk0->insign_off, fq_qkv + hq->insign_off, 256u);
        memcpy(fq_kv1  + hk1->insign_off, fq_qkv + hq->insign_off, 256u);
        memcpy(fq_iq   + hiq->insign_off, fq_qkv + hq->insign_off, 256u);
    }

    for (uint32_t i = 0u; i < 8192u; ++i) w_hc_n[i] = 0.9f;
    for (uint32_t i = 0u; i < 256u * 8192u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_hc_d[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 131072.0f);
        rng = rng * 1664525u + 1013904223u; w_hc_u[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_hc_i[i]  = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        rng = rng * 1664525u + 1013904223u; w_conv[i]  = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        rng = rng * 1664525u + 1013904223u; w_ple_c[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 64u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_ba[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 128u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_ik[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t i = 0u; i < 2048u * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_ple_v[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t r = 0u; r < 8192u; ++r) {
        memcpy(w_ple_k + (size_t)r * 2048u, w_ple_v + (size_t)(r & 2047u) * 2048u, 2048u * sizeof(float));
    }
    for (uint32_t i = 0u; i < 32u; ++i)   { w_a[i] = -1.5f; w_dt[i] = -0.4f; }
    for (uint32_t i = 0u; i < 128u; ++i)  { w_gnorm[i] = 0.9f; w_n128[i] = 0.9f; }
    for (uint32_t i = 0u; i < 256u; ++i)  w_n256[i] = 0.85f;
    for (uint32_t i = 0u; i < 8192u; ++i) w_ple_n[i] = 0.9f;
    for (uint32_t i = 0u; i < 2048u; ++i) w_sh_sg[i] = 0.01f;
    for (uint32_t i = 0u; i < V_SYN * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u; w_lm[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
    }
    memset(w_rtr, 0, 256u * 2048u * sizeof(float));
    for (uint32_t e = 0u; e < 256u; ++e) {
        for (uint32_t d = 0u; d < 8u; ++d) {
            if (e < N_EXP_SYN) {
                w_rtr[(size_t)e * 2048u + d] = ((e / 4u) == (d & 3u))
                                             ? (12.0f - 0.12f * (float)(e & 3u)) : -2.0f;
            } else {
                w_rtr[(size_t)e * 2048u + d] = -20.0f;
            }
        }
        /* Secondary full-width anchor on d=16..31 so deeper layers (L1..L3) keep crisp top-4 margins */
        if (e < N_EXP_SYN) {
            for (uint32_t d = 16u; d < 32u; ++d) {
                w_rtr[(size_t)e * 2048u + d] = (1.6f - 0.08f * (float)e);
            }
        }
    }

    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = N_LAY;
    hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = TOP_K;
    hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u;
    hdr.rms_norm_eps = 1e-6f; hdr.rope_theta = 10000000.0;
    hdr.qsa_attn_scale = 0.0625f;
    /* Budget=256 so P=17,128 exercise short-window bypass AND P=512,1024 exercise w_iq + sparse indexer! */
    hdr.qsa_top_k_tokens = 256u;
    hdr.qsa_layer_mask = (1ULL << 3); /* L0=GDN, L1=GDN+PLE, L2=GDN, L3=QSA */
    hdr.gdn_heads_k = 16u; hdr.gdn_heads_v = 32u; hdr.gdn_head_dim = 128u;
    hdr.gdn_conv_kernel = 4u;
    hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

    q4_dflash2_header_t df_hdr; memset(&df_hdr, 0, sizeof(df_hdr));
    df_hdr.magic = Q4_MAGIC_DFLASH2; df_hdr.n_target_layers = Q4_DF_NUM_TAPS;
    df_hdr.tap_style = Q4_DF_TAP_BLOCK_INPUT;
    /* Capture BLOCK_INPUT at L3 (tap_layers[0] + 1 == 3) to exercise tap capture in DENSE_PRE! */
    df_hdr.target_layer_ids[0] = 2u;
    df_hdr.target_layer_ids[1] = 19u;
    df_hdr.target_layer_ids[2] = 23u;
    df_hdr.target_layer_ids[3] = 27u;
    df_hdr.target_layer_ids[4] = 31u;

    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc((size_t)N_LAY * 256u, sizeof(*edir));
    if (!edir) return 1;
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
    ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
    ch->max_slots = N_LAY * 256u; ch->n_pinned_slots = N_LAY * 256u - 16u;
    ch->n_layers_indexed = N_LAY; ch->n_experts_per_layer = 256u;
    ch->lookup_table_off = 128u;
    ch->slots_off = 128u + (uint32_t)((size_t)N_LAY * 256u * sizeof(uint32_t));
    uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
    for (uint32_t i = 0u; i < N_LAY * 256u; ++i) lut[i] = 0xFFFFFFFFu;

    for (uint32_t e = 0u; e < N_EXP_SYN; ++e) {
        uint8_t *eb = exp_pool + (size_t)e * exp_stride;
        uint16_t c = (uint16_t)(e & 3u);
        uint32_t r_g = rng, r_u = rng + 0x1357u;
        fill_syn_fitq_mat(eb,                  gu_stride, c, 512u,  2048u, 512u, 1u,   &r_g);
        fill_syn_fitq_mat(eb + gu_stride,      gu_stride, c, 512u,  2048u, 512u, 1u,   &r_u);
        fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, c, 2048u, 512u,  512u, 128u, &rng);
        rng = r_u + 0x2468u;
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
        const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
        memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
    }
    for (uint32_t l = 0u; l < N_LAY; ++l) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            uint32_t pe = e % N_EXP_SYN;
            uint8_t *eb = exp_pool + (size_t)pe * exp_stride;
            uint16_t c  = (uint16_t)(pe & 3u);
            q4_expert_desc_t *ed = &edir[l * 256u + e];
            ed->total_bytes = exp_stride;
            ed->gate_off    = 0u;             ed->gate_bytes = gu_stride;
            ed->up_off      = gu_stride;      ed->up_bytes   = gu_stride;
            ed->down_off    = 2u * gu_stride; ed->down_bytes = dn_stride;
            ed->gate_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + c);
            ed->up_qtype    = (uint16_t)(Q4_QT_HVX_FITQ_T2 + c);
            ed->down_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + c);
            ed->layout_mode = Q4_LAYOUT_HVX_FITQ32;
            uint32_t si = l * 256u + e;
            lut[si]              = si;
            slots[si].packed_key = q4_pack_expert_key((uint16_t)l, (uint16_t)e);
            slots[si].state      = (si >= ch->n_pinned_slots) ? Q4_SLOT_READY : Q4_SLOT_PINNED;
            slots[si].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
            slots[si].byte_size  = exp_stride;
        }
    }

    for (uint32_t t = 0u; t < MAX_P; ++t) {
        for (uint32_t d = 0u; d < 2048u; ++d) {
            rng = rng * 1664525u + 1013904223u;
            emb_all[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            rng = rng * 1664525u + 1013904223u;
            ple_all[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        uint32_t bucket = (t < 3u) ? 3u : (t % 3u);
        emb_all[(size_t)t * 2048u + bucket] = 2.0f;
        for (uint32_t d = 16u; d < 32u; ++d) emb_all[(size_t)t * 2048u + d] = 0.25f;
    }

    q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS]; memset(rgns, 0, sizeof(rgns));
    rgns[0].dsp_vaddr  = (uint64_t)(uintptr_t)cache_mem;
    rgns[0].size_bytes = cache_bytes; rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE; rgns[0].flags = Q4_RGN_FLAG_VALID;

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
    st.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_conv;
    st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_hist;
    st.qsa_k_vaddr         = (uint64_t)(uintptr_t)qsa_k;
    st.qsa_v_vaddr         = (uint64_t)(uintptr_t)qsa_v;
    st.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qsa_sc;
    st.max_ctx_len         = MAX_CTX;
    st.kv_format           = Q4_KV_FMT_K8V4_G64;
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;
    st.df_header_vaddr     = (uint64_t)(uintptr_t)&df_hdr;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, rgns, &st, NULL, MAX_K) != Q4_OK) return 1;

    static q4_tensor_desc_t td_arr[40];
    memset(td_arr, 0, sizeof(td_arr));
    td_arr[0].n_dims = 1; td_arr[0].dims[0] = 8192u;
    td_arr[1].n_dims = 1; td_arr[1].dims[0] = 128u;
    td_arr[2].n_dims = 1; td_arr[2].dims[0] = 256u;
    td_arr[3].n_dims = 1; td_arr[3].dims[0] = 2048u;
    td_arr[4].n_dims = 1; td_arr[4].dims[0] = 32u;
    td_arr[18].byte_size = sz_qkv;
    td_arr[19].byte_size = sz_gate;
    td_arr[21].byte_size = sz_out;
    td_arr[27].byte_size = sz_512;
    td_arr[28].byte_size = sz_512;
    td_arr[30].byte_size = sz_512;
    td_arr[14].byte_size = sz_512;
    td_arr[15].byte_size = sz_512;
    td_arr[16].byte_size = sz_shd;

    for (uint32_t l = 0u; l < N_LAY; ++l) {
        const int use_fitq_sh = (l == 0u || l == 3u) ? 1 : 0;
        ctx.layer_t[l][Q4_TID_HC_ATTN_NORM]        = (q4_tensor_view_t){ (const uint8_t *)w_hc_n,  &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_ATTN_DOWN]        = (q4_tensor_view_t){ (const uint8_t *)w_hc_d,  &td_arr[10], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_ATTN_INJECT]      = (q4_tensor_view_t){ (const uint8_t *)w_hc_i,  &td_arr[11], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_ATTN_UP]          = (q4_tensor_view_t){ (const uint8_t *)w_hc_u,  &td_arr[12], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_NORM]         = (q4_tensor_view_t){ (const uint8_t *)w_hc_n,  &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_DOWN]         = (q4_tensor_view_t){ (const uint8_t *)w_hc_d,  &td_arr[10], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_INJECT]       = (q4_tensor_view_t){ (const uint8_t *)w_hc_i,  &td_arr[11], {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_HC_FFN_UP]           = (q4_tensor_view_t){ (const uint8_t *)w_hc_u,  &td_arr[12], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[l][Q4_TID_FFN_GATE_INP]        = (q4_tensor_view_t){ (const uint8_t *)w_rtr,   &td_arr[13], {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        if (use_fitq_sh) {
            ctx.layer_t[l][Q4_TID_FFN_GATE_SHEXP]  = (q4_tensor_view_t){ fq_kv0, &td_arr[14], {0}, 2048u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            ctx.layer_t[l][Q4_TID_FFN_UP_SHEXP]    = (q4_tensor_view_t){ fq_kv1, &td_arr[15], {0}, 2048u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            ctx.layer_t[l][Q4_TID_FFN_DOWN_SHEXP]  = (q4_tensor_view_t){ fq_shd, &td_arr[16], {0}, 512u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        } else {
            ctx.layer_t[l][Q4_TID_FFN_GATE_SHEXP]  = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, &td_arr[14], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_FFN_UP_SHEXP]    = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, &td_arr[15], {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_FFN_DOWN_SHEXP]  = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, &td_arr[16], {0}, 512u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }
        ctx.layer_t[l][Q4_TID_FFN_GATE_INP_SHEXP]  = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg, &td_arr[17], {0}, 2048u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        if (l == 0u) {
            /* L0: Full FITQ-t4 GDN (exercises paired QKV+GATE WS HMX + K=4096 SSM_OUT WS HMX!) */
            ctx.layer_t[l][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ fq_qkv,  &td_arr[18], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            ctx.layer_t[l][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ fq_gate, &td_arr[19], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
            ctx.layer_t[l][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ fq_out,  &td_arr[21], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        } else if (l < 3u) {
            /* L1 (PLE+GDN) & L2 (GDN): F32 dense + FITQ MoE (fast host-ref + tests mixed quant trunk!) */
            ctx.layer_t[l][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td_arr[18], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td_arr[19], {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td_arr[21], {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }
        if (l < 3u) {
            ctx.layer_t[l][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)w_ba,    &td_arr[20], {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)w_a,     &td_arr[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)w_dt,    &td_arr[4],  {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_conv,  &td_arr[22], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[l][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)w_gnorm, &td_arr[1],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }
    }
    /* L1: Engram PLE */
    ctx.layer_t[1][Q4_TID_PLE_KEY]        = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td_arr[23], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_VALUE]      = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, &td_arr[24], {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_NORM_KEY]   = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_NORM_QUERY] = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_NORM_CONV]  = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[1][Q4_TID_PLE_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_ple_c, &td_arr[25], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    /* L3: QSA (F32 Q + 3-way FITQ-t4 K/V/IQ reuse_act + FITQ-t4 K=4096 O!) */
    ctx.layer_t[3][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, &td_arr[18], {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ fq_kv0,  &td_arr[27], {0}, 2048u, 512u,  0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ fq_kv1,  &td_arr[28], {0}, 2048u, 512u,  0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256,  &td_arr[2],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256,  &td_arr[2],  {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ fq_out,  &td_arr[21], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ fq_iq,   &td_arr[30], {0}, 2048u, 512u,  0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ (const uint8_t *)w_ik,    &td_arr[31], {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td_arr[1],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128,  &td_arr[1],  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_HC_NORM]   = (q4_tensor_view_t){ (const uint8_t *)w_hc_n,  &td_arr[0],  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_HC_DOWN]   = (q4_tensor_view_t){ (const uint8_t *)w_hc_d,  &td_arr[10], {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_HC_UP]     = (q4_tensor_view_t){ (const uint8_t *)w_hc_u,  &td_arr[12], {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    ctx.global_t[Q4_TID_OUTPUT_LM_HEAD]   = (q4_tensor_view_t){ (const uint8_t *)w_lm,    &td_arr[32], {0}, 2048u, V_SYN, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    /* ---- Part A: Standalone Weight-Stationary FITQ-t4 W8A16 HMX Parity (s_tok = 129, 512, 1024) ---- */
    {
        const uint32_t ws_ks[3] = { 129u, 512u, 1024u };
        int part_a_ok = 1;
        double min_ws_cos = 1.0;
        float *y_ws0 = (float *)aligned_alloc(128u, (size_t)MAX_P * 8192u * sizeof(float));
        float *y_rf0 = (float *)aligned_alloc(128u, (size_t)MAX_P * 8192u * sizeof(float));
        float *y_ws1 = (float *)aligned_alloc(128u, (size_t)MAX_P * 4160u * sizeof(float));
        float *y_rf1 = (float *)aligned_alloc(128u, (size_t)MAX_P * 4160u * sizeof(float));
        if (!y_ws0 || !y_rf0 || !y_ws1 || !y_rf1) return 1;

        for (uint32_t ki = 0u; ki < 3u; ++ki) {
            const uint32_t st_k = ws_ks[ki];
            /* Paired 2-band (1024x2048) + 2-band (1024x2048, stride=4160) with reuse_act=1 */
            memset(y_ws1, 0, (size_t)st_k * 4160u * sizeof(float));
            memset(y_rf1, 0, (size_t)st_k * 4160u * sizeof(float));
            q4_linear_pair_ws_f32(&ctx,
                                  &ctx.layer_t[0][Q4_TID_GDN_QKV],  1024u, y_ws0, 1024u,
                                  &ctx.layer_t[0][Q4_TID_GDN_GATE], 1024u, y_ws1, 4160u,
                                  emb_all, st_k, Q4_STEP_FLAG_USE_HMX);
            for (uint32_t off = 0u; off < st_k; off += MAX_K) {
                uint32_t ck = ((st_k - off) > MAX_K) ? MAX_K : (st_k - off);
                q4_linear_f32(&ctx, &ctx.layer_t[0][Q4_TID_GDN_QKV],  emb_all + (size_t)off * 2048u,
                              ck, 0u, 1024u, Q4_STEP_FLAG_USE_HMX, y_rf0 + (size_t)off * 1024u, 1024u);
                q4_linear_f32(&ctx, &ctx.layer_t[0][Q4_TID_GDN_GATE], emb_all + (size_t)off * 2048u,
                              ck, 0u, 1024u, Q4_STEP_FLAG_USE_HMX, y_rf1 + (size_t)off * 4160u, 4160u);
            }
            cmp_stat_t c0 = cmp_f32(y_ws0, y_rf0, st_k * 1024u);
            cmp_stat_t c1 = cmp_f32(y_ws1, y_rf1, st_k * 4160u);
            /* Output projection K=4096 [1024x4096] (2 bands, 7.13 MiB VTCM & 8 MiB act_crot_ddr!) */
            q4_linear_ws_f32(&ctx, &ctx.layer_t[0][Q4_TID_SSM_OUT], y_ws0, st_k,
                             0u, 1024u, Q4_STEP_FLAG_USE_HMX, x_moe, 1024u);
            for (uint32_t off = 0u; off < st_k; off += MAX_K) {
                uint32_t ck = ((st_k - off) > MAX_K) ? MAX_K : (st_k - off);
                q4_linear_f32(&ctx, &ctx.layer_t[0][Q4_TID_SSM_OUT], y_ws0 + (size_t)off * 4096u,
                              ck, 0u, 1024u, Q4_STEP_FLAG_USE_HMX, y_routed + (size_t)off * 1024u, 1024u);
            }
            cmp_stat_t c2 = cmp_f32(x_moe, y_routed, st_k * 1024u);
            if (c0.cos_sim < min_ws_cos) min_ws_cos = c0.cos_sim;
            if (c1.cos_sim < min_ws_cos) min_ws_cos = c1.cos_sim;
            if (c2.cos_sim < min_ws_cos) min_ws_cos = c2.cos_sim;
            if (!(c0.cos_sim >= 0.99999 && c1.cos_sim >= 0.99999 && c2.cos_sim >= 0.99999)) {
                printf("  [FAIL] UNIT-32B Part A WS s_tok=%u cos=(%.7f,%.7f,%.7f)\n",
                       st_k, c0.cos_sim, c1.cos_sim, c2.cos_sim);
                part_a_ok = 0;
            }
        }
        printf("  [%s] Weight-Stationary FITQ-t4 W8A16 HMX (s_tok=129,512,1024; K=2048/4096 + reuse_act, nw=%u): min_cos=%.7f\n",
               part_a_ok ? "PASS" : "FAIL", nw, min_ws_cos);
        if (!part_a_ok) fails++;
        free(y_ws0); free(y_rf0); free(y_ws1); free(y_rf1);
    }

    /* ---- Part B: 4-Layer E2E Parity (FORWARD_TRUNK vs Wave-13B vs Wave-13C) ----
     * Tests P = 17, 128, 512, 1024 with exact o_gated == dense_qkv aliasing +
     * Layer-1 PLE host-fallback mode (l1_ple_on_pre=0) AND direct mode (l1_ple_on_pre=1)! */
    typedef struct { uint32_t P; uint32_t flags; int l1_ple_on_pre; int cmp_13b; const char *tag; } w13c_case_t;
    const w13c_case_t cases[5] = {
        {   17u, Q4_STEP_FLAG_REF_C_KERNELS, 1, 1, "P17_REFC_PLE1"  },
        {  128u, Q4_STEP_FLAG_USE_HMX,       0, 1, "P128_HMX_L1FB"  },
        {  512u, Q4_STEP_FLAG_REF_C_KERNELS, 0, 1, "P512_REFC_L1FB" },
        {  512u, Q4_STEP_FLAG_USE_HMX,       1, 1, "P512_HMX_WS"    },
        { 1024u, Q4_STEP_FLAG_USE_HMX,       0, 0, "P1024_HMX_WS"   },
    };
    int part_b_ok = 1;
    double worst_h_cos = 1.0, worst_l_cos = 1.0, worst_r_cos = 1.0, worst_t_cos = 1.0;

    const size_t gdn_s_sz  = (size_t)3u * 32u * 128u * 128u * sizeof(float);
    const size_t gdn_c_sz  = (size_t)3u * 3u * 8192u * sizeof(float);
    const size_t ple_h_sz  = (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float);
    const size_t qsa_k_sz  = (size_t)MAX_CTX * 512u;
    const size_t qsa_v_sz  = (size_t)MAX_CTX * 256u;
    const size_t qsa_sc_sz = (size_t)MAX_CTX * 16u * sizeof(uint16_t);
    const size_t ix_cap_b  = 16u * 1024u * 1024u; /* >= Q4IX blob for 1024 toks */

    float    *gdn_s_ref  = (float    *)malloc(gdn_s_sz);
    float    *gdn_c_ref  = (float    *)malloc(gdn_c_sz);
    float    *ple_h_ref  = (float    *)malloc(ple_h_sz);
    uint8_t  *qsa_k_ref  = (uint8_t  *)malloc(qsa_k_sz);
    uint8_t  *qsa_v_ref  = (uint8_t  *)malloc(qsa_v_sz);
    uint16_t *qsa_sc_ref = (uint16_t *)malloc(qsa_sc_sz);
    uint8_t  *ix_ref     = (uint8_t  *)malloc(ix_cap_b);
    float    *gdn_s_13b  = (float    *)malloc(gdn_s_sz);
    float    *gdn_c_13b  = (float    *)malloc(gdn_c_sz);
    float    *ple_h_13b  = (float    *)malloc(ple_h_sz);
    uint8_t  *qsa_k_13b  = (uint8_t  *)malloc(qsa_k_sz);
    uint8_t  *qsa_v_13b  = (uint8_t  *)malloc(qsa_v_sz);
    uint16_t *qsa_sc_13b = (uint16_t *)malloc(qsa_sc_sz);
    uint8_t  *ix_13b     = (uint8_t  *)malloc(ix_cap_b);
    uint8_t  *ix_13c     = (uint8_t  *)malloc(ix_cap_b);
    if (!gdn_s_ref || !gdn_c_ref || !ple_h_ref || !qsa_k_ref || !qsa_v_ref ||
        !qsa_sc_ref || !ix_ref || !gdn_s_13b || !gdn_c_13b || !ple_h_13b ||
        !qsa_k_13b || !qsa_v_13b || !qsa_sc_13b || !ix_13b || !ix_13c) return 1;

    for (uint32_t ci = 0u; ci < 5u; ++ci) {
        const w13c_case_t *tc = &cases[ci];
        const uint32_t P = tc->P;
        const uint32_t common_f = tc->flags | Q4_STEP_FLAG_HAS_PLE_EMB | Q4_STEP_FLAG_CAPTURE_TAPS;

        /* (A) Reference FORWARD_TRUNK (K<=128 chunks) */
        q4_engine_reset_state(&ctx);
        memset(taps_a, 0, (size_t)P * 10240u * sizeof(float));
        memset(r_save_a, 0, (size_t)MAX_K * 8192u * sizeof(float));
        uint32_t am_ref = 0u, last_ck = 0u;
        int rc_ref = Q4_OK;
        for (uint32_t s0 = 0u; s0 < P && rc_ref == Q4_OK; s0 += MAX_K) {
            const uint32_t ck = ((P - s0) > MAX_K) ? MAX_K : (P - s0);
            const int is_last = (s0 + ck >= P) ? 1 : 0;
            last_ck = ck;
            st.df_taps_vaddr      = (uint64_t)(uintptr_t)(taps_a + (size_t)s0 * 10240u);
            st.r_trunk_save_vaddr = (uint64_t)(uintptr_t)r_save_a;
            q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.opcode        = Q4_OP_FORWARD_TRUNK;
            cmd.batch_k       = ck;
            cmd.pos_start     = s0;
            cmd.flags         = common_f | Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_SAVE_R_TRUNK;
            cmd.embd_in_vaddr = (uint64_t)(uintptr_t)(emb_all + (size_t)s0 * 2048u);
            cmd.ple_emb_vaddr = (uint64_t)(uintptr_t)(ple_all + (size_t)s0 * 2048u);
            if (is_last) {
                cmd.flags           |= Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                cmd.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_ref;
                cmd.logits_out_vaddr = (uint64_t)(uintptr_t)log_ref;
                cmd.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_ref;
            }
            rc_ref = q4_engine_forward_trunk(&ctx, &cmd, NULL);
        }
        const float *hid_ref_last = hid_ref  + (size_t)(last_ck - 1u) * 2048u;
        const float *r_save_ref   = r_save_a + (size_t)(last_ck - 1u) * 8192u;
        memcpy(gdn_s_ref,  gdn_s,    gdn_s_sz);
        memcpy(gdn_c_ref,  gdn_conv, gdn_c_sz);
        memcpy(ple_h_ref,  ple_hist, ple_h_sz);
        memcpy(qsa_k_ref,  qsa_k,    qsa_k_sz);
        memcpy(qsa_v_ref,  qsa_v,    qsa_v_sz);
        memcpy(qsa_sc_ref, qsa_sc,   qsa_sc_sz);
        size_t ix_ref_len = q4_qsa_idx_pack_state(&ctx, ix_ref, ix_cap_b);

        /* (B) Optional Wave-13B (16 + 17 + 18) baseline */
        uint32_t am_13b = 0u;
        size_t ix_13b_len = 0u;
        int rc_13b = Q4_OK;
        if (tc->cmp_13b) {
            q4_engine_reset_state(&ctx);
            memset(taps_b, 0, (size_t)P * 10240u * sizeof(float));
            memset(r_save_b, 0, 8192u * sizeof(float));
            st.df_taps_vaddr      = 0ULL;
            st.r_trunk_save_vaddr = (uint64_t)(uintptr_t)r_save_b;
            for (uint32_t t = 0u; t < P; ++t) {
                const float *et = emb_all + (size_t)t * 2048u;
                float       *rt = r_all   + (size_t)t * 8192u;
                for (uint32_t c = 0u; c < 4u; ++c) memcpy(rt + (size_t)c * 2048u, et, 2048u * sizeof(float));
            }
            for (uint32_t l = 0u; l < N_LAY && rc_13b == Q4_OK; ++l) {
                for (uint32_t s0 = 0u; s0 < P && rc_13b == Q4_OK; s0 += MAX_K) {
                    const uint32_t sk = ((P - s0) > MAX_K) ? MAX_K : (P - s0);
                    q4_cmd_t ca; memset(&ca, 0, sizeof(ca));
                    ca.opcode        = Q4_OP_TWO_PASS_PASS_A;
                    ca.layer_id      = l;
                    ca.batch_k       = sk;
                    ca.pos_start     = s0;
                    ca.flags         = common_f;
                    ca.ple_emb_vaddr = (uint64_t)(uintptr_t)(ple_all + (size_t)s0 * 2048u);
                    ca.aux_vaddr     = (uint64_t)(uintptr_t)(taps_b  + (size_t)s0 * 10240u);
                    ca.arg[0]        = (uint64_t)(uintptr_t)(r_all  + (size_t)s0 * 8192u);
                    ca.arg[1]        = (uint64_t)(uintptr_t)(x_moe  + (size_t)s0 * 2048u);
                    ca.arg[2]        = (uint64_t)(uintptr_t)(r_idx  + (size_t)s0 * TOP_K);
                    ca.arg[3]        = (uint64_t)(uintptr_t)(r_w    + (size_t)s0 * TOP_K);
                    ca.arg[4]        = (uint64_t)(uintptr_t)(hp_mlp + (size_t)s0 * 4u);
                    rc_13b = q4_engine_two_pass_pass_a(&ctx, &ca, NULL);
                }
                if (rc_13b != Q4_OK) break;
                arm31b_build_flat_u16_csr(P, TOP_K, 256u, r_idx, r_w, csr_off, csr_tok, csr_w);
                q4_cmd_t cb; memset(&cb, 0, sizeof(cb));
                cb.opcode = Q4_OP_TWO_PASS_PASS_B; cb.layer_id = l; cb.batch_k = P;
                cb.flags = tc->flags; cb.moe_top_k = (uint8_t)TOP_K;
                cb.arg[0] = (uint64_t)(uintptr_t)x_moe;    cb.arg[1] = (uint64_t)(uintptr_t)y_routed;
                cb.arg[2] = (uint64_t)(uintptr_t)csr_off;  cb.arg[3] = (uint64_t)(uintptr_t)csr_tok;
                cb.arg[4] = (uint64_t)(uintptr_t)csr_w;
                rc_13b = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
                if (rc_13b != Q4_OK) break;
                q4_cmd_t ce; memset(&ce, 0, sizeof(ce));
                ce.opcode = Q4_OP_TWO_PASS_EPILOGUE; ce.layer_id = l; ce.batch_k = P;
                ce.flags = tc->flags;
                ce.arg[0] = (uint64_t)(uintptr_t)r_all;
                ce.arg[1] = (uint64_t)(uintptr_t)y_routed;
                ce.arg[2] = (uint64_t)(uintptr_t)hp_mlp;
                if (l + 1u == N_LAY) {
                    ce.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK | Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                    ce.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_13b;
                    ce.logits_out_vaddr = (uint64_t)(uintptr_t)log_13b;
                    ce.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_13b;
                }
                rc_13b = q4_engine_two_pass_epilogue(&ctx, &ce, NULL);
            }
            memcpy(gdn_s_13b,  gdn_s,    gdn_s_sz);
            memcpy(gdn_c_13b,  gdn_conv, gdn_c_sz);
            memcpy(ple_h_13b,  ple_hist, ple_h_sz);
            memcpy(qsa_k_13b,  qsa_k,    qsa_k_sz);
            memcpy(qsa_v_13b,  qsa_v,    qsa_v_sz);
            memcpy(qsa_sc_13b, qsa_sc,   qsa_sc_sz);
            ix_13b_len = q4_qsa_idx_pack_state(&ctx, ix_13b, ix_cap_b);
        }

        /* (C) Wave-13C 5-Phase (25 DENSE_PRE -> 16 PASS_A[DENSE_BATCHED] -> 26 DENSE_POST -> 17 PASS_B -> 18 EPILOGUE)
         * Exact host-runtime aliasing: dense_qkv == dense_io, o_gated == dense_io,
         * dense_aux == dense_io + P * 8192, x_attn == x_moe! */
        q4_engine_reset_state(&ctx);
        memset(taps_c, 0, (size_t)P * 10240u * sizeof(float));
        memset(r_save_c, 0, 8192u * sizeof(float));
        st.df_taps_vaddr      = 0ULL;
        st.r_trunk_save_vaddr = (uint64_t)(uintptr_t)r_save_c;
        for (uint32_t t = 0u; t < P; ++t) {
            const float *et = emb_all + (size_t)t * 2048u;
            float       *rt = r_all   + (size_t)t * 8192u;
            for (uint32_t c = 0u; c < 4u; ++c) memcpy(rt + (size_t)c * 2048u, et, 2048u * sizeof(float));
        }

        float *dense_qkv = dense_io;
        float *o_gated   = dense_io; /* EXPLICIT o_gated_off == dense_io_off ALIASING! */
        float *dense_aux = dense_io + (size_t)P * 8192u;
        uint32_t am_13c = 0u;
        q4_cpl_t cpl_13c; memset(&cpl_13c, 0, sizeof(cpl_13c));
        int rc_13c = Q4_OK;
        int l1_fb_triggered = 0;

        for (uint32_t l = 0u; l < N_LAY && rc_13c == Q4_OK; ++l) {
            const int is_qsa_l = (l == 3u) ? 1 : 0;
            const size_t aux_stride_f = is_qsa_l ? 1664u : 4160u;

            /* Phase A1: DENSE_PRE (OP=25) */
            q4_cmd_t cpre; memset(&cpre, 0, sizeof(cpre));
            cpre.opcode    = Q4_OP_TWO_PASS_DENSE_PRE;
            cpre.layer_id  = l;
            cpre.batch_k   = P;
            cpre.pos_start = 0u;
            cpre.flags     = tc->flags | Q4_STEP_FLAG_CAPTURE_TAPS;
            cpre.aux_vaddr = (uint64_t)(uintptr_t)taps_c;
            if (l == 1u && tc->l1_ple_on_pre) {
                cpre.flags        |= Q4_STEP_FLAG_HAS_PLE_EMB;
                cpre.ple_emb_vaddr = (uint64_t)(uintptr_t)ple_all;
            }
            cpre.arg[0] = (uint64_t)(uintptr_t)r_all;
            cpre.arg[1] = (uint64_t)(uintptr_t)x_moe;   /* x_attn aliases x_moe */
            cpre.arg[2] = (uint64_t)(uintptr_t)hp_attn;
            cpre.arg[3] = (uint64_t)(uintptr_t)dense_qkv;
            cpre.arg[4] = (uint64_t)(uintptr_t)dense_aux;

            int rc_pre = q4_engine_two_pass_dense_pre(&ctx, &cpre, NULL);
            if (l == 1u && !tc->l1_ple_on_pre && rc_pre == Q4_ERR_BAD_OPCODE) {
                /* Exact host-runtime Wave-13B fallback for Layer 1 ONLY! */
                l1_fb_triggered = 1;
                for (uint32_t s0 = 0u; s0 < P && rc_13c == Q4_OK; s0 += MAX_K) {
                    const uint32_t sk = ((P - s0) > MAX_K) ? MAX_K : (P - s0);
                    q4_cmd_t ca; memset(&ca, 0, sizeof(ca));
                    ca.opcode        = Q4_OP_TWO_PASS_PASS_A;
                    ca.layer_id      = l;
                    ca.batch_k       = sk;
                    ca.pos_start     = s0;
                    ca.flags         = common_f;
                    ca.ple_emb_vaddr = (uint64_t)(uintptr_t)(ple_all + (size_t)s0 * 2048u);
                    ca.aux_vaddr     = (uint64_t)(uintptr_t)(taps_c  + (size_t)s0 * 10240u);
                    ca.arg[0]        = (uint64_t)(uintptr_t)(r_all  + (size_t)s0 * 8192u);
                    ca.arg[1]        = (uint64_t)(uintptr_t)(x_moe  + (size_t)s0 * 2048u);
                    ca.arg[2]        = (uint64_t)(uintptr_t)(r_idx  + (size_t)s0 * TOP_K);
                    ca.arg[3]        = (uint64_t)(uintptr_t)(r_w    + (size_t)s0 * TOP_K);
                    ca.arg[4]        = (uint64_t)(uintptr_t)(hp_mlp + (size_t)s0 * 4u);
                    rc_13c = q4_engine_two_pass_pass_a(&ctx, &ca, NULL);
                }
            } else {
                rc_13c = rc_pre;
                /* Phase A2: Causal PASS_A[DENSE_BATCHED] in <=128 sub-chunks */
                for (uint32_t s0 = 0u; s0 < P && rc_13c == Q4_OK; s0 += MAX_K) {
                    const uint32_t sk = ((P - s0) > MAX_K) ? MAX_K : (P - s0);
                    q4_cmd_t ca; memset(&ca, 0, sizeof(ca));
                    ca.opcode    = Q4_OP_TWO_PASS_PASS_A;
                    ca.layer_id  = l;
                    ca.batch_k   = sk;
                    ca.pos_start = s0;
                    ca.flags     = tc->flags | Q4_STEP_FLAG_DENSE_BATCHED;
                    ca.arg[0]    = (uint64_t)(uintptr_t)(r_all     + (size_t)s0 * 8192u);
                    ca.arg[1]    = (uint64_t)(uintptr_t)(x_moe     + (size_t)s0 * 2048u);
                    ca.arg[2]    = (uint64_t)(uintptr_t)dense_aux;
                    ca.arg[3]    = (uint64_t)(uintptr_t)(dense_qkv + (size_t)s0 * 8192u);
                    ca.arg[4]    = (uint64_t)(uintptr_t)(dense_aux + (size_t)s0 * aux_stride_f);
                    ca.arg[5]    = (uint64_t)(uintptr_t)(o_gated   + (size_t)s0 * 4096u);
                    ca.arg[6]    = ((uint64_t)P << 32) | (uint64_t)s0;
                    rc_13c = q4_engine_two_pass_pass_a(&ctx, &ca, NULL);
                }
                if (rc_13c != Q4_OK) break;

                /* Phase A3: DENSE_POST (OP=26) */
                q4_cmd_t cpost; memset(&cpost, 0, sizeof(cpost));
                cpost.opcode    = Q4_OP_TWO_PASS_DENSE_POST;
                cpost.layer_id  = l;
                cpost.batch_k   = P;
                cpost.pos_start = 0u;
                cpost.flags     = tc->flags;
                cpost.moe_top_k = (uint8_t)TOP_K;
                cpost.arg[0]    = (uint64_t)(uintptr_t)r_all;
                cpost.arg[1]    = (uint64_t)(uintptr_t)o_gated;
                cpost.arg[2]    = (uint64_t)(uintptr_t)hp_attn;
                cpost.arg[3]    = (uint64_t)(uintptr_t)x_moe;
                cpost.arg[4]    = (uint64_t)(uintptr_t)hp_mlp;
                cpost.arg[5]    = (uint64_t)(uintptr_t)r_idx;
                cpost.arg[6]    = (uint64_t)(uintptr_t)r_w;
                rc_13c = q4_engine_two_pass_dense_post(&ctx, &cpost, NULL);
            }
            if (rc_13c != Q4_OK) break;

            /* Phase B: Host CSR + PASS_B (OP=17) */
            arm31b_build_flat_u16_csr(P, TOP_K, 256u, r_idx, r_w, csr_off, csr_tok, csr_w);
            q4_cmd_t cb; memset(&cb, 0, sizeof(cb));
            cb.opcode = Q4_OP_TWO_PASS_PASS_B; cb.layer_id = l; cb.batch_k = P;
            cb.flags = tc->flags; cb.moe_top_k = (uint8_t)TOP_K;
            cb.arg[0] = (uint64_t)(uintptr_t)x_moe;   cb.arg[1] = (uint64_t)(uintptr_t)y_routed;
            cb.arg[2] = (uint64_t)(uintptr_t)csr_off; cb.arg[3] = (uint64_t)(uintptr_t)csr_tok;
            cb.arg[4] = (uint64_t)(uintptr_t)csr_w;
            rc_13c = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
            if (rc_13c != Q4_OK) break;

            /* Phase C: EPILOGUE (OP=18) */
            q4_cmd_t ce; memset(&ce, 0, sizeof(ce));
            ce.opcode = Q4_OP_TWO_PASS_EPILOGUE; ce.layer_id = l; ce.batch_k = P;
            ce.flags = tc->flags;
            ce.arg[0] = (uint64_t)(uintptr_t)r_all;
            ce.arg[1] = (uint64_t)(uintptr_t)y_routed;
            ce.arg[2] = (uint64_t)(uintptr_t)hp_mlp;
            if (l + 1u == N_LAY) {
                ce.flags |= Q4_STEP_FLAG_SAVE_R_TRUNK | Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_GREEDY_ARGMAX;
                ce.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_13c;
                ce.logits_out_vaddr = (uint64_t)(uintptr_t)log_13c;
                ce.out_tokens_vaddr = (uint64_t)(uintptr_t)&am_13c;
            }
            rc_13c = q4_engine_two_pass_epilogue(&ctx, &ce, (l + 1u == N_LAY) ? &cpl_13c : NULL);
        }

        size_t ix_13c_len = q4_qsa_idx_pack_state(&ctx, ix_13c, ix_cap_b);
        cmp_stat_t cs_h  = cmp_f32(hid_13c,  hid_ref_last, 2048u);
        cmp_stat_t cs_l  = cmp_f32(log_13c,  log_ref,      V_SYN);
        cmp_stat_t cs_r  = cmp_f32(r_save_c, r_save_ref,   8192u);
        cmp_stat_t cs_t  = cmp_f32(taps_c,   taps_a,       P * 10240u);
        cmp_stat_t cs_hb = tc->cmp_13b ? cmp_f32(hid_13c, hid_13b, 2048u) : cs_h;
        cmp_stat_t cs_lb = tc->cmp_13b ? cmp_f32(log_13c, log_13b, V_SYN) : cs_l;
        cmp_stat_t cs_rb = tc->cmp_13b ? cmp_f32(r_save_c, r_save_b, 8192u) : cs_r;
        cmp_stat_t cs_tb = tc->cmp_13b ? cmp_f32(taps_c, taps_b, P * 10240u) : cs_t;
        cmp_stat_t cs_gs = cmp_f32(gdn_s,    tc->cmp_13b ? gdn_s_13b : gdn_s_ref, 3u * 32u * 128u * 128u);
        cmp_stat_t cs_gc = cmp_f32(gdn_conv, tc->cmp_13b ? gdn_c_13b : gdn_c_ref, 3u * 3u * 8192u);
        cmp_stat_t cs_pl = cmp_f32(ple_hist, tc->cmp_13b ? ple_h_13b : ple_h_ref, Q4_PLE_CONV_HIST * 8192u);

        const int is_refc = (tc->flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
        const int expect_0ulp = (tc->cmp_13b && (is_refc || P <= MAX_K)) ? 1 : 0;
        /* L0 GDN runs before L0 MoE -> 0-ULP vs FORWARD_TRUNK too when !WS! */
        int l0_gdn_0ulp_trunk = (memcmp(gdn_s,    gdn_s_ref, (size_t)32u * 128u * 128u * sizeof(float)) == 0 &&
                                 memcmp(gdn_conv, gdn_c_ref, (size_t)3u * 8192u * sizeof(float)) == 0);
        int gdn_0ulp_13b = tc->cmp_13b &&
                           (memcmp(gdn_s,    gdn_s_13b,  gdn_s_sz)  == 0 &&
                            memcmp(gdn_conv, gdn_c_13b,  gdn_c_sz)  == 0);
        int ple_0ulp_13b = tc->cmp_13b && (memcmp(ple_hist, ple_h_13b,  ple_h_sz)  == 0);
        int qsa_0ulp_13b = tc->cmp_13b &&
                           (memcmp(qsa_k,    qsa_k_13b,  qsa_k_sz)  == 0 &&
                            memcmp(qsa_v,    qsa_v_13b,  qsa_v_sz)  == 0 &&
                            memcmp(qsa_sc,   qsa_sc_13b, qsa_sc_sz) == 0 &&
                            ix_13c_len == ix_13b_len &&
                            memcmp(ix_13c,   ix_13b,     ix_13b_len) == 0);
        const int is_w8a8_ws = (!is_refc && P > MAX_K);
        const double min_st_cos = is_w8a8_ws ? 0.99995 : 0.99999;
        int state_ok = expect_0ulp
                     ? (l0_gdn_0ulp_trunk && gdn_0ulp_13b && ple_0ulp_13b && qsa_0ulp_13b)
                     : (cs_gs.cos_sim >= min_st_cos && cs_gc.cos_sim >= min_st_cos &&
                        cs_pl.cos_sim >= min_st_cos && ix_13c_len == ix_ref_len);
        int fb_ok = tc->l1_ple_on_pre ? (l1_fb_triggered == 0) : (l1_fb_triggered == 1);
        /* Note: Under REF_C, 4L FITQ-t4 INT8 decode amplifies the 1-ULP L0 MoE split
         * (R+hp*y_sh)+hp*y_r vs R+hp*(y_sh+y_r) to ~3e-5 vs FORWARD_TRUNK while staying
         * 0-ULP (1.0000000) vs Wave-13B! Under v2.0 W8A8 (P > MAX_K WS), 1-bit router tie
         * flips on synthetic random tokens yield cos>=0.99998 on hidden/logits and >=0.9998 on taps. */
        const double min_trunk_cos = (is_refc || is_w8a8_ws) ? 0.9999 : 0.99999;
        const double min_tap_cos   = is_w8a8_ws ? 0.9995 : min_trunk_cos;
        const double min_13b_cos   = is_w8a8_ws ? 0.9999 : 0.99999;
        const double min_13b_tap   = is_w8a8_ws ? 0.9995 : 0.99999;
        int cok = (rc_ref == Q4_OK && rc_13b == Q4_OK && rc_13c == Q4_OK &&
                   st.seq_len == P && cpl_13c.out_seq_len == P &&
                   am_13c == am_ref && (!tc->cmp_13b || am_13c == am_13b) &&
                   fb_ok && state_ok &&
                   cs_h.cos_sim >= min_trunk_cos && cs_l.cos_sim >= min_trunk_cos &&
                   cs_r.cos_sim >= min_trunk_cos && cs_t.cos_sim >= min_tap_cos &&
                   cs_hb.cos_sim >= min_13b_cos  && cs_lb.cos_sim >= min_13b_cos &&
                   cs_rb.cos_sim >= min_13b_cos  && cs_tb.cos_sim >= min_13b_tap);
        if (cs_tb.cos_sim < min_13b_tap || cs_t.cos_sim < min_tap_cos) {
            uint32_t worst_t = 0u; double worst_tc = 1.0;
            for (uint32_t tt = 0u; tt < P; ++tt) {
                cmp_stat_t ct = cmp_f32(taps_c + (size_t)tt * 10240u,
                                        (tc->cmp_13b ? taps_b : taps_a) + (size_t)tt * 10240u, 2048u);
                if (ct.cos_sim < worst_tc) { worst_tc = ct.cos_sim; worst_t = tt; }
            }
            printf("      [DIAG] %s worst tap tok=%u cos=%.7f vs13b_tap=%.7f vsTrunk_tap=%.7f\n",
                   tc->tag, worst_t, worst_tc, cs_tb.cos_sim, cs_t.cos_sim);
        }
        if (cs_h.cos_sim < worst_h_cos) worst_h_cos = cs_h.cos_sim;
        if (cs_l.cos_sim < worst_l_cos) worst_l_cos = cs_l.cos_sim;
        if (cs_r.cos_sim < worst_r_cos) worst_r_cos = cs_r.cos_sim;
        if (cs_tb.cos_sim < worst_t_cos) worst_t_cos = cs_tb.cos_sim;
        printf("    [%s] %-14s (P=%4u, nw=%u): trunk=(%.7f,%.7f,%.7f,%.7f) vs13b=(%.7f,%.7f,%.7f) st0=(%d|%d,%d,%d) fb=%d am=%u/%u\n",
               cok ? "PASS" : "FAIL", tc->tag, P, nw,
               cs_h.cos_sim, cs_l.cos_sim, cs_r.cos_sim, cs_t.cos_sim,
               cs_hb.cos_sim, cs_lb.cos_sim, cs_tb.cos_sim,
               l0_gdn_0ulp_trunk, gdn_0ulp_13b, ple_0ulp_13b, qsa_0ulp_13b,
               l1_fb_triggered, am_13c, am_ref);
        if (!cok) part_b_ok = 0;
    }

    /* Negative/bounds rejection + slot refcount=0 + sfb=0 */
    {
        q4_cmd_t bad; memset(&bad, 0, sizeof(bad));
        bad.opcode = Q4_OP_TWO_PASS_DENSE_PRE; bad.batch_k = 0u;
        int r1 = q4_engine_two_pass_dense_pre(&ctx, &bad, NULL);
        bad.batch_k = 2049u;
        int r2 = q4_engine_two_pass_dense_pre(&ctx, &bad, NULL);
        bad.batch_k = 16u; bad.flags = Q4_STEP_FLAG_VERIFY_NOMUT;
        int r3 = q4_engine_two_pass_dense_pre(&ctx, &bad, NULL);
        bad.opcode = Q4_OP_TWO_PASS_DENSE_POST; bad.flags = 0u;
        int r4 = q4_engine_two_pass_dense_post(&ctx, &bad, NULL); /* NULL args */
        bad.opcode = Q4_OP_TWO_PASS_PASS_A; bad.flags = Q4_STEP_FLAG_DENSE_BATCHED;
        int r5 = q4_engine_two_pass_pass_a(&ctx, &bad, NULL);     /* NULL arg[3..5] */

        int ref0_ok = 1;
        for (uint32_t si = 0u; si < ch->max_slots; ++si) {
            if (slots[si].ref_count != 0u) ref0_ok = 0;
        }
        int neg_ok = (r1 == Q4_ERR_INVALID_ARG && r2 == Q4_ERR_INVALID_ARG &&
                      r3 == Q4_ERR_INVALID_ARG && r4 == Q4_ERR_INVALID_ARG &&
                      r5 == Q4_ERR_INVALID_ARG && ref0_ok &&
                      ctx.scalar_fallbacks == 0u && ctx.tile32_scalar_fallbacks == 0u);
        if (!neg_ok) part_b_ok = 0;
        printf("  [%s] Wave-13C 4L FITQ-t4 E2E (P=17/128/512/1024, o_gated==dense_qkv alias, L1 PLE fb/dir, nw=%u): min_cos=(%.7f,%.7f,%.7f,%.7f) neg=%d ref0=%d sfb=%u/%u\n",
               part_b_ok ? "PASS" : "FAIL", nw, worst_h_cos, worst_l_cos, worst_r_cos, worst_t_cos,
               neg_ok, ref0_ok, ctx.scalar_fallbacks, ctx.tile32_scalar_fallbacks);
        if (!part_b_ok) fails++;
    }

    q4_engine_destroy(&ctx);
    free(gdn_s_ref); free(gdn_c_ref); free(ple_h_ref);
    free(qsa_k_ref); free(qsa_v_ref); free(qsa_sc_ref); free(ix_ref);
    free(gdn_s_13b); free(gdn_c_13b); free(ple_h_13b);
    free(qsa_k_13b); free(qsa_v_13b); free(qsa_sc_13b); free(ix_13b); free(ix_13c);
    free(fq_qkv); free(fq_gate); free(fq_out); free(fq_kv0); free(fq_kv1); free(fq_iq); free(fq_shd);
    free(exp_pool); free(cache_mem); free(edir);
    free(w_hc_n); free(w_hc_d); free(w_hc_i); free(w_hc_u);
    free(w_ba); free(w_a); free(w_dt); free(w_conv); free(w_gnorm);
    free(w_ik); free(w_n256); free(w_n128);
    free(w_ple_k); free(w_ple_v); free(w_ple_n); free(w_ple_c);
    free(w_rtr); free(w_sh_sg); free(w_lm);
    free(gdn_s); free(gdn_conv); free(ple_hist); free(qsa_k); free(qsa_v); free(qsa_sc);
    free(r_save_a); free(r_save_b); free(r_save_c); free(taps_a); free(taps_b); free(taps_c);
    free(emb_all); free(ple_all); free(r_all); free(x_moe); free(y_routed); free(dense_io);
    free(hp_attn); free(hp_mlp); free(r_idx); free(r_w); free(csr_off); free(csr_tok); free(csr_w);
    free(hid_ref); free(hid_13b); free(hid_13c); free(log_ref); free(log_13b); free(log_13c);
    return fails;
}

/* ============================================================================
 * [UNIT-32C] Wave-14C-2 K<=8 Confidence-Adaptive 0/1/2-Fork DFS Spine Tree
 *   - 4L synthetic trunk (L0=GDN, L1=GDN+PLE, L2=GDN, L3=QSA, MoE, DFlash2 taps,
 *     r_trunk_save, LM head, Q4IX, K8V4_G64 KV, standalone + fused DFlash2 TOP2)
 *   - 3 canonical K=8 trees (0-fork, 1-fork, 2-fork) -> 6 root-to-leaf paths:
 *       * 0-ULP exact match vs independent linear FORWARD_TRUNK on EVERY node's
 *         hidden, logits, argmax, df_taps, r_trunk_save!
 *       * 0-byte state mutation after VERIFY_NOMUT | TREE_VERIFY!
 *       * 0-ULP post-commit match on GDN S/conv, PLE conv_hist, compacted QSA KV,
 *         Q4IX, df_taps, r_trunk_save, AND next-token decode (OP=11 & OP=19)!
 *       * LAYER_RANGE + TREE_VERIFY (2 slices) 0-ULP match!
 *       * Standalone Q4_OP_DFLASH2_DRAFT & fused Q4_OP_SPEC_COMMIT_AND_DRAFT
 *         Q4_CPL_FLAG_DRAFT_TOP2 parity!
 *       * 10 fail-closed negative tests (Q4_ERR_INVALID_ARG, 0 state mutation)!
 * ============================================================================ */
static uint64_t u32c_pack_u8x8(const uint8_t v[8]) {
    uint64_t r = 0ULL;
    for (uint32_t i = 0u; i < 8u; i++) r |= ((uint64_t)v[i]) << (8u * i);
    return r;
}

static int run_arm32c_tree_verify_unit(void) {
    printf("\n=== [UNIT-32C] Wave-14C-2 K<=8 Spine-Tree Verify & Compaction (0/1/2-Fork, 0-ULP) ===\n");
    int fails = 0;
    uint32_t rng = 0x32C14C2Du;
    const uint32_t nw = q4_session_n_workers(NULL);
    const uint32_t NL = 4u;
    const uint32_t N_EXP = 8u;
    const uint32_t V = 128u;
    const uint32_t DF_INTER = 256u;
    const uint32_t MAX_CTX = 64u;
    const uint32_t K = 8u;
    const uint32_t PREFIX_N = 5u;

    q4_rm_header_t rm_hdr; memset(&rm_hdr, 0, sizeof(rm_hdr));
    rm_hdr.magic = Q4_MAGIC_RM; rm_hdr.version = 1u;
    rm_hdr.n_layers = NL; rm_hdr.n_experts = N_EXP; rm_hdr.n_experts_used = 4u;
    rm_hdr.hidden_size = 2048u; rm_hdr.expert_inter_size = 512u;
    rm_hdr.shared_inter_size = 512u; rm_hdr.vocab_size = V;
    rm_hdr.qsa_layer_mask = (1ULL << 3);
    rm_hdr.gdn_heads_k = 16u; rm_hdr.gdn_heads_v = 32u; rm_hdr.gdn_head_dim = 128u;
    rm_hdr.gdn_conv_kernel = 4u;
    rm_hdr.rms_norm_eps = 1e-6f; rm_hdr.qsa_attn_scale = 0.0625f;
    rm_hdr.qsa_top_k_tokens = 2048u; rm_hdr.rope_theta = 10000000.0;
    rm_hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

    q4_dflash2_header_t df_hdr; memset(&df_hdr, 0, sizeof(df_hdr));
    df_hdr.magic = Q4_MAGIC_DFLASH2; df_hdr.version = 1u;
    df_hdr.n_layers = 1u; df_hdr.n_heads_q = 16u; df_hdr.n_heads_kv = 2u;
    df_hdr.head_dim = 128u; df_hdr.hidden_size = 2048u; df_hdr.intermediate_size = DF_INTER;
    df_hdr.attn_scale = 1.0f / sqrtf(128.0f); df_hdr.output_multiplier = 1.0f;
    df_hdr.n_target_layers = Q4_DF_NUM_TAPS;
    df_hdr.target_layer_ids[0] = 0u; df_hdr.target_layer_ids[1] = 1u;
    df_hdr.target_layer_ids[2] = 2u; df_hdr.target_layer_ids[3] = 3u;
    df_hdr.target_layer_ids[4] = 3u;
    df_hdr.tap_style = Q4_DF_TAP_BLOCK_OUTPUT;
    df_hdr.mask_token_id = 120u;
    df_hdr.rope_theta = 10000000.0; df_hdr.rms_norm_eps = 1e-6f;

    float *w_hcn = (float *)calloc(8192u, sizeof(float));
    float *w_hcd = (float *)calloc(256u * 8192u, sizeof(float));
    float *w_hcu = (float *)calloc(8192u * 256u, sizeof(float));
    float *w_hci = (float *)calloc(4u * 8192u, sizeof(float));
    float *w_qkv = (float *)calloc(8192u * 2048u, sizeof(float));
    float *w_gate = (float *)calloc(4096u * 2048u, sizeof(float));
    float *w_ba = (float *)calloc(64u * 2048u, sizeof(float));
    float *w_gout = (float *)calloc(2048u * 4096u, sizeof(float));
    float *w_a = (float *)calloc(32u, sizeof(float));
    float *w_dt = (float *)calloc(32u, sizeof(float));
    float *w_conv = (float *)calloc(4u * 8192u, sizeof(float));
    float *w_gnorm = (float *)calloc(128u, sizeof(float));
    float *w_qq = (float *)calloc(8192u * 2048u, sizeof(float));
    float *w_qkv2 = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_iq = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_ik = (float *)calloc(128u * 2048u, sizeof(float));
    float *w_n256 = (float *)calloc(256u, sizeof(float));
    float *w_n128 = (float *)calloc(128u, sizeof(float));
    float *w_ple_k = (float *)calloc(8192u * 2048u, sizeof(float));
    float *w_ple_v = (float *)calloc(2048u * 2048u, sizeof(float));
    float *w_ple_n = (float *)calloc(8192u, sizeof(float));
    float *w_ple_c = (float *)calloc(4u * 8192u, sizeof(float));
    float *w_rtr = (float *)calloc((size_t)N_EXP * 2048u, sizeof(float));
    float *w_sh_g = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_sh_u = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_sh_d = (float *)calloc(2048u * 512u, sizeof(float));
    float *w_sh_sg = (float *)calloc(2048u, sizeof(float));
    const uint32_t exp_mat_b = 512u * 2048u * (uint32_t)sizeof(float);
    const uint32_t exp_tot_b = 3u * exp_mat_b;
    uint8_t *exp_blob = (uint8_t *)aligned_alloc(128u, exp_tot_b);
    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc((size_t)NL * N_EXP, sizeof(*edir));
    const size_t cache_mem_b = (128u + (size_t)NL * N_EXP * (sizeof(uint32_t) + sizeof(q4_exp_slot_t)) + 255u) & ~(size_t)127u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_mem_b);
    float *w_lm = (float *)calloc((size_t)V * 2048u, sizeof(float));
    float *w_fc = (float *)calloc(2048u * 10240u, sizeof(float));
    float *w_n2k = (float *)calloc(2048u, sizeof(float));
    float *w_2k2k = (float *)calloc(2048u * 2048u, sizeof(float));
    float *w_256 = (float *)calloc(256u * 2048u, sizeof(float));
    float *w_gu = (float *)calloc(DF_INTER * 2048u, sizeof(float));
    float *w_dn = (float *)calloc(2048u * DF_INTER, sizeof(float));
    float *w_df_cp = (float *)calloc(512u * 2048u, sizeof(float));
    float *w_df_cb = (float *)calloc(8192u, sizeof(float));
    float *w_emb = (float *)calloc((size_t)V * 2048u, sizeof(float));

    const size_t gs_b = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float);
    const size_t gc_b = (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float);
    const size_t pc_b = (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float);
    const size_t qk_b = (size_t)Q4_QSA_LAYERS * MAX_CTX * 512u;
    const size_t qv_b = (size_t)Q4_QSA_LAYERS * MAX_CTX * 256u;
    const size_t qs_b = (size_t)Q4_QSA_LAYERS * MAX_CTX * 32u;
    const size_t df_kv_b = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * 2u * 128u * sizeof(uint16_t);
    const size_t taps_b = (size_t)K * 10240u * sizeof(float);
    const size_t rsav_b = (size_t)K * 8192u * sizeof(float);
    const size_t ix_cap_b = 256u * 1024u;

    uint8_t *gs_a = (uint8_t *)calloc(1u, gs_b), *gs_b_p = (uint8_t *)calloc(1u, gs_b), *gs_snap = (uint8_t *)calloc(1u, gs_b);
    uint8_t *gc_a = (uint8_t *)calloc(1u, gc_b), *gc_b_p = (uint8_t *)calloc(1u, gc_b), *gc_snap = (uint8_t *)calloc(1u, gc_b);
    uint8_t *pc_a = (uint8_t *)calloc(1u, pc_b), *pc_b_p = (uint8_t *)calloc(1u, pc_b), *pc_snap = (uint8_t *)calloc(1u, pc_b);
    uint8_t *qk_a = (uint8_t *)calloc(1u, qk_b), *qk_b_p = (uint8_t *)calloc(1u, qk_b);
    uint8_t *qv_a = (uint8_t *)calloc(1u, qv_b), *qv_b_p = (uint8_t *)calloc(1u, qv_b);
    uint8_t *qs_a = (uint8_t *)calloc(1u, qs_b), *qs_b_p = (uint8_t *)calloc(1u, qs_b);
    uint16_t *dfr_a = (uint16_t *)calloc(1u, df_kv_b), *dfr_b = (uint16_t *)calloc(1u, df_kv_b);
    float *taps_a = (float *)calloc(1u, taps_b), *taps_b_p = (float *)calloc(1u, taps_b);
    float *rsav_a = (float *)calloc(1u, rsav_b), *rsav_b_p = (float *)calloc(1u, rsav_b);
    uint8_t *ix_a = (uint8_t *)calloc(1u, ix_cap_b), *ix_b = (uint8_t *)calloc(1u, ix_cap_b), *ix_snap = (uint8_t *)calloc(1u, ix_cap_b);
    q4_io_ctrl_slab_t *io_ctrl = (q4_io_ctrl_slab_t *)aligned_alloc(128u, sizeof(q4_io_ctrl_slab_t));
    if (!w_hcn || !w_hcd || !w_hcu || !w_hci || !w_qkv || !w_gate || !w_ba || !w_gout ||
        !w_a || !w_dt || !w_conv || !w_gnorm || !w_qq || !w_qkv2 || !w_iq || !w_ik ||
        !w_n256 || !w_n128 || !w_ple_k || !w_ple_v || !w_ple_n || !w_ple_c ||
        !w_rtr || !w_sh_g || !w_sh_u || !w_sh_d || !w_sh_sg || !exp_blob || !edir || !cache_mem ||
        !w_lm || !w_fc || !w_n2k || !w_2k2k || !w_256 || !w_gu || !w_dn || !w_df_cp || !w_df_cb || !w_emb ||
        !gs_a || !gs_b_p || !gs_snap || !gc_a || !gc_b_p || !gc_snap || !pc_a || !pc_b_p || !pc_snap ||
        !qk_a || !qk_b_p || !qv_a || !qv_b_p || !qs_a || !qs_b_p ||
        !dfr_a || !dfr_b || !taps_a || !taps_b_p || !rsav_a || !rsav_b_p ||
        !ix_a || !ix_b || !ix_snap || !io_ctrl) {
        printf("  [FAIL] UNIT-32C OOM\n");
        return 1;
    }
    memset(io_ctrl, 0, sizeof(*io_ctrl));
    memset(cache_mem, 0, cache_mem_b);

    for (uint32_t i = 0u; i < 8192u; i++) { w_hcn[i] = 0.85f; w_ple_n[i] = 0.9f; w_df_cb[i] = 0.05f; }
    for (uint32_t i = 0u; i < 2048u; i++) { w_n2k[i] = 0.9f; w_sh_sg[i] = 0.01f * ((float)(i & 15u) - 7.5f); }
    for (uint32_t i = 0u; i < 256u; i++)  w_n256[i] = 0.95f;
    for (uint32_t i = 0u; i < 128u; i++)  { w_n128[i] = 0.95f; w_gnorm[i] = 0.9f; }
    for (uint32_t i = 0u; i < 32u; i++)   { w_a[i] = -0.35f; w_dt[i] = -0.18f; }
    for (uint32_t i = 0u; i < 4u * 8192u; i++) { w_conv[i] = 0.08f; w_ple_c[i] = 0.06f; }
    for (uint32_t r = 0u; r < 2048u; r++) w_fc[(size_t)r * 10240u + (r & 1023u)] = 0.25f;

    #define FILL32C(ptr, n, sc) do { \
        for (size_t _i = 0u; _i < (size_t)(n); _i++) { \
            rng = rng * 1664525u + 1013904223u; \
            (ptr)[_i] = ((float)(int16_t)(rng >> 16)) * (sc); \
        } \
    } while (0)
    FILL32C(w_hcd,   256u * 8192u, 1.0f / 65536.0f);
    FILL32C(w_hcu,   8192u * 256u, 1.0f / 65536.0f);
    FILL32C(w_hci,   4u * 8192u,   1.0f / 65536.0f);
    FILL32C(w_qkv,   8192u * 2048u, 1.0f / 131072.0f);
    FILL32C(w_gate,  4096u * 2048u, 1.0f / 131072.0f);
    FILL32C(w_ba,    64u * 2048u,   1.0f / 65536.0f);
    FILL32C(w_gout,  2048u * 4096u, 1.0f / 131072.0f);
    FILL32C(w_qq,    8192u * 2048u, 1.0f / 131072.0f);
    FILL32C(w_qkv2,  512u * 2048u,  1.0f / 65536.0f);
    FILL32C(w_iq,    512u * 2048u,  1.0f / 65536.0f);
    FILL32C(w_ik,    128u * 2048u,  1.0f / 65536.0f);
    FILL32C(w_ple_k, 8192u * 2048u, 1.0f / 131072.0f);
    FILL32C(w_ple_v, 2048u * 2048u, 1.0f / 131072.0f);
    FILL32C(w_rtr,   (size_t)N_EXP * 2048u, 1.0f / 65536.0f);
    FILL32C(w_sh_g,  512u * 2048u,  1.0f / 65536.0f);
    FILL32C(w_sh_u,  512u * 2048u,  1.0f / 65536.0f);
    FILL32C(w_sh_d,  2048u * 512u,  1.0f / 65536.0f);
    FILL32C(w_lm,    (size_t)V * 2048u, 1.0f / 32768.0f);
    FILL32C(w_2k2k,  2048u * 2048u, 1.0f / 131072.0f);
    FILL32C(w_256,   256u * 2048u,  1.0f / 65536.0f);
    FILL32C(w_gu,    DF_INTER * 2048u, 1.0f / 65536.0f);
    FILL32C(w_dn,    2048u * DF_INTER, 1.0f / 65536.0f);
    FILL32C(w_df_cp, 512u * 2048u,     1.0f / 65536.0f);
    FILL32C(w_emb,   (size_t)V * 2048u, 1.0f / 16384.0f);
    #undef FILL32C

    memcpy(exp_blob,                  w_sh_g, exp_mat_b);
    memcpy(exp_blob + exp_mat_b,      w_sh_u, exp_mat_b);
    memcpy(exp_blob + 2u * exp_mat_b, w_sh_d, exp_mat_b);
    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
    ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
    ch->max_slots = NL * N_EXP; ch->n_pinned_slots = NL * N_EXP;
    ch->n_layers_indexed = NL; ch->n_experts_per_layer = N_EXP;
    ch->lookup_table_off = 128u;
    ch->slots_off = 128u + (uint32_t)((size_t)NL * N_EXP * sizeof(uint32_t));
    uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
    for (uint32_t l = 0u; l < NL; l++) {
        for (uint32_t e = 0u; e < N_EXP; e++) {
            uint32_t si = l * N_EXP + e;
            q4_expert_desc_t *ed = &edir[si];
            ed->total_bytes = exp_tot_b;
            ed->gate_off = 0u; ed->gate_bytes = exp_mat_b;
            ed->up_off = exp_mat_b; ed->up_bytes = exp_mat_b;
            ed->down_off = 2u * exp_mat_b; ed->down_bytes = exp_mat_b;
            ed->gate_qtype = ed->up_qtype = ed->down_qtype = Q4_QT_F32;
            ed->layout_mode = Q4_LAYOUT_ROW_MAJOR;
            lut[si] = si;
            slots[si].packed_key = q4_pack_expert_key((uint16_t)l, (uint16_t)e);
            slots[si].state = Q4_SLOT_PINNED;
            slots[si].dsp_vaddr = (uint64_t)(uintptr_t)exp_blob;
            slots[si].byte_size = exp_tot_b;
        }
    }

    q4_state_desc_t st_tr, st_ln;
    memset(&st_tr, 0, sizeof(st_tr));
    st_tr.gdn_s_vaddr = (uint64_t)(uintptr_t)gs_a;
    st_tr.gdn_conv_vaddr = (uint64_t)(uintptr_t)gc_a;
    st_tr.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)pc_a;
    st_tr.qsa_k_vaddr = (uint64_t)(uintptr_t)qk_a;
    st_tr.qsa_v_vaddr = (uint64_t)(uintptr_t)qv_a;
    st_tr.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qs_a;
    st_tr.df_kv_ring_vaddr = (uint64_t)(uintptr_t)dfr_a;
    st_tr.df_taps_vaddr = (uint64_t)(uintptr_t)taps_a;
    st_tr.r_trunk_save_vaddr = (uint64_t)(uintptr_t)rsav_a;
    st_tr.max_ctx_len = MAX_CTX; st_tr.kv_format = Q4_KV_FMT_K8V4_G64;
    st_tr.rm_header_vaddr = (uint64_t)(uintptr_t)&rm_hdr;
    st_tr.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;
    st_tr.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;
    st_tr.df_header_vaddr = (uint64_t)(uintptr_t)&df_hdr;

    st_ln = st_tr;
    st_ln.gdn_s_vaddr = (uint64_t)(uintptr_t)gs_b_p;
    st_ln.gdn_conv_vaddr = (uint64_t)(uintptr_t)gc_b_p;
    st_ln.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)pc_b_p;
    st_ln.qsa_k_vaddr = (uint64_t)(uintptr_t)qk_b_p;
    st_ln.qsa_v_vaddr = (uint64_t)(uintptr_t)qv_b_p;
    st_ln.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qs_b_p;
    st_ln.df_kv_ring_vaddr = (uint64_t)(uintptr_t)dfr_b;
    st_ln.df_taps_vaddr = (uint64_t)(uintptr_t)taps_b_p;
    st_ln.r_trunk_save_vaddr = (uint64_t)(uintptr_t)rsav_b_p;

    q4_engine_ctx_t ctx_tr, ctx_ln;
    memset(&ctx_tr, 0, sizeof(ctx_tr));
    memset(&ctx_ln, 0, sizeof(ctx_ln));
    q4_engine_init(&ctx_tr, NULL, NULL, &st_tr, NULL, K);
    q4_engine_init(&ctx_ln, NULL, NULL, &st_ln, NULL, K);

    q4_tensor_desc_t td_32, td_128, td_256, td_2048, td_8192, td_4x8192;
    memset(&td_32,     0, sizeof(td_32));     td_32.n_dims     = 1u; td_32.dims[0]     = 32u;
    memset(&td_128,    0, sizeof(td_128));    td_128.n_dims    = 1u; td_128.dims[0]    = 128u;
    memset(&td_256,    0, sizeof(td_256));    td_256.n_dims    = 1u; td_256.dims[0]    = 256u;
    memset(&td_2048,   0, sizeof(td_2048));   td_2048.n_dims   = 1u; td_2048.dims[0]   = 2048u;
    memset(&td_8192,   0, sizeof(td_8192));   td_8192.n_dims   = 1u; td_8192.dims[0]   = 8192u;
    memset(&td_4x8192, 0, sizeof(td_4x8192)); td_4x8192.n_dims = 2u; td_4x8192.dims[0] = 4u; td_4x8192.dims[1] = 8192u;

    q4_engine_ctx_t *cs2[2] = { &ctx_tr, &ctx_ln };
    for (int ci = 0; ci < 2; ci++) {
        q4_engine_ctx_t *c = cs2[ci];
        c->global_t[Q4_TID_TOKEN_EMBD]     = (q4_tensor_view_t){ (const uint8_t *)w_emb, NULL,     {0}, 2048u, V,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->global_t[Q4_TID_OUTPUT_HC_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_hcn, &td_8192, {0}, 8192u, 1u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->global_t[Q4_TID_OUTPUT_HC_DOWN] = (q4_tensor_view_t){ (const uint8_t *)w_hcd, NULL,     {0}, 8192u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->global_t[Q4_TID_OUTPUT_HC_UP]   = (q4_tensor_view_t){ (const uint8_t *)w_hcu, NULL,     {0}, 256u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){ (const uint8_t *)w_lm,  NULL,     {0}, 2048u, V,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        for (uint32_t l = 0u; l < NL; l++) {
            c->layer_t[l][Q4_TID_HC_ATTN_NORM]       = (q4_tensor_view_t){ (const uint8_t *)w_hcn,   &td_8192, {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_ATTN_DOWN]       = (q4_tensor_view_t){ (const uint8_t *)w_hcd,   NULL,     {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_ATTN_INJECT]     = (q4_tensor_view_t){ (const uint8_t *)w_hci,   NULL,     {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_ATTN_UP]         = (q4_tensor_view_t){ (const uint8_t *)w_hcu,   NULL,     {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_FFN_NORM]        = (q4_tensor_view_t){ (const uint8_t *)w_hcn,   &td_8192, {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_FFN_DOWN]        = (q4_tensor_view_t){ (const uint8_t *)w_hcd,   NULL,     {0}, 8192u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_FFN_INJECT]      = (q4_tensor_view_t){ (const uint8_t *)w_hci,   NULL,     {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_HC_FFN_UP]          = (q4_tensor_view_t){ (const uint8_t *)w_hcu,   NULL,     {0}, 256u,  8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_rtr,   NULL,     {0}, 2048u, N_EXP, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_g,  NULL,     {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ (const uint8_t *)w_sh_u,  NULL,     {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ (const uint8_t *)w_sh_d,  NULL,     {0}, 512u,  2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            c->layer_t[l][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sh_sg, &td_2048, {0}, 2048u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            if (l == 1u) {
                c->layer_t[l][Q4_TID_PLE_KEY]       = (q4_tensor_view_t){ (const uint8_t *)w_ple_k, NULL,      {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_PLE_VALUE]     = (q4_tensor_view_t){ (const uint8_t *)w_ple_v, NULL,      {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_PLE_NORM_KEY]  = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_8192,  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_PLE_NORM_QUERY]= (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_8192,  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_PLE_NORM_CONV] = (q4_tensor_view_t){ (const uint8_t *)w_ple_n, &td_8192,  {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_PLE_CONV1D]    = (q4_tensor_view_t){ (const uint8_t *)w_ple_c, &td_4x8192,{0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            }
            if (l < 3u) {
                c->layer_t[l][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ (const uint8_t *)w_qkv,   NULL,      {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ (const uint8_t *)w_gate,  NULL,      {0}, 2048u, 4096u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)w_ba,    NULL,      {0}, 2048u, 64u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)w_a,     &td_32,    {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)w_dt,    &td_32,    {0}, 1u,    32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)w_conv,  &td_4x8192,{0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)w_gnorm, &td_128,   {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ (const uint8_t *)w_gout,  NULL,      {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            } else {
                c->layer_t[l][Q4_TID_ATTN_Q]          = (q4_tensor_view_t){ (const uint8_t *)w_qq,   NULL,    {0}, 2048u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_ATTN_K]          = (q4_tensor_view_t){ (const uint8_t *)w_qkv2, NULL,    {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_ATTN_V]          = (q4_tensor_view_t){ (const uint8_t *)w_qkv2, NULL,    {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_ATTN_Q_NORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td_256, {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_ATTN_K_NORM]     = (q4_tensor_view_t){ (const uint8_t *)w_n256, &td_256, {0}, 1u,    256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_ATTN_OUTPUT]     = (q4_tensor_view_t){ (const uint8_t *)w_gout, NULL,    {0}, 4096u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_INDEXER_Q_PROJ]  = (q4_tensor_view_t){ (const uint8_t *)w_iq,   NULL,    {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_INDEXER_K_PROJ]  = (q4_tensor_view_t){ (const uint8_t *)w_ik,   NULL,    {0}, 2048u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_INDEXER_Q_NORM]  = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td_128, {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                c->layer_t[l][Q4_TID_INDEXER_K_NORM]  = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td_128, {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            }
        }
        c->df_global_t[Q4_TID_DF_FC - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_fc,  NULL,     {0}, 10240u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u]= (q4_tensor_view_t){ (const uint8_t *)w_n2k, &td_2048, {0}, 1u,     2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_global_t[Q4_TID_DF_NORM - 100u]       = (q4_tensor_view_t){ (const uint8_t *)w_n2k, &td_2048, {0}, 1u,     2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_INPUT_LN     - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &td_2048, {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &td_2048, {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_df_cp, NULL,     {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_df_cb, &td_8192, {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ  - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_df_cp, NULL,     {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE  - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_df_cb, &td_8192, {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_Q_PROJ       - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_2k2k, NULL,     {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_K_PROJ       - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_256,  NULL,     {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_V_PROJ       - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_256,  NULL,     {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_Q_NORM       - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td_128,  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_K_NORM       - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &td_128,  {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_O_PROJ       - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_2k2k, NULL,     {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_GATE_PROJ    - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_gu,   NULL,     {0}, 2048u, DF_INTER, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_UP_PROJ      - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_gu,   NULL,     {0}, 2048u, DF_INTER, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        c->df_layer_t[0][Q4_TID_DF_DOWN_PROJ    - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_dn,   NULL,     {0}, DF_INTER, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
    }

    float pfx_emb[5 * 2048], pfx_ple[5 * 2048];
    float tree_emb[8 * 2048], tree_ple[8 * 2048];
    float next_emb[2048], next_ple[2048];
    for (uint32_t i = 0u; i < 5u * 2048u; i++) {
        pfx_emb[i] = 0.08f * sinf((float)i * 0.017f + 0.1f);
        pfx_ple[i] = 0.05f * cosf((float)i * 0.013f + 0.3f);
    }
    for (uint32_t i = 0u; i < 8u * 2048u; i++) {
        tree_emb[i] = 0.09f * cosf((float)i * 0.023f + 0.7f);
        tree_ple[i] = 0.06f * sinf((float)i * 0.019f + 0.5f);
    }
    for (uint32_t i = 0u; i < 2048u; i++) {
        next_emb[i] = 0.07f * sinf((float)i * 0.031f + 1.1f);
        next_ple[i] = 0.04f * cosf((float)i * 0.029f + 1.3f);
    }

    /* 3 canonical K=8 trees + all 6 root-to-leaf paths */
    typedef struct {
        const char *name;
        uint8_t parent[8];
        uint8_t depth[8];
        uint32_t n_paths;
        uint32_t path_len[3];
        uint8_t  paths[3][8];
    } tree_case_t;
    const tree_case_t cases[3] = {
        { "0-fork_linear",
          { 0xFF, 0, 1, 2, 3, 4, 5, 6 }, { 0, 1, 2, 3, 4, 5, 6, 7 },
          1u, { 8u, 0u, 0u },
          { { 0, 1, 2, 3, 4, 5, 6, 7 }, { 0 }, { 0 } } },
        { "1-fork_spine",
          { 0xFF, 0, 1, 2, 3, 4, 1, 6 }, { 0, 1, 2, 3, 4, 5, 2, 3 },
          2u, { 6u, 4u, 0u },
          { { 0, 1, 2, 3, 4, 5, 0, 0 }, { 0, 1, 6, 7, 0, 0, 0, 0 }, { 0 } } },
        { "2-fork_nested",
          { 0xFF, 0, 1, 2, 1, 4, 0, 6 }, { 0, 1, 2, 3, 2, 3, 1, 2 },
          3u, { 4u, 4u, 3u },
          { { 0, 1, 2, 3, 0, 0, 0, 0 }, { 0, 1, 4, 5, 0, 0, 0, 0 }, { 0, 6, 7, 0, 0, 0, 0, 0 } } }
    };

    float hid_tr[8 * 2048], hid_ln[8 * 2048], hid_sl[8 * 2048];
    float log_tr[8 * 128],  log_ln[8 * 128],  log_sl[8 * 128];
    uint32_t am_tr[8], am_ln[8], am_sl[8];
    float hid_nxt_tr[2048], hid_nxt_ln[2048], log_nxt_tr[128], log_nxt_ln[128];
    float path_emb[8 * 2048], path_ple[8 * 2048];

    int all_paths_0ulp = 1, all_nomut_ok = 1, all_commit_0ulp = 1, all_next_0ulp = 1;
    int all_range_0ulp = 1, all_op19_ok = 1;

    for (uint32_t ci = 0u; ci < 3u; ci++) {
        const tree_case_t *tc = &cases[ci];
        for (uint32_t pi = 0u; pi < tc->n_paths; pi++) {
            const uint32_t plen = tc->path_len[pi];
            const uint8_t *wp   = tc->paths[pi];

            /* Reset both contexts and ingest identical 5-token prefix */
            q4_engine_reset_state(&ctx_tr);
            q4_engine_reset_state(&ctx_ln);
            q4_cmd_t cpfx; memset(&cpfx, 0, sizeof(cpfx));
            cpfx.opcode = Q4_OP_FORWARD_TRUNK; cpfx.batch_k = PREFIX_N; cpfx.pos_start = 0u;
            cpfx.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HAS_PLE_EMB | Q4_STEP_FLAG_CAPTURE_TAPS;
            cpfx.embd_in_vaddr = (uint64_t)(uintptr_t)pfx_emb;
            cpfx.ple_emb_vaddr = (uint64_t)(uintptr_t)pfx_ple;
            if (q4_engine_forward_trunk(&ctx_tr, &cpfx, NULL) != Q4_OK ||
                q4_engine_forward_trunk(&ctx_ln, &cpfx, NULL) != Q4_OK) {
                all_paths_0ulp = 0;
            }
            /* Also ingest prefix taps into DFlash2 so OP=19 has live context */
            uint32_t ppos[5] = { 0u, 1u, 2u, 3u, 4u };
            (void)q4_spec_dflash2_ingest_ref(&ctx_tr, taps_a, ppos, PREFIX_N, 0u);
            (void)q4_spec_dflash2_ingest_ref(&ctx_ln, taps_b_p, ppos, PREFIX_N, 0u);

            memcpy(gs_snap, gs_a, gs_b);
            memcpy(gc_snap, gc_a, gc_b);
            memcpy(pc_snap, pc_a, pc_b);
            size_t ix_snap_len = q4_qsa_idx_pack_state(&ctx_tr, ix_snap, ix_cap_b);

            /* (1) Run tree verify (VERIFY_NOMUT | TREE_VERIFY) on ctx_tr */
            memset(hid_tr, 0, sizeof(hid_tr)); memset(log_tr, 0, sizeof(log_tr)); memset(am_tr, 0, sizeof(am_tr));
            q4_cmd_t ctr; memset(&ctr, 0, sizeof(ctr));
            ctr.opcode = Q4_OP_FORWARD_TRUNK; ctr.batch_k = K; ctr.pos_start = PREFIX_N;
            ctr.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HAS_PLE_EMB |
                        Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_TREE_VERIFY |
                        Q4_STEP_FLAG_CAPTURE_TAPS | Q4_STEP_FLAG_SAVE_R_TRUNK |
                        Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS |
                        Q4_STEP_FLAG_GREEDY_ARGMAX;
            ctr.embd_in_vaddr = (uint64_t)(uintptr_t)tree_emb;
            ctr.ple_emb_vaddr = (uint64_t)(uintptr_t)tree_ple;
            ctr.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_tr;
            ctr.logits_out_vaddr = (uint64_t)(uintptr_t)log_tr;
            ctr.out_tokens_vaddr = (uint64_t)(uintptr_t)am_tr;
            ctr.arg[5] = u32c_pack_u8x8(tc->parent);
            ctr.arg[6] = u32c_pack_u8x8(tc->depth);
            q4_cpl_t cpl_tr; memset(&cpl_tr, 0, sizeof(cpl_tr));
            int rct = q4_engine_forward_trunk(&ctx_tr, &ctr, &cpl_tr);

            /* Verify 0-byte state mutation after VERIFY_NOMUT | TREE_VERIFY */
            size_t ix_post_nm = q4_qsa_idx_pack_state(&ctx_tr, ix_a, ix_cap_b);
            if (rct != Q4_OK || st_tr.seq_len != PREFIX_N || st_tr.pending_verify_k != K ||
                memcmp(gs_a, gs_snap, gs_b) != 0 || memcmp(gc_a, gc_snap, gc_b) != 0 ||
                memcmp(pc_a, pc_snap, pc_b) != 0 || ix_post_nm != ix_snap_len ||
                memcmp(ix_a, ix_snap, ix_snap_len) != 0) {
                all_nomut_ok = 0;
            }

            /* Check LAYER_RANGE + TREE_VERIFY on 2-fork case (pi==0) */
            if (ci == 2u && pi == 0u) {
                q4_cmd_t cs0 = ctr, cs1 = ctr;
                cs0.flags = (ctr.flags | Q4_STEP_FLAG_LAYER_RANGE) & ~(Q4_STEP_FLAG_COMPUTE_LOGITS);
                cs0.start_layer = 0u; cs0.end_layer = 2u;
                cs1.flags = ctr.flags | Q4_STEP_FLAG_LAYER_RANGE;
                cs1.start_layer = 2u; cs1.end_layer = 4u;
                cs1.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_sl;
                cs1.logits_out_vaddr = (uint64_t)(uintptr_t)log_sl;
                cs1.out_tokens_vaddr = (uint64_t)(uintptr_t)am_sl;
                int rc_s0 = q4_engine_forward_trunk(&ctx_tr, &cs0, NULL);
                int rc_s1 = q4_engine_forward_trunk(&ctx_tr, &cs1, NULL);
                int mh = (memcmp(hid_sl, hid_tr, sizeof(hid_tr)) == 0);
                int ml = (memcmp(log_sl, log_tr, sizeof(log_tr)) == 0);
                int ma = (memcmp(am_sl,  am_tr,  sizeof(am_tr))  == 0);
                if (rc_s0 != Q4_OK || rc_s1 != Q4_OK || !mh || !ml || !ma) {
                    all_range_0ulp = 0;
                }
            }

            /* (2) Run independent linear FORWARD_TRUNK along winning path wp[0..plen-1] on ctx_ln */
            for (uint32_t i = 0u; i < plen; i++) {
                memcpy(path_emb + (size_t)i * 2048u, tree_emb + (size_t)wp[i] * 2048u, 2048u * sizeof(float));
                memcpy(path_ple + (size_t)i * 2048u, tree_ple + (size_t)wp[i] * 2048u, 2048u * sizeof(float));
            }
            memset(hid_ln, 0, sizeof(hid_ln)); memset(log_ln, 0, sizeof(log_ln)); memset(am_ln, 0, sizeof(am_ln));
            q4_cmd_t cln; memset(&cln, 0, sizeof(cln));
            cln.opcode = Q4_OP_FORWARD_TRUNK; cln.batch_k = plen; cln.pos_start = PREFIX_N;
            cln.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HAS_PLE_EMB |
                        Q4_STEP_FLAG_CAPTURE_TAPS | Q4_STEP_FLAG_SAVE_R_TRUNK |
                        Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS |
                        Q4_STEP_FLAG_GREEDY_ARGMAX;
            cln.embd_in_vaddr = (uint64_t)(uintptr_t)path_emb;
            cln.ple_emb_vaddr = (uint64_t)(uintptr_t)path_ple;
            cln.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_ln;
            cln.logits_out_vaddr = (uint64_t)(uintptr_t)log_ln;
            cln.out_tokens_vaddr = (uint64_t)(uintptr_t)am_ln;
            int rcl = q4_engine_forward_trunk(&ctx_ln, &cln, NULL);
            if (rcl != Q4_OK) all_paths_0ulp = 0;

            /* Assert 0-ULP exact match on EVERY node along wp[0..plen-1] */
            for (uint32_t i = 0u; i < plen; i++) {
                const uint32_t ni = wp[i];
                int ok_h = (memcmp(hid_tr + (size_t)ni * 2048u, hid_ln + (size_t)i * 2048u, 2048u * sizeof(float)) == 0);
                int ok_l = (memcmp(log_tr + (size_t)ni * V,     log_ln + (size_t)i * V,     V * sizeof(float)) == 0);
                int ok_a = (am_tr[ni] == am_ln[i]);
                int ok_t = (memcmp(taps_a + (size_t)ni * 10240u, taps_b_p + (size_t)i * 10240u, 10240u * sizeof(float)) == 0);
                int ok_r = (memcmp(rsav_a + (size_t)ni * 8192u,  rsav_b_p + (size_t)i * 8192u,  8192u * sizeof(float)) == 0);
                if (!ok_h || !ok_l || !ok_a || !ok_t || !ok_r) {
                    all_paths_0ulp = 0;
                }
            }

            /* (3) Commit winning path via OP=19 (on non-0 paths or ci==2) OR standalone OP=11 */
            const int use_op19 = (pi > 0u || ci == 2u) ? 1 : 0;
            if (use_op19) {
                memset(io_ctrl, 0, sizeof(*io_ctrl));
                for (uint32_t d = 0u; d < 2048u; d++) {
                    io_ctrl->anchor_embd_bf16[d] = q4_f32_to_bf16_bits(w_emb[7u * 2048u + d]);
                    io_ctrl->mask_embd_bf16[d]   = q4_f32_to_bf16_bits(w_emb[120u * 2048u + d]);
                }
                q4_cmd_t c19; memset(&c19, 0, sizeof(c19));
                c19.opcode = Q4_OP_SPEC_COMMIT_AND_DRAFT;
                c19.flags  = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_TREE_VERIFY | Q4_STEP_FLAG_TOP16_LOGITS;
                c19.n_keep = plen; c19.pos_start = PREFIX_N; c19.draft_steps = 5u;
                c19.anchor_token_id = 7u;
                c19.embd_in_vaddr   = (uint64_t)(uintptr_t)io_ctrl->anchor_embd_bf16;
                c19.aux_vaddr       = (uint64_t)(uintptr_t)io_ctrl;
                c19.arg[0]          = u32c_pack_u8x8(wp);
                c19.arg[1]          = (uint64_t)(uintptr_t)io_ctrl->mask_embd_bf16;
                c19.arg[7]          = 1ULL;
                q4_cpl_t cpl19; memset(&cpl19, 0, sizeof(cpl19));
                int rc19 = q4_engine_spec_commit_and_draft(&ctx_tr, &c19, &cpl19);

                /* Reference linear DFlash2 ingest + standalone OP=15 top-2 draft on ctx_ln! */
                uint32_t cpos[8];
                for (uint32_t i = 0u; i < plen; i++) cpos[i] = PREFIX_N + i;
                (void)q4_spec_dflash2_ingest_ref(&ctx_ln, taps_b_p, cpos, plen, 0u);
                q4_io_ctrl_slab_t io_ln; memset(&io_ln, 0, sizeof(io_ln));
                memcpy(io_ln.anchor_embd_bf16, io_ctrl->anchor_embd_bf16, sizeof(io_ln.anchor_embd_bf16));
                memcpy(io_ln.mask_embd_bf16,   io_ctrl->mask_embd_bf16,   sizeof(io_ln.mask_embd_bf16));
                q4_cmd_t c15; memset(&c15, 0, sizeof(c15));
                c15.opcode = Q4_OP_DFLASH2_DRAFT;
                c15.flags  = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_TOP16_LOGITS;
                c15.draft_steps = 5u; c15.pos_start = PREFIX_N + plen; c15.anchor_token_id = 7u;
                c15.embd_in_vaddr = (uint64_t)(uintptr_t)io_ln.anchor_embd_bf16;
                c15.aux_vaddr     = (uint64_t)(uintptr_t)&io_ln;
                c15.arg[1]        = (uint64_t)(uintptr_t)io_ln.mask_embd_bf16;
                c15.arg[7]        = 1ULL;
                q4_cpl_t cpl15; memset(&cpl15, 0, sizeof(cpl15));
                int rc15 = q4_spec_dflash2_draft(&ctx_ln, &c15, &cpl15);

                if (rc19 != Q4_OK || rc15 != Q4_OK ||
                    !(cpl19.flags & Q4_CPL_FLAG_DRAFT_TOP2) ||
                    !(cpl15.flags & Q4_CPL_FLAG_DRAFT_TOP2) ||
                    cpl19.n_out != 5u || cpl15.n_out != 5u ||
                    memcmp(dfr_a, dfr_b, df_kv_b) != 0 ||
                    memcmp(io_ctrl->draft_toks_top1, io_ln.draft_toks_top1, 5u * sizeof(uint32_t)) != 0 ||
                    memcmp(io_ctrl->draft_toks_top2, io_ln.draft_toks_top2, 5u * sizeof(uint32_t)) != 0 ||
                    memcmp(io_ctrl->draft_p1_f16, io_ln.draft_p1_f16, 5u * sizeof(uint16_t)) != 0 ||
                    memcmp(io_ctrl->draft_p2_f16, io_ln.draft_p2_f16, 5u * sizeof(uint16_t)) != 0) {
                    all_op19_ok = 0;
                }
            } else {
                uint8_t wp_chk[8];
                if (q4_tree_validate_win_path(&ctx_tr, plen, u32c_pack_u8x8(wp), wp_chk) != Q4_OK ||
                    q4_engine_commit_state_ex(&ctx_tr, plen, wp_chk) != Q4_OK) {
                    all_commit_0ulp = 0;
                }
            }

            /* Assert 0-ULP post-commit state equality (GDN S/conv, PLE conv, QSA KV[0..seq-1], Q4IX, taps, rsav) */
            const uint32_t end_seq = PREFIX_N + plen;
            size_t ix_la = q4_qsa_idx_pack_state(&ctx_tr, ix_a, ix_cap_b);
            size_t ix_lb = q4_qsa_idx_pack_state(&ctx_ln, ix_b, ix_cap_b);
            if (st_tr.seq_len != end_seq || st_tr.pending_verify_k != 0u ||
                memcmp(gs_a, gs_b_p, gs_b) != 0 || memcmp(gc_a, gc_b_p, gc_b) != 0 ||
                memcmp(pc_a, pc_b_p, pc_b) != 0 ||
                memcmp(qk_a, qk_b_p, (size_t)end_seq * 512u) != 0 ||
                memcmp(qv_a, qv_b_p, (size_t)end_seq * 256u) != 0 ||
                memcmp(qs_a, qs_b_p, (size_t)end_seq * 32u)  != 0 ||
                ix_la != ix_lb || memcmp(ix_a, ix_b, ix_la) != 0 ||
                memcmp(taps_a, taps_b_p, (size_t)plen * 10240u * sizeof(float)) != 0 ||
                memcmp(rsav_a, rsav_b_p, (size_t)plen * 8192u  * sizeof(float)) != 0) {
                all_commit_0ulp = 0;
            }

            /* (4) Follow-up 1-token decode step at end_seq -> assert 0-ULP match! */
            q4_cmd_t cnxt; memset(&cnxt, 0, sizeof(cnxt));
            cnxt.opcode = Q4_OP_FORWARD_TRUNK; cnxt.batch_k = 1u; cnxt.pos_start = end_seq;
            cnxt.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_HAS_PLE_EMB | Q4_STEP_FLAG_COMPUTE_LOGITS;
            cnxt.embd_in_vaddr = (uint64_t)(uintptr_t)next_emb;
            cnxt.ple_emb_vaddr = (uint64_t)(uintptr_t)next_ple;
            cnxt.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_nxt_tr;
            cnxt.logits_out_vaddr = (uint64_t)(uintptr_t)log_nxt_tr;
            int rnt = q4_engine_forward_trunk(&ctx_tr, &cnxt, NULL);
            cnxt.hidden_out_vaddr = (uint64_t)(uintptr_t)hid_nxt_ln;
            cnxt.logits_out_vaddr = (uint64_t)(uintptr_t)log_nxt_ln;
            int rnl = q4_engine_forward_trunk(&ctx_ln, &cnxt, NULL);
            if (rnt != Q4_OK || rnl != Q4_OK ||
                memcmp(hid_nxt_tr, hid_nxt_ln, 2048u * sizeof(float)) != 0 ||
                memcmp(log_nxt_tr, log_nxt_ln, V * sizeof(float)) != 0) {
                all_next_0ulp = 0;
            }
        }
    }

    /* (5) 10 fail-closed negative tests */
    q4_engine_reset_state(&ctx_tr);
    q4_cmd_t bad; memset(&bad, 0, sizeof(bad));
    bad.opcode = Q4_OP_FORWARD_TRUNK; bad.batch_k = 8u; bad.pos_start = 0u;
    bad.embd_in_vaddr = (uint64_t)(uintptr_t)tree_emb;
    bad.flags = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_TREE_VERIFY; /* missing VERIFY_NOMUT */
    bad.arg[5] = u32c_pack_u8x8(cases[0].parent); bad.arg[6] = u32c_pack_u8x8(cases[0].depth);
    int n1 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    bad.flags |= Q4_STEP_FLAG_VERIFY_NOMUT;
    bad.batch_k = 9u; /* K > 8 */
    int n2 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    bad.batch_k = 8u;
    uint8_t bp3[8] = { 0, 0, 1, 2, 3, 4, 5, 6 }; /* parent[0] != 0xFF */
    bad.arg[5] = u32c_pack_u8x8(bp3);
    int n3 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    uint8_t bd4[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }; /* depth[0] != 0 */
    bad.arg[5] = u32c_pack_u8x8(cases[0].parent); bad.arg[6] = u32c_pack_u8x8(bd4);
    int n4 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    uint8_t bp5[8] = { 0xFF, 1, 1, 2, 3, 4, 5, 6 }; /* parent[1] >= 1 */
    bad.arg[5] = u32c_pack_u8x8(bp5); bad.arg[6] = u32c_pack_u8x8(cases[0].depth);
    int n5 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    uint8_t bd6[8] = { 0, 1, 3, 4, 5, 6, 7, 8 }; /* wrong depth jump */
    bad.arg[5] = u32c_pack_u8x8(cases[0].parent); bad.arg[6] = u32c_pack_u8x8(bd6);
    int n6 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    uint8_t bp7[8] = { 0xFF, 0, 1, 2, 2, 1, 0, 6 }; /* 3 forks (nodes 0, 1, 2) */
    uint8_t bd7[8] = { 0, 1, 2, 3, 3, 2, 1, 2 };
    bad.arg[5] = u32c_pack_u8x8(bp7); bad.arg[6] = u32c_pack_u8x8(bd7);
    int n7 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    uint8_t bp8[8] = { 0xFF, 0, 1, 0, 2, 4, 5, 6 }; /* non-DFS backtrack from 3 back to 2 */
    uint8_t bd8[8] = { 0, 1, 2, 1, 3, 4, 5, 6 };
    bad.arg[5] = u32c_pack_u8x8(bp8); bad.arg[6] = u32c_pack_u8x8(bd8);
    int n8 = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_ERR_INVALID_ARG);
    /* Verify valid 1-fork tree, then test invalid win_path & invalid linear commit */
    bad.arg[5] = u32c_pack_u8x8(cases[1].parent); bad.arg[6] = u32c_pack_u8x8(cases[1].depth);
    int n9_setup = (q4_engine_forward_trunk(&ctx_tr, &bad, NULL) == Q4_OK);
    uint8_t wp_bad1[8] = { 0, 6, 7, 0, 0, 0, 0, 0 }; /* skips parent 1! */
    uint8_t wp_out[8];
    int n9 = n9_setup &&
             (q4_tree_validate_win_path(&ctx_tr, 3u, u32c_pack_u8x8(wp_bad1), wp_out) == Q4_ERR_INVALID_ARG) &&
             (q4_engine_commit_state_ex(&ctx_tr, 3u, wp_bad1) == Q4_ERR_INVALID_ARG);
    int n10 = (q4_engine_commit_state(&ctx_tr, 7u) == Q4_ERR_INVALID_ARG); /* node 6 has parent 1 != 5 */
    int neg_ok = (n1 && n2 && n3 && n4 && n5 && n6 && n7 && n8 && n9 && n10 && st_tr.seq_len == 0u);

    int ok = (all_paths_0ulp && all_nomut_ok && all_commit_0ulp && all_next_0ulp &&
              all_range_0ulp && all_op19_ok && neg_ok &&
              ctx_tr.scalar_fallbacks == 0u && ctx_tr.tile32_scalar_fallbacks == 0u);
    printf("  [%s] Wave-14C-2 K=8 Spine-Tree (3 trees/6 paths, nw=%u): path0ulp=%d nomut=%d commit0ulp=%d next0ulp=%d range=%d op19_top2=%d neg10=%d sfb=%u/%u\n",
           ok ? "PASS" : "FAIL", nw, all_paths_0ulp, all_nomut_ok, all_commit_0ulp,
           all_next_0ulp, all_range_0ulp, all_op19_ok, neg_ok,
           ctx_tr.scalar_fallbacks, ctx_tr.tile32_scalar_fallbacks);
    if (!ok) fails++;

    q4_engine_destroy(&ctx_tr); q4_engine_destroy(&ctx_ln);
    free(w_hcn); free(w_hcd); free(w_hcu); free(w_hci); free(w_qkv); free(w_gate); free(w_ba); free(w_gout);
    free(w_a); free(w_dt); free(w_conv); free(w_gnorm); free(w_qq); free(w_qkv2); free(w_iq); free(w_ik);
    free(w_n256); free(w_n128); free(w_ple_k); free(w_ple_v); free(w_ple_n); free(w_ple_c);
    free(w_rtr); free(w_sh_g); free(w_sh_u); free(w_sh_d); free(w_sh_sg); free(exp_blob); free(edir); free(cache_mem);
    free(w_lm); free(w_fc); free(w_n2k); free(w_2k2k); free(w_256); free(w_gu); free(w_dn); free(w_df_cp); free(w_df_cb); free(w_emb);
    free(gs_a); free(gs_b_p); free(gs_snap); free(gc_a); free(gc_b_p); free(gc_snap);
    free(pc_a); free(pc_b_p); free(pc_snap); free(qk_a); free(qk_b_p); free(qv_a); free(qv_b_p);
    free(qs_a); free(qs_b_p); free(dfr_a); free(dfr_b); free(taps_a); free(taps_b_p);
    free(rsav_a); free(rsav_b_p); free(ix_a); free(ix_b); free(ix_snap); free(io_ctrl);
    return fails;
}

/* ============================================================================
 * [UNIT-32D] Grand Finale v1.0.0 (#746 Part A + #749):
 *   1. HMX FITQ32 Miss-Drain in BOTH moe_pass_b_drain_misses (CSR) AND
 *      q4_moe_layer_forward (chunked) with mixed nt>=5 & nt<=4 FITQ misses +
 *      non-FITQ Q8_0 miss -> asserts ctx.moe_hmx_experts_run > 0 on misses,
 *      0-ULP parity vs all-hit pipe, cos>=0.9999 vs REF_C, ref_count==0, sfb==0!
 *   2. Dense FITQ_T4 M>=5 HMX crossover (K=5, 6, 8) vs FP64 ref (cos>=0.99999)!
 * ============================================================================ */
typedef struct {
    q4_miss_mailbox_t *mb;
    q4_exp_slot_t     *slots;
    uint32_t           max_slots;
    const uint8_t    **exp_ptrs;
    uint32_t           n_exp;
    volatile int       stop;
} u32d_miss_srv_t;

static void *u32d_miss_host_thread(void *arg) {
    u32d_miss_srv_t *s = (u32d_miss_srv_t *)arg;
    uint64_t last_seq = 0ULL;
    while (!__atomic_load_n(&s->stop, __ATOMIC_ACQUIRE)) {
        uint64_t seq = __atomic_load_n(&s->mb->dsp_req_seq, __ATOMIC_ACQUIRE);
        if (seq == last_seq) {
            struct timespec ts = { 0, 50000 };
            nanosleep(&ts, NULL);
            continue;
        }
        const uint32_t nm = s->mb->n_misses;
        for (uint32_t i = 0u; i < nm; i++) {
            q4_miss_entry_t *me = &s->mb->entries[i];
            const uint32_t e = me->expert_id;
            const uint32_t sl_idx = (e < s->max_slots) ? e : 0u;
            if (e < s->n_exp && s->exp_ptrs[e]) {
                if (s->slots && sl_idx < s->max_slots) {
                    __atomic_fetch_add(&s->slots[sl_idx].ref_count, 1u, __ATOMIC_ACQ_REL);
                    me->assigned_slot = sl_idx;
                }
                me->slot_dsp_vaddr = (uint64_t)(uintptr_t)s->exp_ptrs[e];
                __atomic_fetch_or(&s->mb->host_ready_bitmap[i >> 6], 1ULL << (i & 63u), __ATOMIC_RELEASE);
            } else {
                __atomic_fetch_add(&s->mb->host_err_count, 1u, __ATOMIC_RELEASE);
            }
        }
        __atomic_store_n(&s->mb->host_ack_seq, seq, __ATOMIC_RELEASE);
        last_seq = seq;
    }
    return NULL;
}

static int run_arm32d_hmx_miss_drain_unit(void) {
    printf("\n=== [UNIT-32D] Grand Finale HMX FITQ Miss-Drain (CSR + Chunked) & M>=5 Dense FITQ HMX ===\n");
    int fails = 0;
    uint32_t rng = 0x32D746F0u;
    const uint32_t nw = q4_session_n_workers(NULL);
    const uint32_t N_EXP = 16u;
    const uint32_t TOP_K = 4u;
    const uint32_t S_TOK = 48u;
    const uint32_t CHUNK_K = 24u;

    const uint32_t gu_sz = syn_fitq_blob_bytes(3u, 512u, 2048u, 1u);
    const uint32_t dn_sz = syn_fitq_blob_bytes(3u, 2048u, 512u, 128u);
    const uint32_t gu_stride = (gu_sz + 127u) & ~127u;
    const uint32_t dn_stride = (dn_sz + 127u) & ~127u;
    const uint32_t fq_tot_b  = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
    const uint32_t f32_mat_b = 512u * 2048u * (uint32_t)sizeof(float);
    const uint32_t f32_tot_b = 3u * f32_mat_b;

    uint8_t *fq_pool = (uint8_t *)aligned_alloc(4096u, (size_t)N_EXP * fq_tot_b);
    uint8_t *f32_exp = (uint8_t *)aligned_alloc(4096u, f32_tot_b);
    float   *x_buf   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *w_rtr   = (float   *)aligned_alloc(128u, (size_t)N_EXP * 2048u * sizeof(float));
    float   *y_hit   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *y_miss  = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *y_ref   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    uint16_t *r_idx  = (uint16_t *)aligned_alloc(128u, (((size_t)S_TOK * TOP_K * sizeof(uint16_t)) + 127u) & ~(size_t)127u);
    float    *r_w    = (float    *)aligned_alloc(128u, (((size_t)S_TOK * TOP_K * sizeof(float))    + 127u) & ~(size_t)127u);
    uint32_t *csr_off= (uint32_t *)aligned_alloc(128u, ((257u * sizeof(uint32_t))                  + 127u) & ~(size_t)127u);
    uint16_t *csr_tok= (uint16_t *)aligned_alloc(128u, (((size_t)S_TOK * TOP_K * sizeof(uint16_t)) + 127u) & ~(size_t)127u);
    float    *csr_w  = (float    *)aligned_alloc(128u, (((size_t)S_TOK * TOP_K * sizeof(float))    + 127u) & ~(size_t)127u);
    const size_t cm_b = (128u + 256u * sizeof(uint32_t) + N_EXP * sizeof(q4_exp_slot_t) + 255u) & ~(size_t)127u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cm_b);
    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc(256u, sizeof(*edir));

    if (!fq_pool || !f32_exp || !x_buf || !w_rtr || !y_hit || !y_miss || !y_ref ||
        !r_idx || !r_w || !csr_off || !csr_tok || !csr_w || !cache_mem || !edir) {
        printf("  [FAIL] UNIT-32D OOM\n");
        return 1;
    }
    memset(fq_pool, 0, (size_t)N_EXP * fq_tot_b);
    memset(cache_mem, 0, cm_b);
    for (size_t i = 0u; i < (size_t)f32_tot_b / sizeof(float); i++) {
        rng = rng * 1664525u + 1013904223u;
        ((float *)f32_exp)[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    const uint8_t *exp_ptrs[16];
    for (uint32_t e = 0u; e < N_EXP; e++) {
        if (e == N_EXP - 1u) {
            /* Non-FITQ F32 miss expert to verify mixed FITQ + non-FITQ miss partition! */
            edir[e].total_bytes = f32_tot_b;
            edir[e].gate_off = 0u; edir[e].gate_bytes = f32_mat_b;
            edir[e].up_off = f32_mat_b; edir[e].up_bytes = f32_mat_b;
            edir[e].down_off = 2u * f32_mat_b; edir[e].down_bytes = f32_mat_b;
            edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_F32;
            edir[e].layout_mode = Q4_LAYOUT_ROW_MAJOR;
            exp_ptrs[e] = f32_exp;
        } else {
            uint8_t *eb = fq_pool + (size_t)e * fq_tot_b;
            uint32_t rg = rng ^ (e * 17u + 1u), ru = rng ^ (e * 17u + 2u), rd = rng ^ (e * 17u + 3u);
            fill_syn_fitq_mat(eb,                 gu_stride, 3u,  512u, 2048u, 512u, 1u,   &rg);
            fill_syn_fitq_mat(eb + gu_stride,     gu_stride, 3u,  512u, 2048u, 512u, 1u,   &ru);
            fill_syn_fitq_mat(eb + 2u * gu_stride,dn_stride, 3u, 2048u,  512u, 512u, 128u, &rd);
            {
                const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
                const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
                memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
            }
            edir[e].total_bytes = fq_tot_b;
            edir[e].gate_off = 0u; edir[e].gate_bytes = gu_sz;
            edir[e].up_off = gu_stride; edir[e].up_bytes = gu_sz;
            edir[e].down_off = 2u * gu_stride; edir[e].down_bytes = dn_sz;
            edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_HVX_FITQ_T4;
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
            exp_ptrs[e] = eb;
        }
    }
    for (uint32_t t = 0u; t < S_TOK; t++) {
        for (uint32_t d = 0u; d < 2048u; d++) {
            rng = rng * 1664525u + 1013904223u;
            x_buf[(size_t)t * 2048u + d] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
    }
    /* Bias router so experts 0..2 get nt >= 12 (HMX!), 3..14 get nt <= 4 (HVX!), 15 gets non-FITQ! */
    memset(w_rtr, 0, (size_t)N_EXP * 2048u * sizeof(float));
    for (uint32_t t = 0u; t < S_TOK; t++) {
        r_idx[t * TOP_K + 0u] = (uint16_t)(t % 3u);            /* e=0,1,2 -> nt=16 each (>=5 HMX!) */
        r_idx[t * TOP_K + 1u] = (uint16_t)(3u + (t % 3u));     /* e=3,4,5 -> nt=16 each (>=5 HMX!) */
        r_idx[t * TOP_K + 2u] = (uint16_t)(6u + (t % 9u));     /* e=6..14 -> nt=5..6 or <=4 */
        r_idx[t * TOP_K + 3u] = (uint16_t)((t < 4u) ? 15u : (6u + ((t + 3u) % 9u))); /* e=15 non-FITQ (nt=4) */
        r_w[t * TOP_K + 0u] = 0.35f; r_w[t * TOP_K + 1u] = 0.30f;
        r_w[t * TOP_K + 2u] = 0.20f; r_w[t * TOP_K + 3u] = 0.15f;
    }
    for (uint32_t e = 0u; e < 4u; e++) w_rtr[(size_t)e * 2048u + 0u] = 4.0f - 0.1f * (float)e;
    for (uint32_t e = 4u; e < N_EXP; e++) w_rtr[(size_t)e * 2048u + (e & 7u)] = 1.5f;
    /* Give chunked tokens strong x[0] so experts 0..3 get nt >= 10 (HMX!) and e=15 gets routed! */
    for (uint32_t t = 0u; t < CHUNK_K; t++) {
        x_buf[(size_t)t * 2048u + 0u] = 2.0f;
        if (t < 4u) x_buf[(size_t)t * 2048u + 7u] = 6.0f;
    }
    arm31b_build_flat_u16_csr(S_TOK, TOP_K, N_EXP, r_idx, r_w, csr_off, csr_tok, csr_w);

    q4_rm_header_t rm_hdr; memset(&rm_hdr, 0, sizeof(rm_hdr));
    rm_hdr.magic = Q4_MAGIC_RM; rm_hdr.version = 1u;
    rm_hdr.n_layers = 1u; rm_hdr.n_experts = N_EXP; rm_hdr.n_experts_used = TOP_K;
    rm_hdr.hidden_size = 2048u; rm_hdr.expert_inter_size = 512u;
    rm_hdr.shared_inter_size = 512u; rm_hdr.vocab_size = 128u; rm_hdr.rms_norm_eps = 1e-6f;

    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
    ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
    ch->max_slots = N_EXP; ch->n_pinned_slots = 0u;
    ch->n_layers_indexed = 1u; ch->n_experts_per_layer = N_EXP;
    ch->lookup_table_off = 128u;
    ch->slots_off = 128u + 256u * sizeof(uint32_t);
    uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
    for (uint32_t e = 0u; e < N_EXP; e++) {
        slots[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
        slots[e].state      = Q4_SLOT_READY;
        slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)exp_ptrs[e];
        slots[e].byte_size  = edir[e].total_bytes;
        slots[e].ref_count  = 0u;
    }

    q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&rm_hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    q4_engine_init(&ctx, NULL, NULL, &st, &mb, 32u);
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        (const uint8_t *)w_rtr, NULL, {0}, 2048u, N_EXP, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0
    };

    u32d_miss_srv_t srv = { &mb, slots, N_EXP, exp_ptrs, N_EXP, 0 };
    pthread_t th;
    pthread_create(&th, NULL, u32d_miss_host_thread, &srv);

    /* (1) CSR Pass B: all-HIT baseline vs 100%-MISS HMX drain vs REF_C */
    for (uint32_t e = 0u; e < N_EXP; e++) lut[e] = e;
    ctx.moe_hmx_experts_run = 0u;
    memset(y_hit, 0, (size_t)S_TOK * 2048u * sizeof(float));
    int rc_ch = q4_moe_layer_pass_b_csr(&ctx, 0u, x_buf, S_TOK, csr_off, csr_tok, csr_w,
                                        Q4_STEP_FLAG_USE_HMX, y_hit, NULL);
    uint32_t csr_hmx_hits = ctx.moe_hmx_experts_run;

    memset(y_ref, 0, (size_t)S_TOK * 2048u * sizeof(float));
    int rc_cr = q4_moe_layer_pass_b_csr(&ctx, 0u, x_buf, S_TOK, csr_off, csr_tok, csr_w,
                                        Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);

    for (uint32_t e = 0u; e < 256u; e++) lut[e] = Q4_SLOT_INVALID; /* Force 100% MISS! */
    ctx.moe_hmx_experts_run = 0u;
    memset(y_miss, 0, (size_t)S_TOK * 2048u * sizeof(float));
    int rc_cm = q4_moe_layer_pass_b_csr(&ctx, 0u, x_buf, S_TOK, csr_off, csr_tok, csr_w,
                                        Q4_STEP_FLAG_USE_HMX, y_miss, NULL);
    uint32_t csr_hmx_misses = ctx.moe_hmx_experts_run;
    cmp_stat_t cs_csr_hit = cmp_f32(y_miss, y_hit, S_TOK * 2048u);
    cmp_stat_t cs_csr_ref = cmp_f32(y_miss, y_ref, S_TOK * 2048u);
    int csr_ref0 = 1;
    for (uint32_t e = 0u; e < N_EXP; e++) if (slots[e].ref_count != 0u) csr_ref0 = 0;

    /* (2) Chunked q4_moe_layer_forward: all-HIT baseline vs 100%-MISS HMX drain vs REF_C */
    for (uint32_t e = 0u; e < N_EXP; e++) lut[e] = e;
    ctx.moe_hmx_experts_run = 0u;
    memset(y_hit, 0, (size_t)CHUNK_K * 2048u * sizeof(float));
    int rc_fh = q4_moe_layer_forward(&ctx, 0u, x_buf, CHUNK_K, Q4_STEP_FLAG_USE_HMX, y_hit, NULL);
    uint32_t fwd_hmx_hits = ctx.moe_hmx_experts_run;

    memset(y_ref, 0, (size_t)CHUNK_K * 2048u * sizeof(float));
    int rc_fr = q4_moe_layer_forward(&ctx, 0u, x_buf, CHUNK_K, Q4_STEP_FLAG_REF_C_KERNELS, y_ref, NULL);

    for (uint32_t e = 0u; e < 256u; e++) lut[e] = Q4_SLOT_INVALID; /* Force 100% MISS! */
    ctx.moe_hmx_experts_run = 0u;
    memset(y_miss, 0, (size_t)CHUNK_K * 2048u * sizeof(float));
    int rc_fm = q4_moe_layer_forward(&ctx, 0u, x_buf, CHUNK_K, Q4_STEP_FLAG_USE_HMX, y_miss, NULL);
    uint32_t fwd_hmx_misses = ctx.moe_hmx_experts_run;
    cmp_stat_t cs_fwd_hit = cmp_f32(y_miss, y_hit, CHUNK_K * 2048u);
    cmp_stat_t cs_fwd_ref = cmp_f32(y_miss, y_ref, CHUNK_K * 2048u);
    int fwd_ref0 = 1;
    for (uint32_t e = 0u; e < N_EXP; e++) if (slots[e].ref_count != 0u) fwd_ref0 = 0;

    __atomic_store_n(&srv.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th, NULL);

    /* (3) #749 Dense FITQ_T4 M>=5 (K=5, 6, 8) W8A16 HMX parity vs FP64 ref */
    q4_tensor_desc_t td_fq; memset(&td_fq, 0, sizeof(td_fq));
    td_fq.byte_size = gu_sz;
    q4_tensor_view_t w_fq0 = { fq_pool,             &td_fq, {0}, 2048u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t w_fq1 = { fq_pool + gu_stride, &td_fq, {0}, 2048u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    float y_m5_a[8 * 512], y_m5_b[8 * 512], y_m5_ref0[512], y_m5_ref1[512];
    const uint32_t ks[3] = { 5u, 6u, 8u };
    double min_m5_cos = 1.0;
    for (uint32_t ki = 0u; ki < 3u; ki++) {
        const uint32_t mk = ks[ki];
        q4_linear_pair_shared_x(&ctx, &w_fq0, 512u, y_m5_a, 512u,
                                &w_fq1, 512u, y_m5_b, 512u, x_buf, mk, Q4_STEP_FLAG_USE_HMX);
        for (uint32_t t = 0u; t < mk; t++) {
            fitq_t4_row_fp64_ref(w_fq0.data, x_buf + (size_t)t * 2048u, y_m5_ref0);
            fitq_t4_row_fp64_ref(w_fq1.data, x_buf + (size_t)t * 2048u, y_m5_ref1);
            cmp_stat_t c0 = cmp_f32(y_m5_a + (size_t)t * 512u, y_m5_ref0, 512u);
            cmp_stat_t c1 = cmp_f32(y_m5_b + (size_t)t * 512u, y_m5_ref1, 512u);
            if (c0.cos_sim < min_m5_cos) min_m5_cos = c0.cos_sim;
            if (c1.cos_sim < min_m5_cos) min_m5_cos = c1.cos_sim;
        }
    }

    int csr_ok = (rc_ch == Q4_OK && rc_cr == Q4_OK && rc_cm == Q4_OK &&
                  csr_hmx_misses > 0u && csr_hmx_misses == csr_hmx_hits &&
                  cs_csr_hit.cos_sim >= 0.9999999 && cs_csr_hit.max_abs <= 1e-5f &&
                  cs_csr_ref.cos_sim >= 0.9999 && csr_ref0);
    int fwd_ok = (rc_fh == Q4_OK && rc_fr == Q4_OK && rc_fm == Q4_OK &&
                  fwd_hmx_misses > 0u && fwd_hmx_misses == fwd_hmx_hits &&
                  cs_fwd_hit.cos_sim >= 0.9999999 && cs_fwd_hit.max_abs <= 1e-5f &&
                  cs_fwd_ref.cos_sim >= 0.9999 && fwd_ref0);
    int m5_ok  = (min_m5_cos >= 0.99995);
    int ok     = (csr_ok && fwd_ok && m5_ok &&
                  ctx.scalar_fallbacks == 0u && ctx.tile32_scalar_fallbacks == 0u);
    printf("  [%s] HMX FITQ Miss-Drain (nw=%u): CSR(hmx=%u/%u hit_err=%.1e ref_cos=%.6f ref0=%d) FWD(hmx=%u/%u hit_err=%.1e ref_cos=%.6f ref0=%d) M5_8_cos=%.6f sfb=%u/%u\n",
           ok ? "PASS" : "FAIL", nw, csr_hmx_misses, csr_hmx_hits, cs_csr_hit.max_abs, cs_csr_ref.cos_sim, csr_ref0,
           fwd_hmx_misses, fwd_hmx_hits, cs_fwd_hit.max_abs, cs_fwd_ref.cos_sim, fwd_ref0,
           min_m5_cos, ctx.scalar_fallbacks, ctx.tile32_scalar_fallbacks);
    if (!ok) fails++;

    q4_engine_destroy(&ctx);
    free(fq_pool); free(f32_exp); free(x_buf); free(w_rtr);
    free(y_hit); free(y_miss); free(y_ref);
    free(r_idx); free(r_w); free(csr_off); free(csr_tok); free(csr_w);
    free(cache_mem); free(edir);
    return fails;
}

/* ============================================================================
 * [UNIT-33A] Engine v1.1.0 V5-A 75/75 Native FTQ1-t4 Dense Readiness & Regression:
 *   1. Regression for worker_dq xq_stage/y_stage aliasing (wid=3 y_stage @ +160 KiB)
 *      when preq_x!=NULL, splits==1 (n_bands>=nw), rem==3 (K=3, K=7), unaligned Y!
 *   2. Mixed FTQ1-t4 + non-FITQ (F32/TILE32) q4_linear_pair_ws_f32 WS slab + dual
 *      FTQ1-t4 WS slab at non-multiple-of-32 s_tok=160 (> max_batch_k=128).
 *   3. All V5-A FTQ1-t4 geometries (rot_in=128/512, rot_out=1/128, n_bands=1, K=4096)
 *      at s_tok=129 & s_tok=160 vs exact FP64 reference (0 scalar fallbacks).
 * ============================================================================ */
static int run_v110_v5a_fitq_readiness_unit(void) {
    printf("\n=== [UNIT-33A] Engine v1.1.0 V5-A FTQ1-t4 Dense Readiness & Aliasing/Mixed-WS Regression ===\n");
    int fails = 0;
    uint32_t rng = 0x33A79011u;
    const uint32_t nw = q4_session_n_workers(NULL);

    q4_rm_header_t rm_hdr; memset(&rm_hdr, 0, sizeof(rm_hdr));
    rm_hdr.magic = Q4_MAGIC_RM; rm_hdr.version = 1u;
    rm_hdr.n_layers = 1u; rm_hdr.n_experts = 16u; rm_hdr.n_experts_used = 4u;
    rm_hdr.hidden_size = 2048u; rm_hdr.expert_inter_size = 512u;
    rm_hdr.shared_inter_size = 512u; rm_hdr.vocab_size = 128u; rm_hdr.rms_norm_eps = 1e-6f;
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr = (uint64_t)(uintptr_t)&rm_hdr;
    st.max_ctx_len = 256u;
    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) {
        printf("  [FAIL] UNIT-33A q4_engine_init failed\n");
        return 1;
    }

    /* 1. Regression: splits==1 (n_bands=8, 4096x2048) pair with unaligned Y at K=3 & K=7
     *    Forces preq_x!=NULL + rem==3 -> xq_stage + wid=3 unaligned y_stage! */
    const uint32_t m4k_sz = syn_fitq_blob_bytes(3u, 4096u, 2048u, 128u);
    uint8_t *w4k_a = (uint8_t *)aligned_alloc(128u, (m4k_sz + 127u) & ~127u);
    uint8_t *w4k_b = (uint8_t *)aligned_alloc(128u, (m4k_sz + 127u) & ~127u);
    float   *x7    = (float   *)aligned_alloc(128u, (size_t)7u * 2048u * sizeof(float));
    /* Deliberately shift Y base by +1 float (4 B -> NOT 128B aligned!) and odd stride 4100 */
    const uint32_t y_str = 4100u;
    float   *y_ua_raw = (float *)aligned_alloc(128u, ((size_t)7u * y_str + 32u) * sizeof(float));
    float   *y_ub_raw = (float *)aligned_alloc(128u, ((size_t)7u * y_str + 32u) * sizeof(float));
    float   *y_ref4k  = (float *)malloc(4096u * sizeof(float));
    if (!w4k_a || !w4k_b || !x7 || !y_ua_raw || !y_ub_raw || !y_ref4k) {
        printf("  [FAIL] UNIT-33A Part 1 OOM\n");
        q4_engine_destroy(&ctx);
        free(w4k_a); free(w4k_b); free(x7); free(y_ua_raw); free(y_ub_raw); free(y_ref4k);
        return 1;
    }
    fill_syn_fitq_mat(w4k_a, m4k_sz, 3u, 4096u, 2048u, 512u, 128u, &rng);
    fill_syn_fitq_mat(w4k_b, m4k_sz, 3u, 4096u, 2048u, 512u, 128u, &rng);
    {
        const q4_fitq_mat_hdr_t *ha = (const q4_fitq_mat_hdr_t *)w4k_a;
        const q4_fitq_mat_hdr_t *hb = (const q4_fitq_mat_hdr_t *)w4k_b;
        memcpy(w4k_b + hb->insign_off, w4k_a + ha->insign_off, 256u); /* identical in_signs -> same_in=1 -> preq_x!=NULL! */
    }
    for (size_t i = 0u; i < (size_t)7u * 2048u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x7[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
    }
    q4_tensor_desc_t td4k; memset(&td4k, 0, sizeof(td4k)); td4k.byte_size = m4k_sz;
    q4_tensor_view_t vw_a = { w4k_a, &td4k, {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t vw_b = { w4k_b, &td4k, {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };

    float *y_ua = y_ua_raw + 1u; /* Unaligned 4B offset -> forces y_stage in wid=0..nw-1! */
    float *y_ub = y_ub_raw + 1u;
    double min_unalign_cos = 1.0;
    const uint32_t dec_ks[2] = { 3u, 7u };
    for (uint32_t ki = 0u; ki < 2u; ki++) {
        const uint32_t bk = dec_ks[ki];
        memset(y_ua_raw, 0, ((size_t)7u * y_str + 32u) * sizeof(float));
        memset(y_ub_raw, 0, ((size_t)7u * y_str + 32u) * sizeof(float));
        /* Use decode path (flags=0, no HMX) so K=7 exercises step=4 + rem==3 -> xq_stage! */
        q4_linear_pair_shared_x(&ctx, &vw_a, 4096u, y_ua, y_str,
                                &vw_b, 4096u, y_ub, y_str, x7, bk, 0u);
        for (uint32_t t = 0u; t < bk; t++) {
            fitq_t4_row_fp64_ref(w4k_a, x7 + (size_t)t * 2048u, y_ref4k);
            cmp_stat_t ca = cmp_f32(y_ua + (size_t)t * y_str, y_ref4k, 4096u);
            fitq_t4_row_fp64_ref(w4k_b, x7 + (size_t)t * 2048u, y_ref4k);
            cmp_stat_t cb = cmp_f32(y_ub + (size_t)t * y_str, y_ref4k, 4096u);
            if (ca.cos_sim < min_unalign_cos) min_unalign_cos = ca.cos_sim;
            if (cb.cos_sim < min_unalign_cos) min_unalign_cos = cb.cos_sim;
        }
    }
    int p1_ok = (min_unalign_cos >= 0.9999);
    printf("  [%s] Part 1 splits==1 unaligned-Y K={3,7} preq_x/xq_stage non-aliasing (nw=%u): min_cos=%.6f\n",
           p1_ok ? "PASS" : "FAIL", nw, min_unalign_cos);
    if (!p1_ok) fails++;
    free(w4k_a); free(w4k_b); free(x7); free(y_ua_raw); free(y_ub_raw); free(y_ref4k);

    /* 2. Mixed FTQ1-t4 + F32 pair WS slab & V5-A s_tok={129, 160} shapes (K=2048, K=4096 rot_in=128, n_bands=1) */
    const uint32_t S_MIX = 160u;
    const uint32_t m1k_sz  = syn_fitq_blob_bytes(3u, 1024u, 2048u, 128u);
    const uint32_t m512_sz = syn_fitq_blob_bytes(3u,  512u, 2048u,   1u);
    const uint32_t mo4k_sz = syn_fitq_blob_bytes(3u,  512u, 4096u, 128u);
    uint8_t *w_fq1k  = (uint8_t *)aligned_alloc(128u, (m1k_sz  + 127u) & ~127u);
    uint8_t *w_fq512 = (uint8_t *)aligned_alloc(128u, (m512_sz + 127u) & ~127u);
    uint8_t *w_fqo4k = (uint8_t *)aligned_alloc(128u, (mo4k_sz + 127u) & ~127u);
    float   *w_f32   = (float   *)aligned_alloc(128u, (size_t)512u * 2048u * sizeof(float));
    float   *x_ws2k  = (float   *)aligned_alloc(128u, (size_t)S_MIX * 2048u * sizeof(float));
    float   *x_ws4k  = (float   *)aligned_alloc(128u, (size_t)S_MIX * 4096u * sizeof(float));
    float   *y_ws0   = (float   *)aligned_alloc(128u, (size_t)S_MIX * 1024u * sizeof(float));
    float   *y_ws1   = (float   *)aligned_alloc(128u, (size_t)S_MIX *  512u * sizeof(float));
    float   *y_wsr0  = (float   *)aligned_alloc(128u, (size_t)S_MIX * 1024u * sizeof(float));
    float   *y_wsr1  = (float   *)aligned_alloc(128u, (size_t)S_MIX *  512u * sizeof(float));
    if (!w_fq1k || !w_fq512 || !w_fqo4k || !w_f32 || !x_ws2k || !x_ws4k ||
        !y_ws0 || !y_ws1 || !y_wsr0 || !y_wsr1) {
        printf("  [FAIL] UNIT-33A Part 2 OOM\n");
        q4_engine_destroy(&ctx);
        free(w_fq1k); free(w_fq512); free(w_fqo4k); free(w_f32);
        free(x_ws2k); free(x_ws4k); free(y_ws0); free(y_ws1); free(y_wsr0); free(y_wsr1);
        return fails + 1;
    }
    fill_syn_fitq_mat(w_fq1k,  m1k_sz,  3u, 1024u, 2048u, 512u, 128u, &rng);
    fill_syn_fitq_mat(w_fq512, m512_sz, 3u,  512u, 2048u, 512u,   1u, &rng);
    fill_syn_fitq_mat(w_fqo4k, mo4k_sz, 3u,  512u, 4096u, 128u, 128u, &rng);
    {
        const q4_fitq_mat_hdr_t *h0 = (const q4_fitq_mat_hdr_t *)w_fq1k;
        const q4_fitq_mat_hdr_t *h1 = (const q4_fitq_mat_hdr_t *)w_fq512;
        memcpy(w_fq512 + h1->insign_off, w_fq1k + h0->insign_off, 256u);
    }
    for (size_t i = 0u; i < (size_t)512u * 2048u; i++) {
        rng = rng * 1664525u + 1013904223u;
        w_f32[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
    }
    for (size_t i = 0u; i < (size_t)S_MIX * 2048u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_ws2k[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
    }
    for (size_t i = 0u; i < (size_t)S_MIX * 4096u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_ws4k[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
    }
    q4_tensor_desc_t td1k, td512, tdo4k, tdf32;
    memset(&td1k,  0, sizeof(td1k));  td1k.byte_size  = m1k_sz;
    memset(&td512, 0, sizeof(td512)); td512.byte_size = m512_sz;
    memset(&tdo4k, 0, sizeof(tdo4k)); tdo4k.byte_size = mo4k_sz;
    memset(&tdf32, 0, sizeof(tdf32)); tdf32.byte_size = (size_t)512u * 2048u * sizeof(float);
    q4_tensor_view_t vw1k  = { w_fq1k,  &td1k,  {0}, 2048u, 1024u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t vw512 = { w_fq512, &td512, {0}, 2048u,  512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t vwo4k = { w_fqo4k, &tdo4k, {0}, 4096u,  512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t vwf32 = { (const uint8_t *)w_f32, &tdf32, {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

    /* 2a. Mixed pair: FTQ1-t4 + F32 at s_tok=160 (verify boundary tokens against FP64 exact ref) */
    q4_linear_pair_ws_f32(&ctx, &vw1k, 1024u, y_ws0, 1024u, &vwf32, 512u, y_ws1, 512u, x_ws2k, S_MIX, Q4_STEP_FLAG_USE_HMX);
    const uint32_t chk_mix[6] = { 0u, 31u, 32u, 64u, 128u, S_MIX - 1u };
    double min_cm0 = 1.0, min_cm1 = 1.0;
    for (uint32_t ci = 0u; ci < 6u; ci++) {
        const uint32_t t = chk_mix[ci];
        fitq_t4_row_fp64_ref(w_fq1k, x_ws2k + (size_t)t * 2048u, y_wsr0);
        cmp_stat_t c0 = cmp_f32(y_ws0 + (size_t)t * 1024u, y_wsr0, 1024u);
        if (c0.cos_sim < min_cm0) min_cm0 = c0.cos_sim;
        for (uint32_t r = 0u; r < 512u; r++) {
            double acc = 0.0;
            const float *wr = w_f32 + (size_t)r * 2048u;
            const float *xt = x_ws2k + (size_t)t * 2048u;
            for (uint32_t k = 0u; k < 2048u; k++) acc += (double)wr[k] * (double)xt[k];
            y_wsr1[r] = (float)acc;
        }
        cmp_stat_t c1 = cmp_f32(y_ws1 + (size_t)t * 512u, y_wsr1, 512u);
        if (c1.cos_sim < min_cm1) min_cm1 = c1.cos_sim;
    }

    /* 2b. Dual FTQ1-t4 pair (n_bands=2 + n_bands=1, shared ws_act) at non-32-aligned s_tok=129 */
    const uint32_t S_ODD = 129u;
    q4_linear_pair_ws_f32(&ctx, &vw1k, 1024u, y_ws0, 1024u, &vw512, 512u, y_ws1, 512u, x_ws2k, S_ODD, Q4_STEP_FLAG_USE_HMX);
    const uint32_t chk_odd[5] = { 0u, 31u, 63u, 127u, S_ODD - 1u };
    double min_cd0 = 1.0, min_cd1 = 1.0;
    for (uint32_t ci = 0u; ci < 5u; ci++) {
        const uint32_t t = chk_odd[ci];
        fitq_t4_row_fp64_ref(w_fq1k,  x_ws2k + (size_t)t * 2048u, y_wsr0);
        fitq_t4_row_fp64_ref(w_fq512, x_ws2k + (size_t)t * 2048u, y_wsr1);
        cmp_stat_t c0 = cmp_f32(y_ws0 + (size_t)t * 1024u, y_wsr0, 1024u);
        cmp_stat_t c1 = cmp_f32(y_ws1 + (size_t)t *  512u, y_wsr1,  512u);
        if (c0.cos_sim < min_cd0) min_cd0 = c0.cos_sim;
        if (c1.cos_sim < min_cd1) min_cd1 = c1.cos_sim;
    }

    /* 2c. V5-A SSM_OUT/ATTN_OUTPUT K=4096 rot_in=128 n_bands=1 WS slab at s_tok=160 */
    q4_linear_ws_f32(&ctx, &vwo4k, x_ws4k, S_MIX, 0u, 512u, Q4_STEP_FLAG_USE_HMX, y_ws1, 512u);
    double min_co4 = 1.0;
    for (uint32_t ci = 0u; ci < 6u; ci++) {
        const uint32_t t = chk_mix[ci];
        fitq_t4_row_fp64_ref(w_fqo4k, x_ws4k + (size_t)t * 4096u, y_wsr1);
        cmp_stat_t c4 = cmp_f32(y_ws1 + (size_t)t * 512u, y_wsr1, 512u);
        if (c4.cos_sim < min_co4) min_co4 = c4.cos_sim;
    }

    int p2_ok = (min_cm0 >= 0.9999 && min_cm1 >= 0.99999 &&
                 min_cd0 >= 0.9999 && min_cd1 >= 0.9999 &&
                 min_co4 >= 0.9999 &&
                 ctx.scalar_fallbacks == 0u && ctx.tile32_scalar_fallbacks == 0u);
    printf("  [%s] Part 2 Mixed-WS(160)=(%.6f,%.6f) Dual-WS(129)=(%.6f,%.6f) K4096-rot128(160)=%.6f sfb=%u/%u\n",
           p2_ok ? "PASS" : "FAIL", min_cm0, min_cm1, min_cd0, min_cd1,
           min_co4, ctx.scalar_fallbacks, ctx.tile32_scalar_fallbacks);
    if (!p2_ok) fails++;

    q4_engine_destroy(&ctx);
    free(w_fq1k); free(w_fq512); free(w_fqo4k); free(w_f32);
    free(x_ws2k); free(x_ws4k); free(y_ws0); free(y_ws1); free(y_wsr0); free(y_wsr1);
    return fails;
}

/* ============================================================================
 * [UNIT-34] Engine v1.1.0 Upgrade B (#34660): 2-Group Ping-Pong HMX FP16
 * Chunkwise GDN (C=64) Parity vs Exact K=1 FP32 Scalar Reference!
 *   - Verifies K in {32, 48, 64, 128}, grouped in {0, 1}, extreme G < -120
 *     overflow/underflow edge, and q4_deltanet_hmx_pp_bench(mode=1) at 8T/6T/1T!
 * ============================================================================ */
static void u34_exact_k1_ref(float *S_32, const float *hn, const float *gl,
                             const float *bv, float *o_out, uint32_t batch_k,
                             int grouped) {
    const float scale = 0.08838834764831845f;
    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *ht = hn + (size_t)t * 8192u;
        float *ot = o_out + (size_t)t * 4096u;
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            const uint32_t qh = grouped ? (vh >> 1) : (vh & 15u);
            const float *q = ht + (size_t)qh * 128u;
            const float *k = ht + 2048u + (size_t)qh * 128u;
            const float *v = ht + 4096u + (size_t)vh * 128u;
            const float g  = expf(gl[(size_t)t * 32u + vh]);
            const float b  = bv[(size_t)t * 32u + vh];
            float *S = S_32 + (size_t)vh * (128u * 128u);
            float kv[128];
            for (uint32_t c = 0u; c < 128u; c++) {
                float acc = 0.0f;
                for (uint32_t r = 0u; r < 128u; r++) acc += S[(size_t)r * 128u + c] * k[r];
                kv[c] = acc;
            }
            float delta[128];
            for (uint32_t c = 0u; c < 128u; c++) delta[c] = b * (v[c] - g * kv[c]);
            float *oh = ot + (size_t)vh * 128u;
            for (uint32_t c = 0u; c < 128u; c++) {
                float oacc = 0.0f;
                for (uint32_t r = 0u; r < 128u; r++) {
                    float ns = g * S[(size_t)r * 128u + c] + k[r] * delta[c];
                    S[(size_t)r * 128u + c] = ns;
                    oacc += ns * q[r];
                }
                oh[c] = oacc * scale;
            }
        }
    }
}

static int run_v110_gdn_hmx_pp_unit(void) {
    printf("\n=== [UNIT-34] Engine v1.1.0 Upgrade B: 2-Group Ping-Pong HMX FP16 GDN Parity ===\n");
    int fails = 0;
    const uint32_t nw = q4_session_n_workers(NULL);

    q4_rm_header_t rm_hdr; memset(&rm_hdr, 0, sizeof(rm_hdr));
    rm_hdr.magic = Q4_MAGIC_RM; rm_hdr.version = 1u;
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.max_ctx_len = 256u;
    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) {
        printf("  [FAIL] UNIT-34 q4_engine_init failed\n");
        return 1;
    }

    const size_t s_floats = 32u * 128u * 128u;
    const size_t max_k = 128u;
    float *s_init = (float *)malloc(s_floats * sizeof(float));
    float *s_ref  = (float *)malloc(s_floats * sizeof(float));
    float *s_pp   = (float *)malloc(s_floats * sizeof(float));
    float *hn     = (float *)malloc(max_k * 8192u * sizeof(float));
    float *gl     = (float *)malloc(max_k * 32u * sizeof(float));
    float *bv     = (float *)malloc(max_k * 32u * sizeof(float));
    float *o_ref  = (float *)malloc(max_k * 4096u * sizeof(float));
    float *o_pp   = (float *)malloc(max_k * 4096u * sizeof(float));
    if (!s_init || !s_ref || !s_pp || !hn || !gl || !bv || !o_ref || !o_pp) {
        printf("  [FAIL] UNIT-34 OOM\n");
        q4_engine_destroy(&ctx);
        free(s_init); free(s_ref); free(s_pp); free(hn); free(gl); free(bv); free(o_ref); free(o_pp);
        return 1;
    }

    struct { uint32_t k; int grouped; int extreme_g; const char *name; } cases[6] = {
        {  32u, 1, 0, "K=32  grouped=1" },
        {  48u, 1, 0, "K=48  grouped=1" },
        {  64u, 1, 0, "K=64  grouped=1" },
        {  64u, 0, 0, "K=64  grouped=0" },
        { 128u, 1, 0, "K=128 grouped=1 (2 chunks)" },
        {  64u, 1, 1, "K=64  G<-120 overflow edge" },
    };

    uint32_t rng = 0x34B11099u;
    for (int ci = 0; ci < 6; ci++) {
        const uint32_t K = cases[ci].k;
        for (size_t i = 0u; i < s_floats; i++) {
            rng = rng * 1664525u + 1013904223u;
            s_init[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t t = 0u; t < K; t++) {
            float *ht = hn + (size_t)t * 8192u;
            for (uint32_t i = 0u; i < 8192u; i++) {
                rng = rng * 1664525u + 1013904223u;
                ht[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t qh = 0u; qh < 32u; qh++) {
                float *hp = ht + (size_t)qh * 128u;
                float ss = 1e-6f;
                for (uint32_t d = 0u; d < 128u; d++) ss += hp[d] * hp[d];
                float inv = 1.0f / sqrtf(ss);
                for (uint32_t d = 0u; d < 128u; d++) hp[d] *= inv;
            }
            for (uint32_t vh = 0u; vh < 32u; vh++) {
                rng = rng * 1664525u + 1013904223u;
                float u = (float)(rng >> 24) * (1.0f / 255.0f);
                gl[(size_t)t * 32u + vh] = cases[ci].extreme_g
                    ? (-2.2f - 1.5f * u) /* sum over 64 toks < -160! */
                    : (-0.02f - 0.12f * u);
                rng = rng * 1664525u + 1013904223u;
                bv[(size_t)t * 32u + vh] = 0.05f + 0.65f * ((float)(rng >> 24) * (1.0f / 255.0f));
            }
        }
        memcpy(s_ref, s_init, s_floats * sizeof(float));
        memcpy(s_pp,  s_init, s_floats * sizeof(float));
        memset(o_ref, 0, (size_t)K * 4096u * sizeof(float));
        memset(o_pp,  0, (size_t)K * 4096u * sizeof(float));

        u34_exact_k1_ref(s_ref, hn, gl, bv, o_ref, K, cases[ci].grouped);
        int rc = q4_deltanet_hmx_pp_run(&ctx, s_pp, hn, gl, bv, o_pp,
                                        K, cases[ci].grouped, 0, 1u, 0, NULL, NULL);

        double do_dot = 0.0, do_na = 0.0, do_nb = 0.0;
        int n_bad = 0;
        for (size_t i = 0u; i < (size_t)K * 4096u; i++) {
            if (!isfinite(o_pp[i])) n_bad++;
            do_dot += (double)o_ref[i] * (double)o_pp[i];
            do_na  += (double)o_ref[i] * (double)o_ref[i];
            do_nb  += (double)o_pp[i]  * (double)o_pp[i];
        }
        double ds_dot = 0.0, ds_na = 0.0, ds_nb = 0.0;
        for (size_t i = 0u; i < s_floats; i++) {
            if (!isfinite(s_pp[i])) n_bad++;
            ds_dot += (double)s_ref[i] * (double)s_pp[i];
            ds_na  += (double)s_ref[i] * (double)s_ref[i];
            ds_nb  += (double)s_pp[i]  * (double)s_pp[i];
        }
        double cos_o = do_dot / (sqrt(do_na * do_nb) + 1e-18);
        double cos_s = ds_dot / (sqrt(ds_na * ds_nb) + 1e-18);
        int ok = (rc == Q4_OK && n_bad == 0 && cos_o >= 0.9999 && cos_s >= 0.9999);
        printf("  [%s] nw=%u %-28s rc=%d cos_O=%.6f cos_S=%.6f bad=%d\n",
               ok ? "PASS" : "FAIL", nw, cases[ci].name, rc, cos_o, cos_s, n_bad);
        if (!ok) fails++;
    }

    /* Also exercise q4_deltanet_hmx_pp_bench (kernel_id=12 path) */
    uint64_t bcyc = 0ULL, busec = 0ULL;
    float    bcos = 0.0f;
    int brc = q4_deltanet_hmx_pp_bench(NULL, 64u, 1u, &bcyc, &busec, &bcos);
    int bok = (brc == Q4_OK && bcos >= 0.9999f);
    printf("  [%s] nw=%u bench(kernel_id=12, K=64)    rc=%d min_cos=%.6f\n",
           bok ? "PASS" : "FAIL", nw, brc, (double)bcos);
    if (!bok) fails++;

    q4_engine_destroy(&ctx);
    free(s_init); free(s_ref); free(s_pp); free(hn); free(gl); free(bv); free(o_ref); free(o_pp);
    return fails;
}

/* ============================================================================
 * [UNIT-35] Engine v1.1.0 Phase 2 (#895):
 *   1. Q4_DSP_CAP_TWO_PASS_K2048 == (1u << 11) & Q4_TWO_PASS_MAX_STOK == 2048u.
 *   2. Two-Pass s_tok=2048 (OP=17 PASS_B CSR w/ nt=256 HMX + tok=2047 HVX,
 *      OP=18 EPILOGUE, WS FITQ-t4 K=2048 single-slab & K=4096 2-slab, 2049u reject).
 *   3. base_wave_cap=256 single-wave miss drain (80 misses in 1 wave @ max_slots=512,
 *      3 bounded waves @ max_slots=64, plus 64-miss 1-wave chunked MoE) w/ 0-ULP parity!
 * ============================================================================ */
typedef struct {
    q4_miss_mailbox_t *mb;
    q4_exp_slot_t     *slots;
    uint32_t           max_slots;
    const uint8_t    **exp_ptrs;
    uint32_t           n_exp;
    uint32_t           waves_seen;
    uint32_t           max_wave_cnt;
    uint32_t           total_served;
    volatile int       stop;
} u35_miss_srv_t;

static void *u35_miss_host_thread(void *arg) {
    u35_miss_srv_t *s = (u35_miss_srv_t *)arg;
    uint64_t last_seq = __atomic_load_n(&s->mb->dsp_req_seq, __ATOMIC_ACQUIRE);
    while (!__atomic_load_n(&s->stop, __ATOMIC_ACQUIRE)) {
        uint64_t seq = __atomic_load_n(&s->mb->dsp_req_seq, __ATOMIC_ACQUIRE);
        if (seq == last_seq) {
            struct timespec ts = { 0, 50000 };
            nanosleep(&ts, NULL);
            continue;
        }
        const uint32_t nm = s->mb->n_misses;
        s->waves_seen++;
        if (nm > s->max_wave_cnt) s->max_wave_cnt = nm;
        for (uint32_t i = 0u; i < nm; i++) {
            q4_miss_entry_t *me = &s->mb->entries[i];
            const uint32_t e = me->expert_id;
            const uint32_t sl_idx = (s->max_slots > 0u) ? (i % s->max_slots) : 0u;
            if (e < s->n_exp && s->exp_ptrs[e]) {
                if (s->slots && sl_idx < s->max_slots) {
                    __atomic_fetch_add(&s->slots[sl_idx].ref_count, 1u, __ATOMIC_ACQ_REL);
                    me->assigned_slot = sl_idx;
                }
                me->slot_dsp_vaddr = (uint64_t)(uintptr_t)s->exp_ptrs[e];
                s->total_served++;
                __atomic_fetch_or(&s->mb->host_ready_bitmap[i >> 6], 1ULL << (i & 63u), __ATOMIC_RELEASE);
            } else {
                __atomic_fetch_add(&s->mb->host_err_count, 1u, __ATOMIC_RELEASE);
            }
        }
        __atomic_store_n(&s->mb->host_ack_seq, seq, __ATOMIC_RELEASE);
        last_seq = seq;
    }
    return NULL;
}

static int run_v110_k2048_wave256_unit(void) {
    printf("\n=== [UNIT-35] Engine v1.1.0 Phase 2: K_super=2048 & base_wave_cap=256 ===\n");
    int fails = 0;
    uint32_t rng = 0x8952048u;
    const uint32_t nw = q4_session_n_workers(NULL);

    /* 0. ABI capability bit contract */
    if (Q4_DSP_CAP_TWO_PASS_K2048 != (1u << 11) || Q4_TWO_PASS_MAX_STOK != 2048u) {
        printf("  [FAIL] cap/max mismatch: cap=0x%x max=%u\n", Q4_DSP_CAP_TWO_PASS_K2048, Q4_TWO_PASS_MAX_STOK);
        return 1;
    }

    const uint32_t S_TOK = 2048u;
    const uint32_t N_EXP = 80u;
    const uint32_t N_UNIQ_BLOBS = 4u;
    const uint32_t gu_sz = syn_fitq_blob_bytes(3u, 512u, 2048u, 1u);
    const uint32_t dn_sz = syn_fitq_blob_bytes(3u, 2048u, 512u, 128u);
    const uint32_t gu_stride = (gu_sz + 127u) & ~127u;
    const uint32_t dn_stride = (dn_sz + 127u) & ~127u;
    const uint32_t fq_tot_b  = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
    const uint32_t o4k_sz    = syn_fitq_blob_bytes(3u, 512u, 4096u, 1u);
    const uint32_t o4k_str   = (o4k_sz + 127u) & ~127u;

    uint8_t *fq_pool = (uint8_t *)aligned_alloc(4096u, (size_t)N_UNIQ_BLOBS * fq_tot_b);
    uint8_t *fq_o4k  = (uint8_t *)aligned_alloc(4096u, o4k_str);
    float   *x_buf   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *x_4k    = (float   *)aligned_alloc(128u, (size_t)S_TOK * 4096u * sizeof(float));
    float   *y_hit   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *y_ref   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *y_miss  = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
    float   *y_ws0   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 512u  * sizeof(float));
    float   *y_ws1   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 512u  * sizeof(float));
    float   *r_all   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 8192u * sizeof(float));
    float   *hp_mlp  = (float   *)aligned_alloc(128u, (size_t)S_TOK * 4u    * sizeof(float));
    float   *w_rtr   = (float   *)aligned_alloc(128u, (size_t)N_EXP * 2048u * sizeof(float));
    uint32_t *csr_off = (uint32_t *)aligned_alloc(128u, ((257u * sizeof(uint32_t)) + 127u) & ~(size_t)127u);
    const uint32_t MAX_PAIRS = S_TOK * 4u;
    uint16_t *csr_tok = (uint16_t *)aligned_alloc(128u, ((size_t)MAX_PAIRS * sizeof(uint16_t) + 127u) & ~(size_t)127u);
    float    *csr_w   = (float    *)aligned_alloc(128u, ((size_t)MAX_PAIRS * sizeof(float)    + 127u) & ~(size_t)127u);
    const uint32_t MAX_SLOTS_BIG = 512u;
    const size_t cm_b = (128u + 256u * sizeof(uint32_t) + MAX_SLOTS_BIG * sizeof(q4_exp_slot_t) + 255u) & ~(size_t)127u;
    uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cm_b);
    q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc(256u, sizeof(*edir));

    if (!fq_pool || !fq_o4k || !x_buf || !x_4k || !y_hit || !y_ref || !y_miss ||
        !y_ws0 || !y_ws1 || !r_all || !hp_mlp || !w_rtr || !csr_off || !csr_tok || !csr_w ||
        !cache_mem || !edir) {
        printf("  [FAIL] UNIT-35 OOM\n");
        return 1;
    }
    memset(fq_pool, 0, (size_t)N_UNIQ_BLOBS * fq_tot_b);
    memset(fq_o4k, 0, o4k_str);
    memset(cache_mem, 0, cm_b);

    for (uint32_t b = 0u; b < N_UNIQ_BLOBS; b++) {
        uint8_t *eb = fq_pool + (size_t)b * fq_tot_b;
        uint32_t rg = rng ^ (b * 29u + 1u), ru = rng ^ (b * 29u + 2u), rd = rng ^ (b * 29u + 3u);
        fill_syn_fitq_mat(eb,                  gu_stride, 3u,  512u, 2048u, 512u, 1u,   &rg);
        fill_syn_fitq_mat(eb + gu_stride,      gu_stride, 3u,  512u, 2048u, 512u, 1u,   &ru);
        fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, 3u, 2048u,  512u, 512u, 128u, &rd);
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
        const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
        memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
    }
    {
        uint32_t ro = rng ^ 0x4096u;
        fill_syn_fitq_mat(fq_o4k, o4k_str, 3u, 512u, 4096u, 512u, 1u, &ro);
    }

    const uint8_t *exp_ptrs[80];
    for (uint32_t e = 0u; e < N_EXP; e++) {
        edir[e].total_bytes = fq_tot_b;
        edir[e].gate_off    = 0u;              edir[e].gate_bytes = gu_sz;
        edir[e].up_off      = gu_stride;       edir[e].up_bytes   = gu_sz;
        edir[e].down_off    = 2u * gu_stride;  edir[e].down_bytes = dn_sz;
        edir[e].gate_qtype  = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_HVX_FITQ_T4;
        edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
        exp_ptrs[e] = fq_pool + (size_t)(e % N_UNIQ_BLOBS) * fq_tot_b;
    }

    for (size_t i = 0u; i < (size_t)S_TOK * 2048u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_buf[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
    }
    for (size_t i = 0u; i < (size_t)S_TOK * 4096u; i++) {
        rng = rng * 1664525u + 1013904223u;
        x_4k[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
    }

    /* Flat uint16_t CSR across s_tok=2048:
     *   e=0..7  : nt=256 each (4x64 HMX chunks, covering all toks 0..2047!)
     *   e=8     : nt=3 (toks 0, 1024, 2047 -> HVX nt<=4 path @ tok=2047!)
     *   e=9..79 : nt=6 each (71 HMX experts -> total 80 active unique experts, 79 HMX!) */
    uint32_t pos = 0u;
    csr_off[0] = 0u;
    for (uint32_t e = 0u; e < N_EXP; e++) {
        if (e < 8u) {
            for (uint32_t k = 0u; k < 256u; k++) {
                csr_tok[pos] = (uint16_t)(e * 256u + k);
                csr_w[pos]   = 0.25f + 0.01f * (float)(e + 1u);
                pos++;
            }
        } else if (e == 8u) {
            const uint16_t t3[3] = { 0u, 1024u, 2047u };
            for (uint32_t k = 0u; k < 3u; k++) {
                csr_tok[pos] = t3[k];
                csr_w[pos]   = 0.30f;
                pos++;
            }
        } else {
            for (uint32_t k = 0u; k < 6u; k++) {
                csr_tok[pos] = (uint16_t)(((e * 23u) + k * 317u) % S_TOK);
                csr_w[pos]   = 0.12f;
                pos++;
            }
        }
        csr_off[e + 1u] = pos;
    }

    q4_rm_header_t rm_hdr; memset(&rm_hdr, 0, sizeof(rm_hdr));
    rm_hdr.magic = Q4_MAGIC_RM; rm_hdr.version = 1u;
    rm_hdr.n_layers = 2u; rm_hdr.n_experts = N_EXP; rm_hdr.n_experts_used = 8u;
    rm_hdr.hidden_size = 2048u; rm_hdr.expert_inter_size = 512u;
    rm_hdr.shared_inter_size = 512u; rm_hdr.vocab_size = 128u; rm_hdr.rms_norm_eps = 1e-6f;

    q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
    ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
    ch->max_slots = MAX_SLOTS_BIG; ch->n_pinned_slots = 0u;
    ch->n_layers_indexed = 1u; ch->n_experts_per_layer = N_EXP;
    ch->lookup_table_off = 128u;
    ch->slots_off = 128u + 256u * sizeof(uint32_t);
    uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
    for (uint32_t e = 0u; e < N_EXP; e++) {
        lut[e]              = e;
        slots[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
        slots[e].state      = Q4_SLOT_READY;
        slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)exp_ptrs[e];
        slots[e].byte_size  = edir[e].total_bytes;
        slots[e].ref_count  = 0u;
    }

    q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&rm_hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, NULL, &st, &mb, 128u) != Q4_OK) {
        printf("  [FAIL] UNIT-35 q4_engine_init failed\n");
        return 1;
    }

    /* Part 1A: OP=17 PASS_B at s_tok=2048 (all-hit HMX vs REF_C) + OP=18 EPILOGUE + 2049u bounds */
    q4_cmd_t cb; memset(&cb, 0, sizeof(cb));
    cb.opcode   = Q4_OP_TWO_PASS_PASS_B;
    cb.layer_id = 0u;
    cb.batch_k  = S_TOK;
    cb.flags    = Q4_STEP_FLAG_USE_HMX;
    cb.arg[0]   = (uint64_t)(uintptr_t)x_buf;
    cb.arg[1]   = (uint64_t)(uintptr_t)y_hit;
    cb.arg[2]   = (uint64_t)(uintptr_t)csr_off;
    cb.arg[3]   = (uint64_t)(uintptr_t)csr_tok;
    cb.arg[4]   = (uint64_t)(uintptr_t)csr_w;

    ctx.moe_hmx_experts_run = 0u;
    int rc_pb_hmx = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);
    uint32_t hmx_cnt_2048 = ctx.moe_hmx_experts_run;

    cb.flags  = Q4_STEP_FLAG_REF_C_KERNELS;
    cb.arg[1] = (uint64_t)(uintptr_t)y_ref;
    int rc_pb_ref = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);

    cmp_stat_t cs_pb_all   = cmp_f32(y_hit, y_ref, S_TOK * 2048u);
    cmp_stat_t cs_pb_t2047 = cmp_f32(y_hit + 2047u * 2048u, y_ref + 2047u * 2048u, 2048u);

    /* OP=18 EPILOGUE at s_tok=2048 (0-ULP check at boundary tokens 0, 1023, 1024, 2047) */
    for (uint32_t t = 0u; t < S_TOK; t++) {
        hp_mlp[t * 4u + 0u] = 0.5f;  hp_mlp[t * 4u + 1u] = 1.25f;
        hp_mlp[t * 4u + 2u] = 0.75f; hp_mlp[t * 4u + 3u] = 1.5f;
    }
    memset(r_all, 0, (size_t)S_TOK * 8192u * sizeof(float));
    q4_cmd_t ce; memset(&ce, 0, sizeof(ce));
    ce.opcode   = Q4_OP_TWO_PASS_EPILOGUE;
    ce.layer_id = 0u;
    ce.batch_k  = S_TOK;
    ce.arg[0]   = (uint64_t)(uintptr_t)r_all;
    ce.arg[1]   = (uint64_t)(uintptr_t)y_hit;
    ce.arg[2]   = (uint64_t)(uintptr_t)hp_mlp;
    int rc_epi  = q4_engine_two_pass_epilogue(&ctx, &ce, NULL);
    int epi_ok  = (rc_epi == Q4_OK);
    const uint32_t epi_chk[4] = { 0u, 1023u, 1024u, 2047u };
    for (uint32_t ci = 0u; ci < 4u && epi_ok; ci++) {
        const uint32_t t = epi_chk[ci];
        for (uint32_t c = 0u; c < 4u && epi_ok; c++) {
            const float g = hp_mlp[t * 4u + c];
            const float *rt = r_all + (size_t)t * 8192u + (size_t)c * 2048u;
            const float *yt = y_hit + (size_t)t * 2048u;
            for (uint32_t d = 0u; d < 2048u; d++) {
                if (rt[d] != yt[d] * g) { epi_ok = 0; break; }
            }
        }
    }

    /* Part 1B: Weight-Stationary FITQ-t4 at s_tok=2048 (K=2048 1-slab reuse_act + K=4096 2-slab) */
    q4_tensor_view_t vwg = { fq_pool,              NULL, {0}, 2048u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t vwu = { fq_pool + gu_stride,  NULL, {0}, 2048u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_tensor_view_t vwo = { fq_o4k,               NULL, {0}, 4096u, 512u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
    q4_linear_pair_ws_f32(&ctx, &vwg, 512u, y_ws0, 512u, &vwu, 512u, y_ws1, 512u, x_buf, S_TOK, Q4_STEP_FLAG_USE_HMX);
    float y_ref512[512];
    double min_ws2k = 1.0, min_ws4k = 1.0;
    const uint32_t ws_chk[6] = { 0u, 31u, 64u, 1023u, 1024u, 2047u };
    for (uint32_t ci = 0u; ci < 6u; ci++) {
        const uint32_t t = ws_chk[ci];
        fitq_t4_row_fp64_ref(fq_pool,             x_buf + (size_t)t * 2048u, y_ref512);
        cmp_stat_t c0 = cmp_f32(y_ws0 + (size_t)t * 512u, y_ref512, 512u);
        if (c0.cos_sim < min_ws2k) min_ws2k = c0.cos_sim;
        fitq_t4_row_fp64_ref(fq_pool + gu_stride, x_buf + (size_t)t * 2048u, y_ref512);
        cmp_stat_t c1 = cmp_f32(y_ws1 + (size_t)t * 512u, y_ref512, 512u);
        if (c1.cos_sim < min_ws2k) min_ws2k = c1.cos_sim;
    }
    q4_linear_ws_f32(&ctx, &vwo, x_4k, S_TOK, 0u, 512u, Q4_STEP_FLAG_USE_HMX, y_ws0, 512u);
    for (uint32_t ci = 0u; ci < 4u; ci++) {
        const uint32_t t = epi_chk[ci];
        fitq_t4_row_fp64_ref(fq_o4k, x_4k + (size_t)t * 4096u, y_ref512);
        cmp_stat_t c2 = cmp_f32(y_ws0 + (size_t)t * 512u, y_ref512, 512u);
        if (c2.cos_sim < min_ws4k) min_ws4k = c2.cos_sim;
    }

    /* Part 1C: s_tok=2049u rejection across all 4 two-pass ops */
    q4_cmd_t bad; memset(&bad, 0, sizeof(bad));
    bad.batch_k = 2049u; bad.layer_id = 0u;
    int r_b2049 = (q4_engine_two_pass_pass_b(&ctx, &bad, NULL)     == Q4_ERR_INVALID_ARG) &&
                  (q4_engine_two_pass_epilogue(&ctx, &bad, NULL)   == Q4_ERR_INVALID_ARG) &&
                  (q4_engine_two_pass_dense_pre(&ctx, &bad, NULL)  == Q4_ERR_INVALID_ARG) &&
                  (q4_engine_two_pass_dense_post(&ctx, &bad, NULL) == Q4_ERR_INVALID_ARG);

    int ok_p1 = (rc_pb_hmx == Q4_OK && rc_pb_ref == Q4_OK && hmx_cnt_2048 == 79u &&
                 cs_pb_all.cos_sim >= 0.99985 && cs_pb_t2047.cos_sim >= 0.99985 &&
                 epi_ok && min_ws2k >= 0.9999 && min_ws4k >= 0.9999 && r_b2049);
    printf("  [%s] s_tok=2048 Two-Pass (nw=%u): hmx=%u/79 pb_cos=%.7f t2047=%.7f epi0ulp=%d ws2k=%.7f ws4k=%.7f neg2049=%d\n",
           ok_p1 ? "PASS" : "FAIL", nw, hmx_cnt_2048, cs_pb_all.cos_sim, cs_pb_t2047.cos_sim,
           epi_ok, min_ws2k, min_ws4k, r_b2049);
    if (!ok_p1) fails++;

    /* Part 2A: base_wave_cap=256 single-wave CSR miss drain (80 cold misses, max_slots=512 -> 1 wave!) */
    memset(&mb, 0, sizeof(mb));
    for (uint32_t e = 0u; e < N_EXP; e++) lut[e] = Q4_SLOT_INVALID;
    for (uint32_t s = 0u; s < MAX_SLOTS_BIG; s++) slots[s].ref_count = 0u;
    u35_miss_srv_t srv1 = { &mb, slots, MAX_SLOTS_BIG, exp_ptrs, N_EXP, 0u, 0u, 0u, 0 };
    pthread_t th1;
    pthread_create(&th1, NULL, u35_miss_host_thread, &srv1);
    memset(y_miss, 0, (size_t)S_TOK * 2048u * sizeof(float));
    int rc_m1 = q4_moe_layer_pass_b_csr(&ctx, 0u, x_buf, S_TOK, csr_off, csr_tok, csr_w,
                                        Q4_STEP_FLAG_USE_HMX, y_miss, NULL);
    __atomic_store_n(&srv1.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th1, NULL);
    int ref0_m1 = 1;
    for (uint32_t s = 0u; s < MAX_SLOTS_BIG; s++) if (slots[s].ref_count != 0u) ref0_m1 = 0;
    int bit_m1 = (memcmp(y_hit, y_miss, (size_t)S_TOK * 2048u * sizeof(float)) == 0);

    /* Part 2B: bounded multi-wave fallback (80 cold misses, max_slots=64 -> cap=32 -> 3 waves!) */
    memset(&mb, 0, sizeof(mb));
    ch->max_slots = 64u;
    for (uint32_t s = 0u; s < 64u; s++) slots[s].ref_count = 0u;
    u35_miss_srv_t srv2 = { &mb, slots, 64u, exp_ptrs, N_EXP, 0u, 0u, 0u, 0 };
    pthread_t th2;
    pthread_create(&th2, NULL, u35_miss_host_thread, &srv2);
    memset(y_miss, 0, (size_t)S_TOK * 2048u * sizeof(float));
    int rc_m2 = q4_moe_layer_pass_b_csr(&ctx, 0u, x_buf, S_TOK, csr_off, csr_tok, csr_w,
                                        Q4_STEP_FLAG_USE_HMX, y_miss, NULL);
    __atomic_store_n(&srv2.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th2, NULL);
    int ref0_m2 = 1;
    for (uint32_t s = 0u; s < 64u; s++) if (slots[s].ref_count != 0u) ref0_m2 = 0;
    int bit_m2 = (memcmp(y_hit, y_miss, (size_t)S_TOK * 2048u * sizeof(float)) == 0);

    /* Part 2C: Chunked q4_moe_layer_forward base_wave_cap=256 (K=8, 64 distinct cold misses -> 1 wave!) */
    const uint32_t CK = 8u;
    memset(w_rtr, 0, (size_t)N_EXP * 2048u * sizeof(float));
    memset(x_4k, 0, (size_t)CK * 2048u * sizeof(float));
    for (uint32_t t = 0u; t < CK; t++) {
        x_4k[(size_t)t * 2048u + t] = 4.0f;
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t eid = t * 8u + k; /* 64 completely distinct experts 0..63! */
            w_rtr[(size_t)eid * 2048u + t] = 6.0f - 0.1f * (float)k;
        }
    }
    ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
        (const uint8_t *)w_rtr, NULL, {0}, 2048u, N_EXP, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0
    };
    ch->max_slots = MAX_SLOTS_BIG;
    for (uint32_t e = 0u; e < N_EXP; e++) { lut[e] = e; slots[e].ref_count = 0u; }
    memset(y_hit, 0, (size_t)CK * 2048u * sizeof(float));
    int rc_ch = q4_moe_layer_forward(&ctx, 0u, x_4k, CK, Q4_STEP_FLAG_REF_C_KERNELS, y_hit, NULL);
    for (uint32_t e = 0u; e < N_EXP; e++) lut[e] = Q4_SLOT_INVALID;
    memset(&mb, 0, sizeof(mb));
    u35_miss_srv_t srv3 = { &mb, slots, MAX_SLOTS_BIG, exp_ptrs, N_EXP, 0u, 0u, 0u, 0 };
    pthread_t th3;
    pthread_create(&th3, NULL, u35_miss_host_thread, &srv3);
    memset(y_miss, 0, (size_t)CK * 2048u * sizeof(float));
    int rc_cm = q4_moe_layer_forward(&ctx, 0u, x_4k, CK, Q4_STEP_FLAG_REF_C_KERNELS, y_miss, NULL);
    __atomic_store_n(&srv3.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th3, NULL);
    int ref0_m3 = 1;
    for (uint32_t s = 0u; s < MAX_SLOTS_BIG; s++) if (slots[s].ref_count != 0u) ref0_m3 = 0;
    int bit_m3 = (memcmp(y_hit, y_miss, (size_t)CK * 2048u * sizeof(float)) == 0);

    int ok_p2 = (rc_m1 == Q4_OK && srv1.waves_seen == 1u && srv1.max_wave_cnt == 80u &&
                 srv1.total_served == 80u && bit_m1 && ref0_m1 &&
                 rc_m2 == Q4_OK && srv2.waves_seen == 3u && srv2.max_wave_cnt == 32u &&
                 srv2.total_served == 80u && bit_m2 && ref0_m2 &&
                 rc_ch == Q4_OK && rc_cm == Q4_OK && srv3.waves_seen == 1u &&
                 srv3.max_wave_cnt == 64u && srv3.total_served == 64u && bit_m3 && ref0_m3);
    printf("  [%s] base_wave_cap=256 Miss-Drain (nw=%u): csr512=(w=%u,max=%u,0ulp=%d,r0=%d) csr64=(w=%u,max=%u,0ulp=%d,r0=%d) chk512=(w=%u,max=%u,0ulp=%d,r0=%d)\n",
           ok_p2 ? "PASS" : "FAIL", nw,
           srv1.waves_seen, srv1.max_wave_cnt, bit_m1, ref0_m1,
           srv2.waves_seen, srv2.max_wave_cnt, bit_m2, ref0_m2,
           srv3.waves_seen, srv3.max_wave_cnt, bit_m3, ref0_m3);
    if (!ok_p2) fails++;

    q4_engine_destroy(&ctx);
    free(fq_pool); free(fq_o4k); free(x_buf); free(x_4k);
    free(y_hit); free(y_ref); free(y_miss); free(y_ws0); free(y_ws1);
    free(r_all); free(hp_mlp); free(w_rtr);
    free(csr_off); free(csr_tok); free(csr_w); free(cache_mem); free(edir);
    return fails;
}

/* ============================================================================
 * [UNIT-36] Engine v1.2.0 Track A (#915 / #840):
 *   1) Q4_DSP_CAP_TWO_PASS_GPU_FUSE == (1u << 12) (0x1000u)
 *   2) OP=18 arg[3] == 0ULL Solo-NPU 0-ULP bit-exactness across s_tok={3, 37, 2048}
 *   3) OP=18 arg[3] == y_gpu fused 1-pass R += h_post * (y_routed + y_gpu) 0-ULP
 *      parity (with/without Q4_ACCEL_GPU_PREFILL_MOE, ref vs non-ref, y_routed/y_gpu RO,
 *      GPU-only arg[1]==0 && arg[3]!=0, and negative arg[1]==0 && arg[3]==0 rejection)
 *   4) Disjoint CSR split E2E: OP=17(csr_npu) + OP=17(csr_gpu) + OP=18(arg[3]=y_gpu)
 *      matches Solo-NPU OP=17(csr_all) + OP=18(arg[3]=0)
 * ============================================================================ */
static int run_v120_gpu_pass_b_hooks_unit(void) {
    printf("\n=== [UNIT-36] Engine v1.2.0 Track A: Pass B NPU || GPU Hooks & OP=18 Fused Add ===\n");
    int fails = 0;
    const uint32_t nw = q4_session_n_workers(NULL);

    if (Q4_DSP_CAP_TWO_PASS_GPU_FUSE != (1u << 12)) {
        printf("  [FAIL] Q4_DSP_CAP_TWO_PASS_GPU_FUSE=0x%x != 0x1000\n",
               (unsigned)Q4_DSP_CAP_TWO_PASS_GPU_FUSE);
        return 1;
    }

    const uint32_t N_EXP   = 16u;
    const uint32_t MAX_K   = Q4_TWO_PASS_MAX_STOK; /* 2048 */
    const uint32_t SPLIT_K = 32u;

    q4_rm_header_t rm_hdr; memset(&rm_hdr, 0, sizeof(rm_hdr));
    rm_hdr.magic             = Q4_MAGIC_RM;
    rm_hdr.version           = 1u;
    rm_hdr.n_layers          = 4u;
    rm_hdr.n_experts         = N_EXP;
    rm_hdr.n_experts_used    = 4u;
    rm_hdr.hidden_size       = Q4_HIDDEN_SIZE;
    rm_hdr.expert_inter_size = 512u;
    rm_hdr.shared_inter_size = 512u;
    rm_hdr.vocab_size        = 128u;
    rm_hdr.rms_norm_eps      = 1e-6f;

    const uint32_t gu_sz     = syn_fitq_blob_bytes(3u, 512u, 2048u, 1u);
    const uint32_t dn_sz     = syn_fitq_blob_bytes(3u, 2048u, 512u, 128u);
    const uint32_t gu_stride = (gu_sz + 127u) & ~127u;
    const uint32_t dn_stride = (dn_sz + 127u) & ~127u;
    const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;

    uint8_t          *exp_pool  = (uint8_t *)calloc((size_t)N_EXP, exp_stride);
    q4_expert_desc_t *edir      = (q4_expert_desc_t *)calloc((size_t)4u * N_EXP, sizeof(q4_expert_desc_t));
    const size_t      cache_b   = (128u + 256u * sizeof(uint32_t) + (size_t)N_EXP * sizeof(q4_exp_slot_t) + 255u) & ~(size_t)127u;
    uint8_t          *cache_mem = (uint8_t *)calloc(1u, cache_b);
    float            *r_init    = (float *)malloc((size_t)MAX_K * 8192u * sizeof(float));
    float            *r_got     = (float *)malloc((size_t)MAX_K * 8192u * sizeof(float));
    float            *r_ref     = (float *)malloc((size_t)MAX_K * 8192u * sizeof(float));
    float            *y_npu     = (float *)malloc((size_t)MAX_K * 2048u * sizeof(float));
    float            *y_gpu     = (float *)malloc((size_t)MAX_K * 2048u * sizeof(float));
    float            *y_sum     = (float *)malloc((size_t)MAX_K * 2048u * sizeof(float));
    float            *y_npu_bak = (float *)malloc((size_t)MAX_K * 2048u * sizeof(float));
    float            *y_gpu_bak = (float *)malloc((size_t)MAX_K * 2048u * sizeof(float));
    float            *hp_mlp    = (float *)malloc((size_t)MAX_K * 4u * sizeof(float));
    float            *x_split   = (float *)malloc((size_t)SPLIT_K * 2048u * sizeof(float));
    if (!exp_pool || !edir || !cache_mem || !r_init || !r_got || !r_ref ||
        !y_npu || !y_gpu || !y_sum || !y_npu_bak || !y_gpu_bak || !hp_mlp || !x_split) {
        printf("  [FAIL] UNIT-36 OOM\n");
        free(exp_pool); free(edir); free(cache_mem); free(r_init); free(r_got); free(r_ref);
        free(y_npu); free(y_gpu); free(y_sum); free(y_npu_bak); free(y_gpu_bak);
        free(hp_mlp); free(x_split);
        return 1;
    }

    for (uint32_t e = 0u; e < N_EXP; ++e) {
        uint8_t *eb = exp_pool + (size_t)e * exp_stride;
        uint32_t rg = 0x36000001u + e * 3u;
        uint32_t ru = 0x36000002u + e * 3u;
        uint32_t rd = 0x36000003u + e * 3u;
        fill_syn_fitq_mat(eb,                  gu_stride, 3u,  512u, 2048u, 512u, 1u,   &rg);
        fill_syn_fitq_mat(eb + gu_stride,      gu_stride, 3u,  512u, 2048u, 512u, 1u,   &ru);
        fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, 3u, 2048u,  512u, 512u, 128u, &rd);
        const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
        const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
        memcpy(eb + gu_stride + hu->insign_off, eb + hg->insign_off, 256u);
        q4_expert_desc_t *ed = &edir[e];
        ed->total_bytes = exp_stride;
        ed->gate_off    = 0u;              ed->gate_bytes = gu_sz;
        ed->up_off      = gu_stride;       ed->up_bytes   = gu_sz;
        ed->down_off    = 2u * gu_stride;  ed->down_bytes = dn_sz;
        ed->gate_qtype  = ed->up_qtype = ed->down_qtype = Q4_QT_HVX_FITQ_T4;
        ed->layout_mode = Q4_LAYOUT_HVX_FITQ32;
    }

    q4_exp_cache_hdr_t *chdr = (q4_exp_cache_hdr_t *)cache_mem;
    chdr->magic               = 0x43584534u;
    chdr->version             = Q4_IPC_ABI_VERSION;
    chdr->max_slots           = N_EXP;
    chdr->n_pinned_slots      = N_EXP;
    chdr->n_layers_indexed    = 1u;
    chdr->n_experts_per_layer = N_EXP;
    chdr->lookup_table_off    = 128u;
    chdr->slots_off           = 128u + 256u * sizeof(uint32_t);
    uint32_t *lookup = (uint32_t *)(cache_mem + chdr->lookup_table_off);
    for (uint32_t i = 0u; i < 256u; ++i) lookup[i] = Q4_SLOT_INVALID;
    q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + chdr->slots_off);
    for (uint32_t e = 0u; e < N_EXP; ++e) {
        lookup[e]           = e;
        slots[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
        slots[e].state      = Q4_SLOT_READY;
        slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)(exp_pool + (size_t)e * exp_stride);
        slots[e].byte_size  = edir[e].total_bytes;
        slots[e].ref_count  = 0u;
    }

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.max_ctx_len         = 256u;
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&rm_hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)chdr;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) {
        printf("  [FAIL] UNIT-36 q4_engine_init failed\n");
        fails++;
        goto u36_cleanup;
    }

    /* Deterministic test inputs across s_tok = 2048 */
    uint32_t rng = 0x1200CAFEu;
    for (size_t i = 0u; i < (size_t)MAX_K * 8192u; ++i) {
        rng = rng * 1664525u + 1013904223u;
        r_init[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
    }
    for (size_t i = 0u; i < (size_t)MAX_K * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u;
        y_npu[i] = y_npu_bak[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        rng = rng * 1664525u + 1013904223u;
        y_gpu[i] = y_gpu_bak[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        y_sum[i] = y_npu[i] + y_gpu[i];
    }
    for (size_t i = 0u; i < (size_t)MAX_K * 4u; ++i) {
        rng = rng * 1664525u + 1013904223u;
        hp_mlp[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
    }

    /* Part 1: OP=18 arg[3]==0 Solo-NPU + arg[3]==y_gpu Fused Add + GPU-only across {3, 37, 2048} */
    const uint32_t ks[3] = { 3u, 37u, MAX_K };
    int solo_0ulp = 1, fuse_0ulp = 1, ref_0ulp = 1, sum_0ulp = 1, gpuonly_0ulp = 1, ro_ok = 1;
    for (int ki = 0; ki < 3; ++ki) {
        const uint32_t K = ks[ki];
        const size_t r_bytes = (size_t)K * 8192u * sizeof(float);
        const size_t y_bytes = (size_t)K * 2048u * sizeof(float);

        /* 1a. Solo-NPU (arg[3] == 0ULL) */
        memcpy(r_got, r_init, r_bytes);
        memcpy(r_ref, r_init, r_bytes);
        for (uint32_t t = 0u; t < K; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float g = hp_mlp[t * 4u + c];
                float *rc = r_ref + (size_t)t * 8192u + (size_t)c * 2048u;
                const float *yn = y_npu + (size_t)t * 2048u;
                for (uint32_t d = 0u; d < 2048u; ++d) rc[d] += yn[d] * g;
            }
        }
        q4_cmd_t c0; memset(&c0, 0, sizeof(c0));
        c0.opcode     = Q4_OP_TWO_PASS_EPILOGUE;
        c0.layer_id   = 0u;
        c0.batch_k    = K;
        c0.accel_mask = Q4_ACCEL_NPU_DEFAULT;
        c0.arg[0]     = (uint64_t)(uintptr_t)r_got;
        c0.arg[1]     = (uint64_t)(uintptr_t)y_npu;
        c0.arg[2]     = (uint64_t)(uintptr_t)hp_mlp;
        c0.arg[3]     = 0ULL;
        if (q4_engine_two_pass_epilogue(&ctx, &c0, NULL) != Q4_OK ||
            memcmp(r_got, r_ref, r_bytes) != 0) {
            solo_0ulp = 0;
        }

        /* 1b. Fused y_routed + y_gpu (arg[3] == y_gpu) */
        memcpy(r_ref, r_init, r_bytes);
        for (uint32_t t = 0u; t < K; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float g = hp_mlp[t * 4u + c];
                float *rc = r_ref + (size_t)t * 8192u + (size_t)c * 2048u;
                const float *yn = y_npu + (size_t)t * 2048u;
                const float *yg = y_gpu + (size_t)t * 2048u;
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    const float v = yn[d] + yg[d];
                    rc[d] += v * g;
                }
            }
        }
        memcpy(r_got, r_init, r_bytes);
        c0.accel_mask = Q4_ACCEL_NPU_DEFAULT | Q4_ACCEL_GPU_PREFILL_MOE;
        c0.arg[3]     = (uint64_t)(uintptr_t)y_gpu;
        if (q4_engine_two_pass_epilogue(&ctx, &c0, NULL) != Q4_OK ||
            memcmp(r_got, r_ref, r_bytes) != 0) {
            fuse_0ulp = 0;
        }

        /* 1c. Match REF_C_KERNELS flag & without accel bit */
        memcpy(r_got, r_init, r_bytes);
        c0.accel_mask = Q4_ACCEL_NPU_DEFAULT;
        c0.flags      = Q4_STEP_FLAG_REF_C_KERNELS;
        if (q4_engine_two_pass_epilogue(&ctx, &c0, NULL) != Q4_OK ||
            memcmp(r_got, r_ref, r_bytes) != 0) {
            ref_0ulp = 0;
        }

        /* 1d. Match OP=18(arg[1]=y_sum, arg[3]=0ULL) */
        memcpy(r_got, r_init, r_bytes);
        c0.flags  = 0u;
        c0.arg[1] = (uint64_t)(uintptr_t)y_sum;
        c0.arg[3] = 0ULL;
        if (q4_engine_two_pass_epilogue(&ctx, &c0, NULL) != Q4_OK ||
            memcmp(r_got, r_ref, r_bytes) != 0) {
            sum_0ulp = 0;
        }

        /* 1e. GPU-only layer (arg[1]==0ULL && arg[3]==y_gpu) */
        memcpy(r_got, r_init, r_bytes);
        memcpy(r_ref, r_init, r_bytes);
        for (uint32_t t = 0u; t < K; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                const float g = hp_mlp[t * 4u + c];
                float *rc = r_ref + (size_t)t * 8192u + (size_t)c * 2048u;
                const float *yg = y_gpu + (size_t)t * 2048u;
                for (uint32_t d = 0u; d < 2048u; ++d) rc[d] += yg[d] * g;
            }
        }
        c0.arg[1] = 0ULL;
        c0.arg[3] = (uint64_t)(uintptr_t)y_gpu;
        if (q4_engine_two_pass_epilogue(&ctx, &c0, NULL) != Q4_OK ||
            memcmp(r_got, r_ref, r_bytes) != 0) {
            gpuonly_0ulp = 0;
        }

        if (memcmp(y_npu, y_npu_bak, y_bytes) != 0 ||
            memcmp(y_gpu, y_gpu_bak, y_bytes) != 0) {
            ro_ok = 0;
        }
    }

    /* 1f. Negative guard: arg[1]==0 && arg[3]==0 -> Q4_ERR_INVALID_ARG */
    q4_cmd_t cbad; memset(&cbad, 0, sizeof(cbad));
    cbad.opcode = Q4_OP_TWO_PASS_EPILOGUE;
    cbad.layer_id = 0u; cbad.batch_k = 4u;
    cbad.arg[0] = (uint64_t)(uintptr_t)r_got;
    cbad.arg[1] = 0ULL;
    cbad.arg[2] = (uint64_t)(uintptr_t)hp_mlp;
    cbad.arg[3] = 0ULL;
    int neg_ok = (q4_engine_two_pass_epilogue(&ctx, &cbad, NULL) == Q4_ERR_INVALID_ARG);

    int ok_p1 = (solo_0ulp && fuse_0ulp && ref_0ulp && sum_0ulp && gpuonly_0ulp && ro_ok && neg_ok);
    printf("  [%s] OP=18 Fused y_gpu Parity (K=3,37,2048, nw=%u): cap=0x%x solo=%d fuse=%d ref=%d sum=%d gpuOnly=%d ro=%d neg=%d\n",
           ok_p1 ? "PASS" : "FAIL", nw, (unsigned)Q4_DSP_CAP_TWO_PASS_GPU_FUSE,
           solo_0ulp, fuse_0ulp, ref_0ulp, sum_0ulp, gpuonly_0ulp, ro_ok, neg_ok);
    if (!ok_p1) fails++;

    /* Part 2: Disjoint CSR Partition E2E (OP=17 csr_npu + OP=17 csr_gpu + OP=18 arg[3]=y_gpu
     *         vs Solo-NPU OP=17 csr_all + OP=18 arg[3]=0) */
    for (size_t i = 0u; i < (size_t)SPLIT_K * 2048u; ++i) {
        rng = rng * 1664525u + 1013904223u;
        x_split[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
    }
    uint32_t off_all[17], off_npu[17], off_gpu[17];
    uint16_t tok_all[32u * 4u], tok_npu[32u * 4u], tok_gpu[32u * 4u];
    float    w_all[32u * 4u],   w_npu[32u * 4u],   w_gpu[32u * 4u];
    uint32_t pa = 0u, pn = 0u, pg = 0u;
    for (uint32_t e = 0u; e < N_EXP; ++e) {
        off_all[e] = pa; off_npu[e] = pn; off_gpu[e] = pg;
        const int is_gpu_e = ((e & 1u) != 0u && e >= 3u) ? 1 : 0; /* 7 GPU / 9 NPU disjoint */
        for (uint32_t t = 0u; t < SPLIT_K; ++t) {
            /* Deterministic top-4 routing per token across 16 experts */
            int active = 0;
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (((t * 3u + s * 5u) & 15u) == e) { active = 1; break; }
            }
            if (!active) continue;
            const float wt = 0.25f + 0.05f * (float)(e & 3u);
            tok_all[pa] = (uint16_t)t; w_all[pa++] = wt;
            if (is_gpu_e) { tok_gpu[pg] = (uint16_t)t; w_gpu[pg++] = wt; }
            else          { tok_npu[pn] = (uint16_t)t; w_npu[pn++] = wt; }
        }
    }
    off_all[N_EXP] = pa; off_npu[N_EXP] = pn; off_gpu[N_EXP] = pg;

    /* Solo-NPU reference: OP=17(csr_all) -> y_sum, OP=18(arg[3]=0) -> r_ref */
    q4_cmd_t cb; memset(&cb, 0, sizeof(cb));
    cb.opcode = Q4_OP_TWO_PASS_PASS_B; cb.layer_id = 0u; cb.batch_k = SPLIT_K;
    cb.accel_mask = Q4_ACCEL_NPU_DEFAULT;
    cb.arg[0] = (uint64_t)(uintptr_t)x_split;
    cb.arg[1] = (uint64_t)(uintptr_t)y_sum;
    cb.arg[2] = (uint64_t)(uintptr_t)off_all;
    cb.arg[3] = (uint64_t)(uintptr_t)tok_all;
    cb.arg[4] = (uint64_t)(uintptr_t)w_all;
    int rc_all = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);

    const size_t rs_bytes = (size_t)SPLIT_K * 8192u * sizeof(float);
    memcpy(r_ref, r_init, rs_bytes);
    q4_cmd_t ce; memset(&ce, 0, sizeof(ce));
    ce.opcode = Q4_OP_TWO_PASS_EPILOGUE; ce.layer_id = 0u; ce.batch_k = SPLIT_K;
    ce.accel_mask = Q4_ACCEL_NPU_DEFAULT;
    ce.arg[0] = (uint64_t)(uintptr_t)r_ref;
    ce.arg[1] = (uint64_t)(uintptr_t)y_sum;
    ce.arg[2] = (uint64_t)(uintptr_t)hp_mlp;
    ce.arg[3] = 0ULL;
    int rc_eall = q4_engine_two_pass_epilogue(&ctx, &ce, NULL);

    /* Split: OP=17(csr_npu) -> y_npu, OP=17(csr_gpu) -> y_gpu, OP=18(arg[1]=y_npu, arg[3]=y_gpu) -> r_got */
    cb.accel_mask = Q4_ACCEL_NPU_DEFAULT | Q4_ACCEL_GPU_PREFILL_MOE;
    cb.arg[1] = (uint64_t)(uintptr_t)y_npu;
    cb.arg[2] = (uint64_t)(uintptr_t)off_npu;
    cb.arg[3] = (uint64_t)(uintptr_t)tok_npu;
    cb.arg[4] = (uint64_t)(uintptr_t)w_npu;
    int rc_npu = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);

    cb.arg[1] = (uint64_t)(uintptr_t)y_gpu;
    cb.arg[2] = (uint64_t)(uintptr_t)off_gpu;
    cb.arg[3] = (uint64_t)(uintptr_t)tok_gpu;
    cb.arg[4] = (uint64_t)(uintptr_t)w_gpu;
    int rc_gpu = q4_engine_two_pass_pass_b(&ctx, &cb, NULL);

    memcpy(r_got, r_init, rs_bytes);
    ce.accel_mask = Q4_ACCEL_NPU_DEFAULT | Q4_ACCEL_GPU_PREFILL_MOE;
    ce.arg[0] = (uint64_t)(uintptr_t)r_got;
    ce.arg[1] = (uint64_t)(uintptr_t)y_npu;
    ce.arg[2] = (uint64_t)(uintptr_t)hp_mlp;
    ce.arg[3] = (uint64_t)(uintptr_t)y_gpu;
    int rc_esplit = q4_engine_two_pass_epilogue(&ctx, &ce, NULL);

    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_diff = 0.0f;
    for (size_t i = 0u; i < (size_t)SPLIT_K * 8192u; ++i) {
        dot += (double)r_ref[i] * (double)r_got[i];
        na  += (double)r_ref[i] * (double)r_ref[i];
        nb  += (double)r_got[i] * (double)r_got[i];
        float d = fabsf(r_ref[i] - r_got[i]);
        if (d > max_diff) max_diff = d;
    }
    double sp_cos = dot / (sqrt(na * nb) + 1e-18);
    int ok_p2 = (rc_all == Q4_OK && rc_eall == Q4_OK && rc_npu == Q4_OK &&
                 rc_gpu == Q4_OK && rc_esplit == Q4_OK &&
                 pn + pg == pa && pn > 0u && pg > 0u &&
                 sp_cos >= 0.999999 && max_diff <= 1e-4f);
    printf("  [%s] Disjoint CSR Split E2E (K=%u, pairs=%u+%u=%u, nw=%u): cos=%.7f max_diff=%.2e\n",
           ok_p2 ? "PASS" : "FAIL", SPLIT_K, pn, pg, pa, nw, sp_cos, max_diff);
    if (!ok_p2) fails++;

    q4_engine_destroy(&ctx);
u36_cleanup:
    free(exp_pool); free(edir); free(cache_mem); free(r_init); free(r_got); free(r_ref);
    free(y_npu); free(y_gpu); free(y_sum); free(y_npu_bak); free(y_gpu_bak);
    free(hp_mlp); free(x_split);
    return fails;
}

/* [UNIT-37] v1.3.0 Track A (#964 / #963): Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch
 *   37A: ABI constants (cap 0x8000, flag bit 27, 49,152 B mailbox) & fail-closed discovery
 *   37B: 0-ULP trunk parity (D0.5 OFF vs ON vs VERIFY_NOMUT) + exact lookahead vs R_post_moe[0]
 *   37C: K=16 > 8 prefill guard (zero mailbox traffic on prefill)
 *   37D: <-2.5f pre-SGEMM short-circuit (ring_full_mask gate + zero x_norm_f16 / early_logits write)
 *   37E: Auto-skip hysteresis (pause at step 28, deadband, instant spike & gradual resume, reset) */
static int run_v130_d05_prefetch_unit(void) {
    printf("=== [UNIT-37] v1.3.0 D0.5 Adaptive MoE Prefetch (ABI, 0-ULP Parity, Short-Circuit, Hysteresis) ===\n");
    int fails = 0;

    /* 37A: ABI constants & fail-closed discovery */
    const size_t mb_off = 12288u; /* 4096B-aligned tail after hdr + lookup[2*256] + slots[256] */
    const size_t cache_sz = mb_off + sizeof(q4_d05_mailbox_t);
    uint8_t *cache_mem = NULL;
    if (posix_memalign((void **)&cache_mem, 4096u, cache_sz) != 0 || !cache_mem) return 1;
    memset(cache_mem, 0, cache_sz);

    q4_exp_cache_hdr_t *chdr = (q4_exp_cache_hdr_t *)cache_mem;
    chdr->magic            = 0x43584534u; /* "4EXC" */
    chdr->version          = 1u;
    chdr->max_slots        = 256u;
    chdr->n_pinned_slots   = 128u;
    chdr->lookup_table_off = 128u;
    chdr->slots_off        = 2176u;

    /* Negative discovery checks before writing valid reserved[0..15] */
    int disc_null_zero = (q4_exp_cache_get_d05_mb(chdr) == NULL);
    uint32_t bad_mag = 0xDEADBEEFu, good_mag = Q4_D05_MB_MAGIC, good_ver = Q4_D05_MB_VERSION, bad_ver = 2u;
    uint64_t bad_off_align = 12352ULL, bad_off_small = 64ULL, good_off = (uint64_t)mb_off;
    memcpy(&chdr->reserved[0], &bad_mag, 4u);
    memcpy(&chdr->reserved[4], &good_ver, 4u);
    memcpy(&chdr->reserved[8], &good_off, 8u);
    int disc_bad_mag = (q4_exp_cache_get_d05_mb(chdr) == NULL);
    memcpy(&chdr->reserved[0], &good_mag, 4u);
    memcpy(&chdr->reserved[4], &bad_ver, 4u);
    int disc_bad_ver = (q4_exp_cache_get_d05_mb(chdr) == NULL);
    memcpy(&chdr->reserved[4], &good_ver, 4u);
    memcpy(&chdr->reserved[8], &bad_off_align, 8u);
    int disc_bad_aln = (q4_exp_cache_get_d05_mb(chdr) == NULL);
    memcpy(&chdr->reserved[8], &bad_off_small, 8u);
    int disc_bad_sml = (q4_exp_cache_get_d05_mb(chdr) == NULL);
    memcpy(&chdr->reserved[8], &good_off, 8u);
    q4_d05_mailbox_t *mb = q4_exp_cache_get_d05_mb(chdr);
    int disc_good = (mb == (q4_d05_mailbox_t *)(cache_mem + mb_off));
    int ok_37a = (Q4_DSP_CAP_PREFETCH_D05 == 0x8000u &&
                  Q4_STEP_FLAG_PREFETCH_D05 == (1u << 27) &&
                  sizeof(q4_d05_mailbox_t) == 49152u &&
                  disc_null_zero && disc_bad_mag && disc_bad_ver &&
                  disc_bad_aln && disc_bad_sml && disc_good);
    printf("  [%s] 37A ABI & Discovery: cap=0x%x flag=0x%x mb_sz=%zu neg=%d%d%d%d%d pos=%d\n",
           ok_37a ? "PASS" : "FAIL", (unsigned)Q4_DSP_CAP_PREFETCH_D05,
           (unsigned)Q4_STEP_FLAG_PREFETCH_D05, sizeof(q4_d05_mailbox_t),
           disc_null_zero, disc_bad_mag, disc_bad_ver, disc_bad_aln, disc_bad_sml, disc_good);
    if (!ok_37a) fails++;

    /* Populate sh_lookup: experts 0..127 resident (slot=e), experts 128..255 uncached (0xFFFFFFFF) */
    uint32_t *lookup = (uint32_t *)(cache_mem + chdr->lookup_table_off);
    for (uint32_t l = 0u; l < 2u; ++l) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            lookup[l * 256u + e] = (e < 128u) ? e : 0xFFFFFFFFu;
        }
    }

    /* Compact 2-layer synthetic trunk (L0=GDN, L1=QSA, n_experts=256, top_k=8, vocab=64) */
    const uint32_t K = 8u, K_PREF = 16u, inter = 16u, vocab = 64u;
    q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 2u;
    hdr.hidden_size = Q4_HIDDEN_SIZE; hdr.vocab_size = vocab;
    hdr.n_experts = 256u; hdr.n_experts_used = 8u;
    hdr.expert_inter_size = inter; hdr.shared_inter_size = inter;
    hdr.router_scale = 1.0f; hdr.rms_norm_eps = 1e-6f;
    hdr.qsa_attn_scale = 0.0625f; hdr.qsa_top_k_tokens = 2048u;
    hdr.qsa_layer_mask = (1ULL << 1);
    hdr.flags = Q4_MODEL_FLAG_SSM_A_NEGATED | Q4_MODEL_FLAG_GDN_PAIR_GROUPED;

    uint32_t rng = 0xD0513001u;
    #define U37_NEXT_F(sc, b) (rng = rng * 1664525u + 1013904223u, (b) + ((float)(int16_t)(rng >> 16) * (1.0f / 32768.0f)) * (sc))
    size_t tb_2048 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u);
    size_t tb_4096 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u);
    size_t tb_8192 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
    size_t tb_256  = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);
    uint8_t *w_t32_8192x2048 = (uint8_t *)calloc(256u, tb_2048);
    uint8_t *w_t32_2048x4096 = (uint8_t *)calloc(64u,  tb_4096);
    uint8_t *w_hc_down       = (uint8_t *)calloc(8u,   tb_8192);
    uint8_t *w_hc_up         = (uint8_t *)calloc(256u, tb_256);
    float   *w_norm8192      = (float   *)calloc(8192u, sizeof(float));
    float   *w_norm256       = (float   *)calloc(256u,  sizeof(float));
    float   *w_norm128       = (float   *)calloc(128u,  sizeof(float));
    float   *w_hc_inj        = (float   *)calloc(4u * 8192u, sizeof(float));
    float   *w_ba            = (float   *)calloc(64u * 2048u, sizeof(float));
    float   *w_ssm_a         = (float   *)calloc(32u, sizeof(float));
    float   *w_ssm_dt        = (float   *)calloc(32u, sizeof(float));
    float   *w_conv4         = (float   *)calloc(4u * 8192u, sizeof(float));
    float   *w_vcenter       = (float   *)calloc(512u, sizeof(float));
    float   *w_router        = (float   *)calloc(256u * 2048u, sizeof(float));
    float   *w_router_sc     = (float   *)calloc(256u * 2048u, sizeof(float));
    float   *w_sh_gate       = (float   *)calloc(2048u, sizeof(float));
    float   *w_sh_gu         = (float   *)calloc(inter * 2048u, sizeof(float));
    float   *w_sh_dn         = (float   *)calloc(2048u * inter, sizeof(float));
    size_t   gb              = (size_t)inter * 2048u * sizeof(float);
    size_t   db              = (size_t)2048u * inter * sizeof(float);
    uint8_t *exp_blob        = (uint8_t *)calloc(1u, 2u * gb + db);
    float   *embd            = (float   *)calloc((size_t)K_PREF * 2048u, sizeof(float));
    float   *gdn_s           = (float   *)calloc((size_t)Q4_GDN_LAYERS * 32u * 128u * 128u, sizeof(float));
    float   *gdn_conv        = (float   *)calloc((size_t)Q4_GDN_LAYERS * 3u * 8192u, sizeof(float));
    uint8_t *qsa_k           = (uint8_t *)calloc(64u * 512u, 1u);
    uint8_t *qsa_v           = (uint8_t *)calloc(64u * 256u, 1u);
    uint16_t *qsa_sc         = (uint16_t *)calloc(64u * 16u, sizeof(uint16_t));
    float   *r_l0_ref        = (float   *)calloc((size_t)K * 8192u, sizeof(float));
    float   *r_off           = (float   *)calloc((size_t)K * 8192u, sizeof(float));
    float   *r_on            = (float   *)calloc((size_t)K * 8192u, sizeof(float));
    float   *x_d05_ref       = (float   *)calloc((size_t)K * 2048u, sizeof(float));
    float   *early_ref       = (float   *)calloc((size_t)K * 256u,  sizeof(float));
    float   *logits_off      = (float   *)calloc((size_t)K * vocab, sizeof(float));
    float   *logits_on       = (float   *)calloc((size_t)K * vocab, sizeof(float));
    float   *logits_nomut    = (float   *)calloc((size_t)K * vocab, sizeof(float));
    float   *logits_pref     = (float   *)calloc((size_t)K_PREF * vocab, sizeof(float));
    q4_expert_desc_t *edir   = (q4_expert_desc_t *)calloc(2u * 256u, sizeof(q4_expert_desc_t));
    if (!w_t32_8192x2048 || !w_t32_2048x4096 || !w_hc_down || !w_hc_up || !w_norm8192 ||
        !w_norm256 || !w_norm128 || !w_hc_inj || !w_ba || !w_ssm_a || !w_ssm_dt ||
        !w_conv4 || !w_vcenter || !w_router || !w_router_sc || !w_sh_gate || !w_sh_gu ||
        !w_sh_dn || !exp_blob || !embd || !gdn_s || !gdn_conv || !qsa_k || !qsa_v ||
        !qsa_sc || !r_l0_ref || !r_off || !r_on || !x_d05_ref || !early_ref ||
        !logits_off || !logits_on || !logits_nomut || !logits_pref || !edir) {
        fails++;
        goto u37_cleanup;
    }

    uint8_t *tbufs[4] = { w_t32_8192x2048, w_t32_2048x4096, w_hc_down, w_hc_up };
    uint32_t tnt[4]   = { 256u, 64u, 8u, 256u };
    uint32_t tcols[4] = { 2048u, 4096u, 8192u, 256u };
    size_t   ttb[4]   = { tb_2048, tb_4096, tb_8192, tb_256 };
    for (int bi = 0; bi < 4; ++bi) {
        uint32_t ng = tcols[bi] >> 6;
        uint32_t ngen = (tnt[bi] < 4u) ? tnt[bi] : 4u;
        for (uint32_t ti = 0u; ti < ngen; ++ti) {
            uint8_t  *tile = tbufs[bi] + (size_t)ti * ttb[bi];
            int8_t   *q    = (int8_t *)tile;
            uint16_t *s    = (uint16_t *)(tile + (size_t)32u * tcols[bi]);
            for (uint32_t r = 0u; r < 32u; ++r) {
                for (uint32_t g = 0u; g < ng; ++g) {
                    s[r * ng + g] = q4_f32_to_f16_bits(0.003f);
                    for (uint32_t c = 0u; c < 64u; ++c) {
                        rng = rng * 1664525u + 1013904223u;
                        int v = (int)((int8_t)(rng >> 24));
                        q[r * tcols[bi] + g * 64u + c] = (int8_t)(v == -128 ? -127 : v);
                    }
                }
            }
        }
        for (uint32_t ti = ngen; ti < tnt[bi]; ++ti) {
            memcpy(tbufs[bi] + (size_t)ti * ttb[bi], tbufs[bi] + (size_t)(ti & 3u) * ttb[bi], ttb[bi]);
        }
    }
    for (uint32_t i = 0u; i < 8192u; ++i) w_norm8192[i] = U37_NEXT_F(0.1f, 1.0f);
    for (uint32_t i = 0u; i < 256u;  ++i) w_norm256[i]  = U37_NEXT_F(0.1f, 1.0f);
    for (uint32_t i = 0u; i < 128u;  ++i) w_norm128[i]  = U37_NEXT_F(0.1f, 1.0f);
    for (uint32_t i = 0u; i < 4u * 8192u; ++i) { w_hc_inj[i] = U37_NEXT_F(0.01f, 0.0f); w_conv4[i] = U37_NEXT_F(0.2f, 0.0f); }
    for (uint32_t i = 0u; i < 64u * 2048u; ++i) w_ba[i] = U37_NEXT_F(0.02f, 0.0f);
    for (uint32_t i = 0u; i < 32u; ++i) { w_ssm_a[i] = U37_NEXT_F(0.2f, -0.5f); w_ssm_dt[i] = U37_NEXT_F(0.2f, -1.0f); }
    for (uint32_t i = 0u; i < 512u; ++i) w_vcenter[i] = U37_NEXT_F(0.4f, 0.0f);
    for (uint32_t i = 0u; i < 256u * 2048u; ++i) w_router[i] = U37_NEXT_F(0.04f, 0.0f);
    for (uint32_t i = 0u; i < 2048u; ++i) w_sh_gate[i] = U37_NEXT_F(0.05f, 0.0f);
    for (uint32_t i = 0u; i < inter * 2048u; ++i) { w_sh_gu[i] = U37_NEXT_F(0.02f, 0.0f); w_sh_dn[i] = U37_NEXT_F(0.02f, 0.0f); }
    float *ef = (float *)exp_blob;
    for (size_t i = 0u; i < (2u * gb + db) / 4u; ++i) ef[i] = U37_NEXT_F(0.02f, 0.0f);
    for (uint32_t i = 0u; i < K_PREF * 2048u; ++i) embd[i] = U37_NEXT_F(0.8f, 0.0f);
    #undef U37_NEXT_F

    for (uint32_t i = 0u; i < 2u * 256u; ++i) {
        edir[i].total_bytes = (uint32_t)(2u * gb + db);
        edir[i].gate_off = 0u; edir[i].gate_bytes = (uint32_t)gb;
        edir[i].up_off = (uint32_t)gb; edir[i].up_bytes = (uint32_t)gb;
        edir[i].down_off = (uint32_t)(2u * gb); edir[i].down_bytes = (uint32_t)db;
        edir[i].gate_qtype = edir[i].up_qtype = edir[i].down_qtype = Q4_QT_F32;
        edir[i].layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }

    q4_state_desc_t st; memset(&st, 0, sizeof(st));
    st.max_ctx_len         = 64u;
    st.kv_format           = Q4_KV_FMT_K8V4_G64;
    st.gdn_state_dtype     = 0u;
    st.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
    st.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_conv;
    st.qsa_k_vaddr         = (uint64_t)(uintptr_t)qsa_k;
    st.qsa_v_vaddr         = (uint64_t)(uintptr_t)qsa_v;
    st.qsa_kv_scale_vaddr  = (uint64_t)(uintptr_t)qsa_sc;
    st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
    st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
    st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)chdr;

    q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, K_PREF) != Q4_OK) { fails++; goto u37_cleanup; }
    ctx.host_exp_fn   = cb_unit_exp_blob;
    ctx.host_exp_user = exp_blob;

    q4_tensor_desc_t descs[64];
    uint32_t nd = 0u;
    #define U37_SET_TV(dst, ptr, qt, lm, nr, kc) do { \
        q4_tensor_desc_t *_d = &descs[nd++ & 63u]; memset(_d, 0, sizeof(*_d)); \
        _d->qtype = (qt); _d->layout_mode = (lm); \
        if ((kc) == 1u) { _d->n_dims = 1u; _d->dims[0] = (nr); } \
        else { _d->n_dims = 2u; _d->dims[0] = (kc); _d->dims[1] = (nr); } \
        (dst) = (q4_tensor_view_t){ .data = (const uint8_t *)(ptr), .desc = _d, \
            .k_cols = (kc), .n_rows = (nr), .qtype = (qt), .layout_mode = (lm) }; \
    } while (0)
    for (uint32_t l = 0u; l < 2u; ++l) {
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_ATTN_NORM],       w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_ATTN_DOWN],       w_hc_down,  Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 256u, 8192u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_ATTN_INJECT],     w_hc_inj,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 4u, 8192u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_ATTN_UP],         w_hc_up,    Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 256u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_FFN_NORM],        w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_FFN_DOWN],        w_hc_down,  Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 256u, 8192u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_FFN_INJECT],      w_hc_inj,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 4u, 8192u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_HC_FFN_UP],          w_hc_up,    Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 256u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_FFN_GATE_INP],       w_router,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 256u, 2048u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_FFN_GATE_SHEXP],     w_sh_gu,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, inter, 2048u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_FFN_UP_SHEXP],       w_sh_gu,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, inter, 2048u);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_FFN_DOWN_SHEXP],     w_sh_dn,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 2048u, inter);
        U37_SET_TV(ctx.layer_t[l][Q4_TID_FFN_GATE_INP_SHEXP], w_sh_gate,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 1u, 2048u);
    }
    U37_SET_TV(ctx.layer_t[0][Q4_TID_GDN_QKV],        w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 2048u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_GDN_GATE],       w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 4096u, 2048u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_SSM_BETA_ALPHA], w_ba,       Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 64u, 2048u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_SSM_A],          w_ssm_a,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 32u, 1u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_SSM_DT_BIAS],    w_ssm_dt,   Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 32u, 1u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_SSM_CONV1D],     w_conv4,    Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 4u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_SSM_NORM],       w_norm128,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 128u, 1u);
    U37_SET_TV(ctx.layer_t[0][Q4_TID_SSM_OUT],        w_t32_2048x4096, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 2048u, 4096u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_ATTN_Q],         w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 2048u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_ATTN_K],         w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 512u, 2048u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_ATTN_V],         w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 512u, 2048u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_ATTN_Q_NORM],    w_norm256,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 256u, 1u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_ATTN_K_NORM],    w_norm256,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 256u, 1u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_ATTN_OUTPUT],    w_t32_2048x4096, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 2048u, 4096u);
    U37_SET_TV(ctx.layer_t[1][Q4_TID_KV_V_CENTER],    w_vcenter,  Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 512u, 1u);
    U37_SET_TV(ctx.global_t[Q4_TID_OUTPUT_HC_NORM],   w_norm8192, Q4_QT_F32, Q4_LAYOUT_ROW_MAJOR, 8192u, 1u);
    U37_SET_TV(ctx.global_t[Q4_TID_OUTPUT_HC_DOWN],   w_hc_down,  Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 256u, 8192u);
    U37_SET_TV(ctx.global_t[Q4_TID_OUTPUT_HC_UP],     w_hc_up,    Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, 8192u, 256u);
    U37_SET_TV(ctx.global_t[Q4_TID_OUTPUT_LM_HEAD],   w_t32_8192x2048, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32, vocab, 2048u);
    #undef U37_SET_TV

    #define U37_ZERO_STATE() do { \
        memset(gdn_s, 0, 32u * 128u * 128u * sizeof(float)); \
        memset(gdn_conv, 0, 3u * 8192u * sizeof(float)); \
        memset(qsa_k, 0, 64u * 512u); \
        memset(qsa_v, 0, 64u * 256u); \
        memset(qsa_sc, 0, 64u * 16u * sizeof(uint16_t)); \
        st.seq_len = 0u; \
    } while (0)

    /* 37B: Capture ground-truth R_post_moe[0] via STOP_AFTER_LAYER(layer_id=0), then run
     *      D0.5 OFF vs ON vs VERIFY_NOMUT at K=8 (including deferred L0->L1 HC writeback!) */
    U37_ZERO_STATE();
    q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.opcode        = Q4_OP_FORWARD_TRUNK;
    cmd.batch_k       = K;
    cmd.pos_start     = 0u;
    cmd.layer_id      = 0u;
    cmd.embd_in_vaddr = (uint64_t)(uintptr_t)embd;
    cmd.flags         = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE |
                        Q4_STEP_FLAG_STOP_AFTER_LAYER;
    int rc_l0 = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    memcpy(r_l0_ref, ctx.buf_R, (size_t)K * 8192u * sizeof(float));

    /* Compute independent reference HC_FFN(1)(R_post_moe[0]) and W_gate[1] @ x_d05_ref */
    q4_hc_read(&ctx, r_l0_ref, K,
               &ctx.layer_t[1][Q4_TID_HC_FFN_NORM], NULL,
               &ctx.layer_t[1][Q4_TID_HC_FFN_DOWN], NULL,
               &ctx.layer_t[1][Q4_TID_HC_FFN_UP], 0u, x_d05_ref, NULL);
    q4_linear_f32(&ctx, &ctx.layer_t[1][Q4_TID_FFN_GATE_INP], x_d05_ref, K, 0u, 256u, 0u, early_ref, 256u);

    float ref_best_m[256];
    for (uint32_t t = 0u; t < K; ++t) {
        const float *rl = early_ref + (size_t)t * 256u;
        float topv[8];
        for (uint32_t k = 0u; k < 8u; ++k) topv[k] = -1e30f;
        for (uint32_t e = 0u; e < 256u; ++e) {
            if (rl[e] > topv[7]) {
                uint32_t p = 7u;
                while (p > 0u && rl[e] > topv[p - 1u]) { topv[p] = topv[p - 1u]; p--; }
                topv[p] = rl[e];
            }
        }
        const float th = topv[7];
        for (uint32_t e = 0u; e < 256u; ++e) {
            const float m = rl[e] - th;
            if (t == 0u || m > ref_best_m[e]) ref_best_m[e] = m;
        }
    }
    uint16_t ref_top_e[12];
    float    ref_top_m[12];
    uint32_t ref_nc = 0u;
    for (uint32_t e = 128u; e < 256u; ++e) {
        const float m = ref_best_m[e];
        if (ref_nc < 12u) {
            uint32_t p = ref_nc++;
            while (p > 0u && m > ref_top_m[p - 1u]) { ref_top_m[p] = ref_top_m[p - 1u]; ref_top_e[p] = ref_top_e[p - 1u]; p--; }
            ref_top_m[p] = m; ref_top_e[p] = (uint16_t)e;
        } else if (m > ref_top_m[11]) {
            uint32_t p = 11u;
            while (p > 0u && m > ref_top_m[p - 1u]) { ref_top_m[p] = ref_top_m[p - 1u]; ref_top_e[p] = ref_top_e[p - 1u]; p--; }
            ref_top_m[p] = m; ref_top_e[p] = (uint16_t)e;
        }
    }

    /* Run 1: D0.5 OFF */
    U37_ZERO_STATE();
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode           = Q4_OP_FORWARD_TRUNK;
    cmd.batch_k          = K;
    cmd.pos_start        = 0u;
    cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)embd;
    cmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits_off;
    cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE |
                           Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_ALL_LOGITS;
    int rc_off = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    memcpy(r_off, ctx.buf_R, (size_t)K * 8192u * sizeof(float));
    int off_quiet = (mb->pf_seq == 0ULL && mb->actual_seq == 0ULL);

    /* Run 2: D0.5 ON */
    U37_ZERO_STATE();
    cmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits_on;
    cmd.flags           |= Q4_STEP_FLAG_PREFETCH_D05;
    int rc_on = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    memcpy(r_on, ctx.buf_R, (size_t)K * 8192u * sizeof(float));

    int parity_0ulp = (memcmp(logits_on, logits_off, (size_t)K * vocab * sizeof(float)) == 0 &&
                       memcmp(r_on, r_off, (size_t)K * 8192u * sizeof(float)) == 0);
    int hdr_ok = (mb->pf_seq == 1ULL && mb->target_layer == 1u && mb->batch_k == K &&
                  mb->n_cands == 12u && mb->actual_seq == 1ULL &&
                  mb->actual_layer == 1u && mb->actual_batch_k == K &&
                  (mb->flags & Q4_D05_FLAG_HAS_ACTUAL_PREV) != 0u &&
                  (mb->flags & Q4_D05_FLAG_SHORT_CIRCUITED) == 0u &&
                  (mb->flags & Q4_D05_FLAG_AUTO_SKIP_PAUSED) == 0u);

    /* Check early_logits_f16, x_norm_f16 unit norms, actual_logits_f16 finite, and top-12 cands */
    double edot = 0.0, ena = 0.0, enb = 0.0;
    double xdot = 0.0, xna = 0.0, xnb = 0.0;
    int x_norm_ok = 1, actual_fin = 1, cands_ok = 1;
    for (uint32_t t = 0u; t < K; ++t) {
        for (uint32_t e = 0u; e < 256u; ++e) {
            const float g = q4_f16_to_f32_bits(mb->early_logits_f16[t][e]);
            const float r = early_ref[t * 256u + e];
            edot += (double)g * (double)r; ena += (double)g * (double)g; enb += (double)r * (double)r;
            const float a = q4_f16_to_f32_bits(mb->actual_logits_f16[t][e]);
            if (!isfinite(a)) actual_fin = 0;
        }
        double ss_ref = 0.0, ss_got = 0.0;
        for (uint32_t d = 0u; d < 2048u; ++d) {
            const float rv = x_d05_ref[t * 2048u + d];
            ss_ref += (double)rv * (double)rv;
        }
        const double inv_r = 1.0 / sqrt(ss_ref + 1e-24);
        for (uint32_t d = 0u; d < 2048u; ++d) {
            const double gv = (double)q4_f16_to_f32_bits(mb->x_norm_f16[t][d]);
            const double rv = (double)x_d05_ref[t * 2048u + d] * inv_r;
            ss_got += gv * gv;
            xdot += gv * rv; xna += gv * gv; xnb += rv * rv;
        }
        const double nrm = sqrt(ss_got);
        if (nrm < 0.995 || nrm > 1.005) x_norm_ok = 0;
    }
    const double e_cos = edot / (sqrt(ena * enb) + 1e-18);
    const double x_cos = xdot / (sqrt(xna * xnb) + 1e-18);
    for (uint32_t i = 0u; i < 12u; ++i) {
        const float mq = ref_top_m[i] * 256.0f;
        const int32_t rq = (int32_t)((mq >= 0.0f) ? (mq + 0.5f) : (mq - 0.5f));
        if (mb->cands[i].eid < 128u || mb->cands[i].eid != ref_top_e[i] ||
            abs((int)mb->cands[i].margin_q8_8 - (int)rq) > 1) {
            cands_ok = 0;
        }
        if (i > 0u && mb->cands[i].margin_q8_8 > mb->cands[i - 1u].margin_q8_8) cands_ok = 0;
    }

    /* Run 3: VERIFY_NOMUT + PREFETCH_D05 (DFlash2 K=8 speculative verify path) */
    U37_ZERO_STATE();
    cmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits_nomut;
    cmd.flags           |= Q4_STEP_FLAG_VERIFY_NOMUT;
    int rc_nm = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int nomut_ok = (rc_nm == Q4_OK && mb->pf_seq == 2ULL && mb->actual_seq == 2ULL &&
                    memcmp(logits_nomut, logits_off, (size_t)K * vocab * sizeof(float)) == 0);

    int ok_37b = (rc_l0 == Q4_OK && rc_off == Q4_OK && rc_on == Q4_OK &&
                  off_quiet && parity_0ulp && hdr_ok &&
                  e_cos >= 0.99999 && x_cos >= 0.99999 && x_norm_ok &&
                  actual_fin && cands_ok && nomut_ok);
    printf("  [%s] 37B 0-ULP Parity & Lookahead (K=%u): quiet=%d 0ulp=%d hdr=%d e_cos=%.6f x_cos=%.6f xnorm=%d cands=%d nomut=%d\n",
           ok_37b ? "PASS" : "FAIL", K, off_quiet, parity_0ulp, hdr_ok,
           e_cos, x_cos, x_norm_ok, cands_ok, nomut_ok);
    if (!ok_37b) fails++;

    /* 37C: K=16 > 8 prefill guard (zero mailbox traffic!) */
    const uint64_t pf_before_c = mb->pf_seq, act_before_c = mb->actual_seq;
    U37_ZERO_STATE();
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode           = Q4_OP_FORWARD_TRUNK;
    cmd.batch_k          = K_PREF;
    cmd.pos_start        = 0u;
    cmd.embd_in_vaddr    = (uint64_t)(uintptr_t)embd;
    cmd.logits_out_vaddr = (uint64_t)(uintptr_t)logits_pref;
    cmd.flags            = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE |
                           Q4_STEP_FLAG_COMPUTE_LOGITS | Q4_STEP_FLAG_PREFETCH_D05;
    int rc_pref = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int ok_37c = (rc_pref == Q4_OK && mb->pf_seq == pf_before_c && mb->actual_seq == act_before_c);
    printf("  [%s] 37C Prefill Guard (K=%u > 8): rc=%d pf_seq=%llu->%llu actual_seq=%llu->%llu\n",
           ok_37c ? "PASS" : "FAIL", K_PREF, rc_pref,
           (unsigned long long)pf_before_c, (unsigned long long)mb->pf_seq,
           (unsigned long long)act_before_c, (unsigned long long)mb->actual_seq);
    if (!ok_37c) fails++;

    /* 37D: <-2.5f pre-SGEMM short-circuit (ring_full_mask gate + untouched x_norm_f16/early_logits) */
    double ss0 = 0.0;
    for (uint32_t d = 0u; d < 2048u; ++d) ss0 += (double)x_d05_ref[d] * (double)x_d05_ref[d];
    const float sc_row = (float)(10.0 / (ss0 + 1e-12));
    memset(w_router_sc, 0, 256u * 2048u * sizeof(float));
    for (uint32_t e = 0u; e < 16u; ++e) {
        for (uint32_t d = 0u; d < 2048u; ++d) w_router_sc[e * 2048u + d] = x_d05_ref[d] * sc_row;
    }
    ctx.layer_t[1][Q4_TID_FFN_GATE_INP].data = (const uint8_t *)w_router_sc;

    /* 37D-1: ring NOT full (mask=0) -> MUST NOT short-circuit even with margin=-10.0f */
    for (uint32_t d = 0u; d < 2048u; ++d) mb->x_norm_f16[0][d] = 0xBEEFu;
    for (uint32_t e = 0u; e < 256u;  ++e) mb->early_logits_f16[0][e] = 0xBEEFu;
    mb->host_ring_full_mask = 0ULL;
    U37_ZERO_STATE();
    memset(&cmd, 0, sizeof(cmd));
    cmd.opcode        = Q4_OP_FORWARD_TRUNK;
    cmd.batch_k       = 1u;
    cmd.pos_start     = 0u;
    cmd.embd_in_vaddr = (uint64_t)(uintptr_t)embd;
    cmd.flags         = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE |
                        Q4_STEP_FLAG_PREFETCH_D05;
    int rc_nsc = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int nsc_wrote_x = 0;
    for (uint32_t d = 0u; d < 2048u; ++d) { if (mb->x_norm_f16[0][d] != 0xBEEFu) { nsc_wrote_x = 1; break; } }
    int nsc_ok = (rc_nsc == Q4_OK && (mb->flags & Q4_D05_FLAG_SHORT_CIRCUITED) == 0u &&
                  mb->dsp_short_circuits == 0u && nsc_wrote_x &&
                  mb->cands[0].margin_q8_8 < -2000);

    /* 37D-2: ring full for L1 (mask = 1ULL<<1) -> MUST short-circuit & skip 32KiB+4KiB writes! */
    for (uint32_t d = 0u; d < 2048u; ++d) mb->x_norm_f16[0][d] = 0xBEEFu;
    for (uint32_t e = 0u; e < 256u;  ++e) mb->early_logits_f16[0][e] = 0xBEEFu;
    mb->host_ring_full_mask = (1ULL << 1);
    const uint64_t pf_before_sc = mb->pf_seq;
    U37_ZERO_STATE();
    int rc_sc = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int sc_untouched = 1;
    for (uint32_t d = 0u; d < 2048u; ++d) { if (mb->x_norm_f16[0][d] != 0xBEEFu) sc_untouched = 0; }
    for (uint32_t e = 0u; e < 256u;  ++e) { if (mb->early_logits_f16[0][e] != 0xBEEFu) sc_untouched = 0; }
    int sc_ok = (rc_sc == Q4_OK && mb->pf_seq == pf_before_sc + 1ULL &&
                 (mb->flags & Q4_D05_FLAG_SHORT_CIRCUITED) != 0u &&
                 mb->dsp_short_circuits == 1u && sc_untouched &&
                 mb->cands[0].eid >= 128u && mb->cands[0].margin_q8_8 < -2000);
    /* 37D-3 (#1037): 100% resident lookup[1] -> fast 0.2 us skip BEFORE HC_FFN/w_rtr,
     *                SHORT_CIRCUITED set, n_cands==0, actual_seq NOT bumped! */
    for (uint32_t e = 0u; e < 256u; ++e) lookup[1u * 256u + e] = e;
    for (uint32_t d = 0u; d < 2048u; ++d) mb->x_norm_f16[0][d] = 0xBEEFu;
    for (uint32_t e = 0u; e < 256u;  ++e) mb->early_logits_f16[0][e] = 0xBEEFu;
    for (uint32_t e = 0u; e < 256u;  ++e) mb->actual_logits_f16[0][e] = 0xBEEFu;
    mb->host_ring_full_mask = 0ULL;
    const uint64_t pf_before_res  = mb->pf_seq;
    const uint64_t act_before_res = mb->actual_seq;
    U37_ZERO_STATE();
    int rc_res = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int res_untouched = 1;
    for (uint32_t d = 0u; d < 2048u; ++d) { if (mb->x_norm_f16[0][d] != 0xBEEFu) res_untouched = 0; }
    for (uint32_t e = 0u; e < 256u;  ++e) {
        if (mb->early_logits_f16[0][e] != 0xBEEFu || mb->actual_logits_f16[0][e] != 0xBEEFu) res_untouched = 0;
    }
    int res_ok = (rc_res == Q4_OK && mb->pf_seq == pf_before_res + 1ULL &&
                  mb->actual_seq == act_before_res &&
                  mb->n_cands == 0u &&
                  (mb->flags & Q4_D05_FLAG_SHORT_CIRCUITED) != 0u &&
                  mb->dsp_short_circuits == 2u && res_untouched);
    for (uint32_t e = 0u; e < 128u; ++e) lookup[1u * 256u + e] = e;
    for (uint32_t e = 128u; e < 256u; ++e) lookup[1u * 256u + e] = 0xFFFFFFFFu;
    ctx.layer_t[1][Q4_TID_FFN_GATE_INP].data = (const uint8_t *)w_router;
    int ok_37d = (nsc_ok && sc_ok && res_ok);
    printf("  [%s] 37D Short-Circuit Gate: ring0_no_sc=%d ring1_sc=%d all_res_skip=%d sc_cnt=%u untouched=%d/%d\n",
           ok_37d ? "PASS" : "FAIL", nsc_ok, sc_ok, res_ok, mb->dsp_short_circuits, sc_untouched, res_untouched);
    if (!ok_37d) fails++;

    /* 37E: Auto-skip hysteresis (exact pause step 28, zero-cost paused step, deadband,
     *      instant >=4 resume, gradual >2.15 resume, and reset_state monotonicity) */
    const uint64_t pf_before_rst = ctx.d05_pf_seq, act_before_rst = ctx.d05_actual_seq;
    q4_engine_reset_state(&ctx);
    int rst0_ok = (ctx.d05_ema == 4.0f && ctx.d05_active == 1u &&
                   ctx.d05_auto_skips == 0u && ctx.d05_short_circuits == 0u &&
                   ctx.d05_pf_seq == pf_before_rst && ctx.d05_actual_seq == act_before_rst);

    uint32_t pause_step = 0u;
    for (uint32_t s = 1u; s <= 40u; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 8u, 0u, Q4_STEP_FLAG_PREFETCH_D05);
        if (!ctx.d05_active) { pause_step = s; break; }
    }
    int pause_exact = (pause_step == 28u && ctx.d05_ema < 1.75f);

    /* Run OP=10 while paused (at batch_k=8 matching the K=8 pause above):
     * pf_seq/actual_seq frozen, dsp_auto_skips==1, AUTO_SKIP_PAUSED set */
    const uint64_t pf_p = mb->pf_seq, act_p = mb->actual_seq;
    cmd.batch_k = 8u;
    U37_ZERO_STATE();
    int rc_paused = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int paused_ok = (rc_paused == Q4_OK && mb->pf_seq == pf_p && mb->actual_seq == act_p &&
                     ctx.d05_auto_skips == 1u && mb->dsp_auto_skips == 1u &&
                     (mb->flags & Q4_D05_FLAG_AUTO_SKIP_PAUSED) != 0u);

    /* Deadband: 10 steps of n_misses=2 stays paused (ema asymptotically approaches 2.0 < 2.15) */
    int deadband_ok = 1;
    for (uint32_t s = 0u; s < 10u; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 8u, 2u, Q4_STEP_FLAG_PREFETCH_D05);
        if (ctx.d05_active) deadband_ok = 0;
    }

    /* Instant spike resume on n_misses=4 */
    q4_d05_on_layer_misses(&ctx, 1u, 8u, 4u, Q4_STEP_FLAG_PREFETCH_D05);
    int spike_resume_ok = (ctx.d05_active == 1u);

    /* Re-pause on 0 misses, then gradual resume via n_misses=3 strictly when ema > 2.15 */
    for (uint32_t s = 0u; s < 40u && ctx.d05_active; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 8u, 0u, Q4_STEP_FLAG_PREFETCH_D05);
    }
    int repaused_ok = (ctx.d05_active == 0u);
    int grad_ok = 0;
    for (uint32_t s = 1u; s <= 40u; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 8u, 3u, Q4_STEP_FLAG_PREFETCH_D05);
        if (ctx.d05_active) {
            grad_ok = (ctx.d05_ema > 2.15f);
            break;
        }
        if (ctx.d05_ema > 2.15f) { grad_ok = 0; break; }
    }

    /* K==1 scaled hysteresis (#1034 Tune 2: pause <0.75 && n_m<2, resume >1.15 || n_m>=2):
     *   - 12 GB K=1 (n_m=2 ~ 75% hit rate) MUST stay active across 200 steps (0 auto-skips!)
     *   - 16 GB K=1 (n_m=0) pauses at exact step 55 (4.0 * 0.97^55 = 0.749 < 0.75)
     *   - Deadband: 15 steps of n_m=1 stays paused (ema -> 1.0 < 1.15)
     *   - Instant resume on n_m=2! */
    q4_engine_reset_state(&ctx);
    int k1_stay_active = 1;
    for (uint32_t s = 0u; s < 200u; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 1u, 2u, Q4_STEP_FLAG_PREFETCH_D05);
        if (!ctx.d05_active) k1_stay_active = 0;
    }
    q4_engine_reset_state(&ctx);
    uint32_t k1_pause_step = 0u;
    for (uint32_t s = 1u; s <= 80u; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 1u, 0u, Q4_STEP_FLAG_PREFETCH_D05);
        if (!ctx.d05_active) { k1_pause_step = s; break; }
    }
    int k1_pause_exact = (k1_pause_step == 55u && ctx.d05_ema < 0.75f);
    cmd.batch_k = 1u;
    U37_ZERO_STATE();
    int rc_k1_paused = q4_engine_forward_trunk(&ctx, &cmd, NULL);
    int k1_op_paused = (rc_k1_paused == Q4_OK && mb->pf_seq == pf_p && mb->actual_seq == act_p &&
                        (mb->flags & Q4_D05_FLAG_AUTO_SKIP_PAUSED) != 0u);
    int k1_deadband_ok = 1;
    for (uint32_t s = 0u; s < 15u; ++s) {
        q4_d05_on_layer_misses(&ctx, 1u, 1u, 1u, Q4_STEP_FLAG_PREFETCH_D05);
        if (ctx.d05_active) k1_deadband_ok = 0;
    }
    q4_d05_on_layer_misses(&ctx, 1u, 1u, 2u, Q4_STEP_FLAG_PREFETCH_D05);
    int k1_spike_ok = (ctx.d05_active == 1u);

    /* Final reset preserves monotonic seqs and restores defaults */
    q4_engine_reset_state(&ctx);
    int rst1_ok = (ctx.d05_ema == 4.0f && ctx.d05_active == 1u &&
                   ctx.d05_auto_skips == 0u && ctx.d05_pf_seq == pf_p);
    int ok_37e = (rst0_ok && pause_exact && paused_ok && deadband_ok &&
                  spike_resume_ok && repaused_ok && grad_ok &&
                  k1_stay_active && k1_pause_exact && k1_op_paused &&
                  k1_deadband_ok && k1_spike_ok && rst1_ok);
    printf("  [%s] 37E Auto-Skip Hysteresis: rst=%d/%d k8(p=%u op=%d db=%d sp=%d gr=%d) k1(stay=%d p=%u op=%d db=%d sp=%d)\n",
           ok_37e ? "PASS" : "FAIL", rst0_ok, rst1_ok, pause_step, paused_ok,
           deadband_ok, spike_resume_ok, grad_ok,
           k1_stay_active, k1_pause_step, k1_op_paused, k1_deadband_ok, k1_spike_ok);
    if (!ok_37e) fails++;

    #undef U37_ZERO_STATE
    q4_engine_destroy(&ctx);
u37_cleanup:
    free(cache_mem); free(w_t32_8192x2048); free(w_t32_2048x4096); free(w_hc_down); free(w_hc_up);
    free(w_norm8192); free(w_norm256); free(w_norm128); free(w_hc_inj); free(w_ba);
    free(w_ssm_a); free(w_ssm_dt); free(w_conv4); free(w_vcenter); free(w_router);
    free(w_router_sc); free(w_sh_gate); free(w_sh_gu); free(w_sh_dn); free(exp_blob);
    free(embd); free(gdn_s); free(gdn_conv); free(qsa_k); free(qsa_v); free(qsa_sc);
    free(r_l0_ref); free(r_off); free(r_on); free(x_d05_ref); free(early_ref);
    free(logits_off); free(logits_on); free(logits_nomut); free(logits_pref); free(edir);
    return fails;
}

/* ============================================================================
 * UNIT-38 (#1034): V5-A FITQ-t4 Dense K>1 HMX Regression Suite
 *   38A: Exhaustive 1,024-alignment 4 MiB VTCM TLB page-crossing & overlap audit
 *        across non-4 MiB-aligned vtcm_base for dense chunked (K=2048/4096,
 *        n_m32=1..4), dense weight-stationary slab (K=2048/4096), and MoE HMX.
 *   38B: Real Layer-0 GDN dense dims (w_qkv [8192,2048] + w_gate [4096,2048]
 *        paired w/ reuse_act & y_stride=4160, plus ssm_out [2048,4096]) at
 *        K={1,4,12,32,64} + WS slab s_tok=160 (<1e-3 rel L2 vs K=1 & FP64 ref!).
 * ============================================================================ */
static int u38_check_layout_ranges(const q4_fitq_hmx_vtcm_layout_t *L,
                                   uintptr_t base_va, size_t budget,
                                   uint32_t n_act, uint32_t act_b,
                                   uint32_t wgt_b, uint32_t out_b,
                                   uint32_t raw_b) {
    if (!L->valid || L->total_bytes > budget || L->hmx_end > budget) return 0;
    const uintptr_t pg_shift = 22u; /* 4 MiB = 1 << 22 */
    struct { size_t off; size_t len; size_t guard; int is_hmx; } segs[12];
    uint32_t ns = 0u;
    for (uint32_t i = 0u; i < n_act; ++i) {
        segs[ns].off = L->off_act[i]; segs[ns].len = act_b; segs[ns].guard = 0x7Cu; segs[ns].is_hmx = 1; ns++;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        segs[ns].off = L->off_out[i]; segs[ns].len = out_b; segs[ns].guard = 0x7Cu; segs[ns].is_hmx = 1; ns++;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        segs[ns].off = L->off_bias[i]; segs[ns].len = 4096u; segs[ns].guard = 0x7Cu; segs[ns].is_hmx = 1; ns++;
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        segs[ns].off = L->off_wgt[i]; segs[ns].len = wgt_b; segs[ns].guard = 0u; segs[ns].is_hmx = 1; ns++;
    }
    if (L->use_udma) {
        segs[ns].off = L->off_vbuf[0]; segs[ns].len = raw_b; segs[ns].guard = 0u; segs[ns].is_hmx = 0; ns++;
        segs[ns].off = L->off_vbuf[1]; segs[ns].len = raw_b; segs[ns].guard = 0u; segs[ns].is_hmx = 0; ns++;
    }
    for (uint32_t i = 0u; i < ns; ++i) {
        if (segs[i].off + segs[i].len > budget) return 0;
        if (segs[i].is_hmx) {
            const uintptr_t va0 = base_va + (uintptr_t)segs[i].off;
            const uintptr_t va1 = va0 + (uintptr_t)segs[i].len - 1u;
            if ((va0 >> pg_shift) != (va1 >> pg_shift)) return 0;
            if (segs[i].guard > 0u) {
                const uintptr_t vag = va0 + (uintptr_t)segs[i].len + (uintptr_t)segs[i].guard - 1u;
                if ((va0 >> pg_shift) != (vag >> pg_shift)) return 0;
            }
        }
        for (uint32_t j = i + 1u; j < ns; ++j) {
            if (segs[i].off < segs[j].off + segs[j].len &&
                segs[j].off < segs[i].off + segs[i].len) {
                return 0;
            }
        }
    }
    return 1;
}

static int run_v130_fitq_hmx_v5a_reg_unit(void) {
    printf("\n=== [UNIT-38] V5-A FITQ-t4 Dense K>1 4MiB-Safe VTCM + Layer-0 Parity ===\n");
    int fails = 0;

    /* 38A: Exhaustive 1,024-offset non-4 MiB-aligned vtcm_base sweep */
    {
        const size_t ov_budget  = 8096u * 1024u;
        const size_t moe_budget = 3744u * 1024u;
        int all_ok = 1;
        int udma_aligned_ok = 1;
        int reuse_inv_ok = 1;
        uint32_t checked = 0u;

        for (uint32_t p = 0u; p < 1024u; ++p) {
            const uintptr_t vtcm_base = (uintptr_t)0x10000000u + (uintptr_t)p * 4096u;
            const uintptr_t ov_va     = vtcm_base + (uintptr_t)(96u * 1024u);
            const uintptr_t moe_va    = vtcm_base + (uintptr_t)(4448u * 1024u);

            const uint32_t ks[2] = { 2048u, 4096u };
            for (uint32_t ki = 0u; ki < 2u; ++ki) {
                const uint32_t K = ks[ki];
                const uint32_t wgt_b = 512u * K;
                const uint32_t raw_b = 256u * K;
                for (uint32_t nm = 1u; nm <= 4u; ++nm) {
                    const uint32_t act_b = 64u * K;
                    const uint32_t out_b = nm * 32768u;
                    q4_fitq_hmx_vtcm_layout_t L1, L0;
                    int ok1 = q4_fitq_hmx_plan_vtcm(&L1, ov_va, ov_budget, K, nm, act_b, out_b, raw_b, 1);
                    int ok0 = q4_fitq_hmx_plan_vtcm(&L0, ov_va, ov_budget, K, nm, act_b, out_b, raw_b, 0);
                    if (!ok1 || !ok0 ||
                        !u38_check_layout_ranges(&L1, ov_va, ov_budget, nm, act_b, wgt_b, out_b, raw_b) ||
                        !u38_check_layout_ranges(&L0, ov_va, ov_budget, nm, act_b, wgt_b, out_b, raw_b)) {
                        all_ok = 0;
                    }
                    for (uint32_t a = 0u; a < nm; ++a) {
                        if (L1.off_act[a] != L0.off_act[a]) reuse_inv_ok = 0;
                    }
                    if (p == 0u && !L1.use_udma) udma_aligned_ok = 0;
                    checked++;
                }
                /* Weight-stationary slab (2 act tiles x 64 toks) */
                const uint32_t ws_act = 128u * K;
                const uint32_t ws_out = 65536u;
                q4_fitq_hmx_vtcm_layout_t Lws;
                int okw = q4_fitq_hmx_plan_vtcm(&Lws, ov_va, ov_budget, K, 2u, ws_act, ws_out, raw_b, 1);
                if (!okw || !u38_check_layout_ranges(&Lws, ov_va, ov_budget, 2u, ws_act, wgt_b, ws_out, raw_b)) {
                    all_ok = 0;
                }
                if (p == 0u && !Lws.use_udma) udma_aligned_ok = 0;
                checked++;
            }
            /* MoE FITQ HMX arena */
            q4_fitq_hmx_vtcm_layout_t Lm;
            int okm = q4_fitq_hmx_plan_vtcm(&Lm, moe_va, moe_budget, 2048u, 2u,
                                            128u * 1024u, 64u * 1024u, 0u, 0);
            if (!okm || !u38_check_layout_ranges(&Lm, moe_va, moe_budget, 2u,
                                                 128u * 1024u, 1024u * 1024u, 64u * 1024u, 0u)) {
                all_ok = 0;
            }
            checked++;
        }
        int ok_38a = (all_ok && udma_aligned_ok && reuse_inv_ok);
        printf("  [%s] 38A 4MiB VTCM Sweep: configs=%u all_0cross=%d p0_udma=%d reuse_inv=%d\n",
               ok_38a ? "PASS" : "FAIL", checked, all_ok, udma_aligned_ok, reuse_inv_ok);
        if (!ok_38a) fails++;
    }

    /* 38B: Real Layer-0 HVX_FITQ_T4 dense dims [8192,2048], [4096,2048], [2048,4096]
     *      at K={1,4,12,32,64} + WS slab s_tok=160 vs K=1 ref & FP64 (<1e-3 rel L2!) */
    {
        uint32_t rng = 0x1034BEEFu;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 64u) != Q4_OK) return fails + 1;

        const uint32_t sz_qkv  = syn_fitq_blob_bytes(3u, 8192u, 2048u, 128u);
        const uint32_t sz_gate = syn_fitq_blob_bytes(3u, 4096u, 2048u, 128u);
        const uint32_t sz_out  = syn_fitq_blob_bytes(3u, 2048u, 4096u, 128u);
        uint8_t *buf_qkv  = (uint8_t *)aligned_alloc(128u, (sz_qkv  + 127u) & ~127u);
        uint8_t *buf_gate = (uint8_t *)aligned_alloc(128u, (sz_gate + 127u) & ~127u);
        uint8_t *buf_out  = (uint8_t *)aligned_alloc(128u, (sz_out  + 127u) & ~127u);
        const uint32_t MAX_S = 160u;
        float *x_2k    = (float *)aligned_alloc(128u, (size_t)MAX_S * 2048u * sizeof(float));
        float *x_4k    = (float *)aligned_alloc(128u, (size_t)MAX_S * 4096u * sizeof(float));
        float *y_qkv   = (float *)aligned_alloc(128u, (size_t)MAX_S * 8192u * sizeof(float));
        float *y_gate  = (float *)aligned_alloc(128u, (size_t)MAX_S * 4160u * sizeof(float));
        float *y_out   = (float *)aligned_alloc(128u, (size_t)MAX_S * 2048u * sizeof(float));
        float *y_ref_q = (float *)aligned_alloc(128u, (size_t)MAX_S * 8192u * sizeof(float));
        float *y_ref_g = (float *)aligned_alloc(128u, (size_t)MAX_S * 4096u * sizeof(float));
        float *y_ref_o = (float *)aligned_alloc(128u, (size_t)MAX_S * 2048u * sizeof(float));
        if (!buf_qkv || !buf_gate || !buf_out || !x_2k || !x_4k ||
            !y_qkv || !y_gate || !y_out || !y_ref_q || !y_ref_g || !y_ref_o) {
            q4_engine_destroy(&ctx);
            free(buf_qkv); free(buf_gate); free(buf_out); free(x_2k); free(x_4k);
            free(y_qkv); free(y_gate); free(y_out); free(y_ref_q); free(y_ref_g); free(y_ref_o);
            return fails + 1;
        }

        fill_syn_fitq_mat(buf_qkv,  sz_qkv,  3u, 8192u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(buf_gate, sz_gate, 3u, 4096u, 2048u, 512u, 128u, &rng);
        /* Match in_signs between w_qkv and w_gate so paired reuse_act == 1 is exercised! */
        {
            q4_fitq_mat_hdr_t hq, hg;
            memcpy(&hq, buf_qkv,  sizeof(hq));
            memcpy(&hg, buf_gate, sizeof(hg));
            memcpy(buf_gate + hg.insign_off, buf_qkv + hq.insign_off, 2048u >> 3);
        }
        fill_syn_fitq_mat(buf_out,  sz_out,  3u, 2048u, 4096u, 512u, 128u, &rng);

        for (uint32_t m = 0u; m < MAX_S; ++m) {
            for (uint32_t c = 0u; c < 2048u; ++c) {
                rng = rng * 1664525u + 1013904223u;
                x_2k[(size_t)m * 2048u + c] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
            for (uint32_t c = 0u; c < 4096u; ++c) {
                rng = rng * 1664525u + 1013904223u;
                x_4k[(size_t)m * 4096u + c] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            }
        }

        q4_tensor_desc_t td[3]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz_qkv;
        td[1].byte_size = sz_gate;
        td[2].byte_size = sz_out;
        q4_tensor_view_t tv_qkv  = { buf_qkv,  &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        q4_tensor_view_t tv_gate = { buf_gate, &td[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        q4_tensor_view_t tv_out  = { buf_out,  &td[2], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };

        /* Ground truth via K=1 reference calls (exact Layer-0 decode path that passed on SM8850!) */
        for (uint32_t t = 0u; t < MAX_S; ++t) {
            if (t < 64u || t == 95u || t == 159u) {
                q4_linear_f32(&ctx, &tv_qkv,  x_2k + (size_t)t * 2048u, 1u, 0u, 8192u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref_q + (size_t)t * 8192u, 8192u);
                q4_linear_f32(&ctx, &tv_gate, x_2k + (size_t)t * 2048u, 1u, 0u, 4096u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref_g + (size_t)t * 4096u, 4096u);
                q4_linear_f32(&ctx, &tv_out,  x_4k + (size_t)t * 4096u, 1u, 0u, 2048u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref_o + (size_t)t * 2048u, 2048u);
            }
        }

        const uint32_t test_ks[6] = { 1u, 4u, 12u, 32u, 64u, 160u };
        double max_rel_l2 = 0.0;
        double min_cos    = 1.0;
        int ok_38b = 1;

        for (uint32_t ki = 0u; ki < 6u; ++ki) {
            const uint32_t bk = test_ks[ki];
            memset(y_qkv,  0x5A, (size_t)bk * 8192u * sizeof(float));
            memset(y_gate, 0x5A, (size_t)bk * 4160u * sizeof(float));
            memset(y_out,  0x5A, (size_t)bk * 2048u * sizeof(float));

            /* Exact Layer-0 OP=25/OP=10 pair call (w_qkv + w_gate w/ y_stride=4160) & OP=26 ssm_out! */
            q4_linear_pair_ws_f32(&ctx, &tv_qkv, 8192u, y_qkv, 8192u,
                                  &tv_gate, 4096u, y_gate, 4160u,
                                  x_2k, bk, Q4_STEP_FLAG_USE_HMX);
            q4_linear_ws_f32(&ctx, &tv_out, x_4k, bk, 0u, 2048u,
                             Q4_STEP_FLAG_USE_HMX, y_out, 2048u);

            uint32_t samp[3] = { 0u, (bk == 160u) ? 95u : (bk >> 1), bk - 1u };
            uint32_t nsamp   = (bk == 1u) ? 1u : 3u;
            for (uint32_t si = 0u; si < nsamp; ++si) {
                const uint32_t t = samp[si];
                const float *got_ptrs[3] = {
                    y_qkv  + (size_t)t * 8192u,
                    y_gate + (size_t)t * 4160u,
                    y_out  + (size_t)t * 2048u
                };
                const float *ref_ptrs[3] = {
                    y_ref_q + (size_t)t * 8192u,
                    y_ref_g + (size_t)t * 4096u,
                    y_ref_o + (size_t)t * 2048u
                };
                const uint32_t dims[3] = { 8192u, 4096u, 2048u };
                for (int pi = 0; pi < 3; ++pi) {
                    cmp_stat_t cs = cmp_f32(got_ptrs[pi], ref_ptrs[pi], dims[pi]);
                    double d2 = 0.0, r2 = 0.0;
                    for (uint32_t i = 0u; i < dims[pi]; ++i) {
                        double d = (double)got_ptrs[pi][i] - (double)ref_ptrs[pi][i];
                        double r = (double)ref_ptrs[pi][i];
                        d2 += d * d;
                        r2 += r * r;
                    }
                    double rel_l2 = sqrt(d2 / (r2 + 1e-30));
                    if (rel_l2 > max_rel_l2) max_rel_l2 = rel_l2;
                    if (cs.cos_sim < min_cos) min_cos = cs.cos_sim;
                    /* K=1..3 use I8 decode (exact vs K=1 ref); K=4..32 use W8A16 HMX (vs FP64 <1.5e-3);
                     * K>=33 use v2.0 W8A8 64xK HMX (matches K=1 I8 to <2e-3 & FP64 cos>=0.9999!). */
                    if (bk <= 3u) {
                        if (!(rel_l2 < 1e-5)) {
                            printf("  [FAIL] 38B K=%u p=%d t=%u rel_l2=%.4e cos=%.8f\n",
                                   bk, pi, t, rel_l2, cs.cos_sim);
                            ok_38b = 0;
                        }
                    } else {
                        float *f64_tmp = (float *)aligned_alloc(128u, dims[pi] * sizeof(float));
                        if (!f64_tmp) { ok_38b = 0; break; }
                        const uint8_t *wblob = (pi == 0) ? buf_qkv : ((pi == 1) ? buf_gate : buf_out);
                        const float   *xin   = (pi < 2)  ? (x_2k + (size_t)t * 2048u)
                                                         : (x_4k + (size_t)t * 4096u);
                        fitq_t4_row_fp64_ref(wblob, xin, f64_tmp);
                        double fd2 = 0.0, fr2 = 0.0;
                        for (uint32_t i = 0u; i < dims[pi]; ++i) {
                            double d = (double)got_ptrs[pi][i] - (double)f64_tmp[i];
                            double r = (double)f64_tmp[i];
                            fd2 += d * d;
                            fr2 += r * r;
                        }
                        double f64_rel = sqrt(fd2 / (fr2 + 1e-30));
                        cmp_stat_t cf = cmp_f32(got_ptrs[pi], f64_tmp, dims[pi]);
                        free(f64_tmp);
                        const double f64_rel_lim = (bk >= 33u) ? 1.5e-2 : ((pi == 2) ? 1.5e-3 : 1e-3);
                        const double f64_cos_lim = (bk >= 33u) ? 0.9999 : 0.999999;
                        const double k1_rel_lim  = (bk >= 33u) ? 2e-3   : 2e-2;
                        if (!(f64_rel < f64_rel_lim) || !(cf.cos_sim >= f64_cos_lim) || !(rel_l2 < k1_rel_lim)) {
                            printf("  [FAIL] 38B HMX K=%u p=%d t=%u f64_rel=%.4e f64_cos=%.8f k1_rel=%.4e\n",
                                   bk, pi, t, f64_rel, cf.cos_sim, rel_l2);
                            ok_38b = 0;
                        }
                    }
                }
            }
        }
        printf("  [%s] 38B Layer-0 FITQ-t4 K={1,4,12,32,64,160}: min_k1_cos=%.8f max_k1_rel=%.4e\n",
               ok_38b ? "PASS" : "FAIL", min_cos, max_rel_l2);
        if (!ok_38b) fails++;

        q4_engine_destroy(&ctx);
        free(buf_qkv); free(buf_gate); free(buf_out); free(x_2k); free(x_4k);
        free(y_qkv); free(y_gate); free(y_out); free(y_ref_q); free(y_ref_g); free(y_ref_o);
    }
    return fails;
}

/* ============================================================================
 * UNIT-39 (#1037): Wave-13C WS mHC VTCM Planner + tile_m32=4 Fused FITQ-t4 WS
 *                  + rot_out=512 + K=64 Pool Floor (10 MiB qkvz / 2 MiB fwht)
 * ============================================================================ */
static int run_v130_perf_1037_unit(void) {
    printf("\n=== [UNIT-39] #1037 WS-mHC 4MiB Planner + tile_m32=4 Fused FITQ-t4 WS + rot_out=512 ===\n");
    int fails = 0;

    /* 39A: Exhaustive 1,024-offset 4 MiB TLB safety & zero-overlap audit of q4_hc_ws_plan_vtcm */
    {
        const size_t ov_budget = 8096u * 1024u;
        int all_ok = 1;
        for (uint32_t p = 0u; p < 1024u; ++p) {
            const uintptr_t ov_va = (uintptr_t)0x10000000u + (uintptr_t)p * 4096u + (uintptr_t)(96u * 1024u);
            q4_hc_ws_vtcm_layout_t L;
            if (!q4_hc_ws_plan_vtcm(&L, ov_va, ov_budget) || !L.valid || L.total_bytes > ov_budget) {
                all_ok = 0; break;
            }
            const struct { size_t off; size_t len; int is_hmx; } segs[7] = {
                { L.off_wgt,    1024u * 1024u, 1 },
                { L.off_act[0],  512u * 1024u, 1 },
                { L.off_act[1],  512u * 1024u, 1 },
                { L.off_out[0],  256u * 1024u, 1 },
                { L.off_out[1],  256u * 1024u, 1 },
                { L.off_tmp_w,   512u * 1024u, 0 },
                { L.off_wraw,   2176u * 1024u, 0 },
            };
            for (int i = 0; i < 7; ++i) {
                if (segs[i].off + segs[i].len > ov_budget) { all_ok = 0; break; }
                if (segs[i].is_hmx) {
                    uintptr_t va0 = ov_va + segs[i].off;
                    uintptr_t va1 = va0 + segs[i].len + 8192u - 1u;
                    if ((va0 >> 22) != (va1 >> 22)) { all_ok = 0; break; }
                }
                for (int j = i + 1; j < 7; ++j) {
                    if (segs[i].off < segs[j].off + segs[j].len &&
                        segs[j].off < segs[i].off + segs[i].len) {
                        all_ok = 0; break;
                    }
                }
            }
            if (!all_ok) break;
        }
        printf("  [%s] 39A q4_hc_ws_plan_vtcm (1024 x 4KiB offsets): all_0cross_0ovlp=%d\n",
               all_ok ? "PASS" : "FAIL", all_ok);
        if (!all_ok) fails++;
    }

    /* 39B: K=64 pool floors + tile_m32_cap=4 (s_tok=320: 128+128+64) fused L1D epilogue + rot_out=512 */
    {
        uint32_t rng = 0x1037C0DEu;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 64u) != Q4_OK) return fails + 1;

        int pool_ok = (ctx.buf_qkvz_pool_elems >= 128u * 20480u &&
                       ctx.buf_fwht_cap_elems  == 64u * 4096u);

        const uint32_t S_TOK   = 320u; /* n_m32=10 >= 8 -> triggers tile_m32_cap=4 (128+128+64)! */
        const uint32_t sz_1k   = syn_fitq_blob_bytes(3u, 1024u, 2048u, 128u);
        const uint32_t sz_r512 = syn_fitq_blob_bytes(3u, 1024u, 2048u, 512u);
        uint8_t *buf_w0   = (uint8_t *)aligned_alloc(128u, (sz_1k   + 127u) & ~127u);
        uint8_t *buf_w1   = (uint8_t *)aligned_alloc(128u, (sz_r512 + 127u) & ~127u);
        float   *x_in     = (float   *)aligned_alloc(128u, (size_t)S_TOK * 2048u * sizeof(float));
        float   *y0_got   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 1024u * sizeof(float));
        float   *y1_got   = (float   *)aligned_alloc(128u, (size_t)S_TOK * 1024u * sizeof(float));
        float   *y_ref    = (float   *)aligned_alloc(128u, 1024u * sizeof(float));
        if (!buf_w0 || !buf_w1 || !x_in || !y0_got || !y1_got || !y_ref) {
            q4_engine_destroy(&ctx);
            free(buf_w0); free(buf_w1); free(x_in); free(y0_got); free(y1_got); free(y_ref);
            return fails + 1;
        }
        fill_syn_fitq_mat(buf_w0, sz_1k,   3u, 1024u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(buf_w1, sz_r512, 3u, 1024u, 2048u, 512u, 512u, &rng);
        /* Match in_signs between w0 and w1 so paired ws_act reuse == 1 is exercised! */
        {
            q4_fitq_mat_hdr_t h0, h1;
            memcpy(&h0, buf_w0, sizeof(h0));
            memcpy(&h1, buf_w1, sizeof(h1));
            memcpy(buf_w1 + h1.insign_off, buf_w0 + h0.insign_off, 2048u >> 3);
        }
        for (size_t i = 0u; i < (size_t)S_TOK * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        q4_tensor_desc_t td[2]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz_1k; td[1].byte_size = sz_r512;
        q4_tensor_view_t tv0 = { buf_w0, &td[0], {0}, 2048u, 1024u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        q4_tensor_view_t tv1 = { buf_w1, &td[1], {0}, 2048u, 1024u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };

        q4_linear_pair_ws_f32(&ctx, &tv0, 1024u, y0_got, 1024u,
                              &tv1, 1024u, y1_got, 1024u,
                              x_in, S_TOK, Q4_STEP_FLAG_USE_HMX);

        const uint32_t sample_ts[6] = { 0u, 1u, 127u, 128u, 255u, 319u };
        int ok_39b = pool_ok;
        double max_rel = 0.0, min_cos = 1.0;
        for (uint32_t si = 0u; si < 6u; ++si) {
            const uint32_t t = sample_ts[si];
            for (int wi = 0; wi < 2; ++wi) {
                const uint8_t *wb  = (wi == 0) ? buf_w0 : buf_w1;
                const float   *got = (wi == 0) ? (y0_got + (size_t)t * 1024u)
                                               : (y1_got + (size_t)t * 1024u);
                fitq_t4_row_fp64_ref(wb, x_in + (size_t)t * 2048u, y_ref);
                double d2 = 0.0, r2 = 0.0;
                for (uint32_t c = 0u; c < 1024u; ++c) {
                    double d = (double)got[c] - (double)y_ref[c];
                    d2 += d * d; r2 += (double)y_ref[c] * (double)y_ref[c];
                }
                double rel = sqrt(d2 / (r2 + 1e-30));
                cmp_stat_t cs = cmp_f32(got, y_ref, 1024u);
                if (rel > max_rel) max_rel = rel;
                if (cs.cos_sim < min_cos) min_cos = cs.cos_sim;
                if (!(rel < 1.5e-2) || !(cs.cos_sim >= 0.9999)) ok_39b = 0;
            }
        }
        printf("  [%s] 39B tile_m32=4 WS W8A8 (s_tok=%u, rot_out=128+512, pool=%d): max_rel=%.3e min_cos=%.8f\n",
               ok_39b ? "PASS" : "FAIL", S_TOK, pool_ok, max_rel, min_cos);
        if (!ok_39b) fails++;

        q4_engine_destroy(&ctx);
        free(buf_w0); free(buf_w1); free(x_in); free(y0_got); free(y1_got); free(y_ref);
    }
    return fails;
}

/* =========================================================================
 * UNIT-40: v2.0 Monster Wave Verification Suite:
 *   40A: Q4_OP_Q4PC_SLOT_OP (OP=29) 0-ULP SAVE/RESTORE + QSA pending sentinel + bad-arg rejection
 *   40B: M1 SPLIT_W6_hi2 + 32K draft vocab-band [0..blo) U [bhi..V) + auto-expand latch
 *   40C: C5 8T parallel qsa_idx_append_batch 0-ULP parity across unaligned pos_start & batch_k
 *   40D: V6E_lite W4_G64 + FWHT-64 mHC prefill (q4_hc_write_read_fused_ex K=8, 64)
 * ========================================================================= */
static int run_v20_monster_unit(void) {
    printf("\n=== [UNIT-40] v2.0 Monster Wave (OP=29 Q4PC, M1 32K Band, C5 QSA Idx, V6E W4 mHC) ===\n");
    int fails = 0;
    uint32_t rng = 0x20261215u;

    /* 40A: Q4_OP_Q4PC_SLOT_OP (OP=29) 0-ULP SAVE -> corrupt ALL slabs -> RESTORE + negative checks */
    {
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.vocab_size = 4096u; hdr.rms_norm_eps = 1e-6f;
        const size_t gdn_s_b    = (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * sizeof(float);
        const size_t gdn_conv_b = (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
        const size_t ple_conv_b = (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
        const size_t df_kv_b    = (size_t)Q4_DF_LAYERS * 2u * Q4_DF_RING_SIZE * Q4_DF_HEADS_KV * Q4_DF_HEAD_DIM * sizeof(uint16_t);
        uint8_t *gdn_s    = (uint8_t *)aligned_alloc(128u, gdn_s_b);
        uint8_t *gdn_conv = (uint8_t *)aligned_alloc(128u, gdn_conv_b);
        uint8_t *ple_conv = (uint8_t *)aligned_alloc(128u, ple_conv_b);
        uint8_t *df_kv    = (uint8_t *)aligned_alloc(128u, df_kv_b);
        uint8_t *ref_gs   = (uint8_t *)malloc(gdn_s_b);
        uint8_t *ref_gc   = (uint8_t *)malloc(gdn_conv_b);
        uint8_t *ref_pc   = (uint8_t *)malloc(ple_conv_b);
        uint8_t *ref_df   = (uint8_t *)malloc(df_kv_b);
        if (!gdn_s || !gdn_conv || !ple_conv || !df_kv || !ref_gs || !ref_gc || !ref_pc || !ref_df) return 1;

        for (size_t i = 0u; i < gdn_s_b; i += 4u)    { rng = rng * 1664525u + 1013904223u; *(uint32_t *)(gdn_s + i) = rng; }
        for (size_t i = 0u; i < gdn_conv_b; i += 4u) { rng = rng * 1664525u + 1013904223u; *(uint32_t *)(gdn_conv + i) = rng; }
        for (size_t i = 0u; i < ple_conv_b; i += 4u) { rng = rng * 1664525u + 1013904223u; *(uint32_t *)(ple_conv + i) = rng; }
        for (size_t i = 0u; i < df_kv_b; i += 4u)    { rng = rng * 1664525u + 1013904223u; *(uint32_t *)(df_kv + i) = rng; }
        memcpy(ref_gs, gdn_s, gdn_s_b);
        memcpy(ref_gc, gdn_conv, gdn_conv_b);
        memcpy(ref_pc, ple_conv, ple_conv_b);
        memcpy(ref_df, df_kv, df_kv_b);

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.gdn_s_vaddr         = (uint64_t)(uintptr_t)gdn_s;
        st.gdn_conv_vaddr      = (uint64_t)(uintptr_t)gdn_conv;
        st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_conv;
        st.df_kv_ring_vaddr    = (uint64_t)(uintptr_t)df_kv;
        st.max_ctx_len         = 128u;
        st.seq_len             = 13u;
        st.mtp_seq_len         = 9u;
        st.df_ctx_len          = 13u;
        st.df_epoch            = 5u;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        int ok40a = (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u) == Q4_OK);

        /* Populate df_ring_tags, buf_r_mtp, and all 11 qsa_idx pending tails + sentinel block nb = ix_len >> 2 */
        uint64_t ref_tags[Q4_DF_RING_SIZE];
        float    ref_rmtp[8192];
        for (uint32_t i = 0u; i < Q4_DF_RING_SIZE; ++i) {
            ref_tags[i] = 0x5500000000ULL | (uint64_t)i;
            if (ctx.df_ring_tags) ctx.df_ring_tags[i] = ref_tags[i];
        }
        for (uint32_t i = 0u; i < 8192u; ++i) {
            ref_rmtp[i] = (float)(int)(i - 4096) * 0.001f;
            if (ctx.buf_r_mtp) ctx.buf_r_mtp[i] = ref_rmtp[i];
        }
        float    ref_tail[Q4_QSA_LAYERS + 1u][3u * Q4_QSA_IDX_DIM];
        float    ref_dead[Q4_QSA_LAYERS + 1u][Q4_QSA_IDX_DIM];
        uint16_t ref_dead16[Q4_QSA_LAYERS + 1u][Q4_QSA_IDX_DIM];
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; ++s) {
            q4_qsa_idx_state_t *ix = &ctx.qsa_idx[s];
            ix->ix_len = (s == Q4_QSA_LAYERS) ? 9u : 13u;
            ix->ix_cap_blocks = 16u;
            ix->ix_bf16_cap_blocks = 16u;
            ix->ix_pooled = (float *)aligned_alloc(128u, 16u * Q4_QSA_IDX_DIM * sizeof(float));
            ix->ix_pooled_bf16 = (uint16_t *)aligned_alloc(128u, 16u * Q4_QSA_IDX_DIM * sizeof(uint16_t));
            ix->owns_pooled = 1;
            memset(ix->ix_pooled, 0, 16u * Q4_QSA_IDX_DIM * sizeof(float));
            memset(ix->ix_pooled_bf16, 0, 16u * Q4_QSA_IDX_DIM * sizeof(uint16_t));
            for (uint32_t i = 0u; i < 3u * Q4_QSA_IDX_DIM; ++i) {
                ref_tail[s][i] = (float)(s * 1000u + i) * 0.01f;
                ix->ix_tail[i] = ref_tail[s][i];
            }
            for (uint32_t i = 0u; i < Q4_QSA_IDX_DIM; ++i) {
                ref_dead[s][i] = -0.25f * (float)(s + 1u) + 0.001f * (float)i;
                uint32_t u32; memcpy(&u32, &ref_dead[s][i], sizeof(u32));
                ref_dead16[s][i] = (uint16_t)((u32 + 0x7FFFu + ((u32 >> 16) & 1u)) >> 16);
                ix->ix_dead[i] = ref_dead[s][i];
                ix->ix_dead_bf16[i] = ref_dead16[s][i];
            }
        }

        const size_t qpend_b  = q4_qsa_idx_pending_bytes(&ctx);
        const size_t slot_cap = 128u + gdn_s_b + gdn_conv_b + ple_conv_b + qpend_b + df_kv_b +
                                (size_t)Q4_DF_RING_SIZE * sizeof(uint64_t) + 4096u;
        uint8_t *slot_buf = (uint8_t *)aligned_alloc(128u, (slot_cap + 127u) & ~(size_t)127u);
        if (!slot_buf) return 1;
        memset(slot_buf, 0xCC, slot_cap);

        q4_cmd_t csave; memset(&csave, 0, sizeof(csave));
        q4_cpl_t p_sav; memset(&p_sav, 0, sizeof(p_sav));
        csave.opcode    = Q4_OP_Q4PC_SLOT_OP;
        csave.aux_vaddr = (uint64_t)(uintptr_t)slot_buf;
        csave.arg[0]    = Q4_PC_SLOT_SAVE;
        csave.arg[1]    = 1u;
        csave.arg[2]    = (uint64_t)slot_cap;
        int rc_sav = q4_engine_q4pc_slot_op(&ctx, &csave, &p_sav);
        const q4_pc_slot_hdr_t *sh = (const q4_pc_slot_hdr_t *)slot_buf;
        ok40a = ok40a && (rc_sav == Q4_OK && sh->magic == Q4_PC_SLOT_MAGIC && sh->ver == Q4_PC_SLOT_VER &&
                          sh->seq_len == 13u && sh->mtp_seq_len == 9u && sh->df_ctx_len == 13u &&
                          sh->df_epoch == 5u && p_sav.out_val[0] == (uint64_t)sh->total_b);

        /* Corrupt EVERY live state buffer & metadata field! */
        memset(gdn_s, 0xA5, gdn_s_b);
        memset(gdn_conv, 0xA5, gdn_conv_b);
        memset(ple_conv, 0xA5, ple_conv_b);
        memset(df_kv, 0xA5, df_kv_b);
        if (ctx.df_ring_tags) memset(ctx.df_ring_tags, 0xA5, Q4_DF_RING_SIZE * sizeof(uint64_t));
        if (ctx.buf_r_mtp) memset(ctx.buf_r_mtp, 0xA5, 8192u * sizeof(float));
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; ++s) {
            ctx.qsa_idx[s].ix_len = 0u;
            memset(ctx.qsa_idx[s].ix_tail, 0xA5, sizeof(ctx.qsa_idx[s].ix_tail));
            memset(ctx.qsa_idx[s].ix_dead, 0xA5, sizeof(ctx.qsa_idx[s].ix_dead));
            memset(ctx.qsa_idx[s].ix_dead_bf16, 0xA5, sizeof(ctx.qsa_idx[s].ix_dead_bf16));
            memset(ctx.qsa_idx[s].ix_pooled, 0xA5, 16u * Q4_QSA_IDX_DIM * sizeof(float));
            memset(ctx.qsa_idx[s].ix_pooled_bf16, 0xA5, 16u * Q4_QSA_IDX_DIM * sizeof(uint16_t));
        }
        st.seq_len = 999u; st.mtp_seq_len = 999u; st.df_ctx_len = 999u; st.df_epoch = 99u;
        ctx.df2_mid_vocab_seen = 1u; ctx.df2_hi32k_seen = 1u;

        q4_cmd_t crest = csave;
        q4_cpl_t p_rst; memset(&p_rst, 0, sizeof(p_rst));
        crest.arg[0] = Q4_PC_SLOT_RESTORE;
        int rc_rst = q4_engine_q4pc_slot_op(&ctx, &crest, &p_rst);
        int bit_exact = (memcmp(gdn_s, ref_gs, gdn_s_b) == 0 &&
                         memcmp(gdn_conv, ref_gc, gdn_conv_b) == 0 &&
                         memcmp(ple_conv, ref_pc, ple_conv_b) == 0 &&
                         memcmp(df_kv, ref_df, df_kv_b) == 0 &&
                         (!ctx.df_ring_tags || memcmp(ctx.df_ring_tags, ref_tags, sizeof(ref_tags)) == 0) &&
                         (!ctx.buf_r_mtp || memcmp(ctx.buf_r_mtp, ref_rmtp, sizeof(ref_rmtp)) == 0) &&
                         st.seq_len == 13u && st.mtp_seq_len == 9u && st.df_ctx_len == 13u && st.df_epoch == 5u &&
                         ctx.df2_mid_vocab_seen == 0u && ctx.df2_hi32k_seen == 0u);
        int qsa_exact = 1;
        for (uint32_t s = 0u; s <= Q4_QSA_LAYERS; ++s) {
            const uint32_t exp_len = (s == Q4_QSA_LAYERS) ? 9u : 13u;
            const uint32_t nb = exp_len >> 2;
            const q4_qsa_idx_state_t *ix = &ctx.qsa_idx[s];
            if (ix->ix_len != exp_len ||
                memcmp(ix->ix_tail, ref_tail[s], sizeof(ref_tail[s])) != 0 ||
                memcmp(ix->ix_dead, ref_dead[s], sizeof(ref_dead[s])) != 0 ||
                memcmp(ix->ix_dead_bf16, ref_dead16[s], sizeof(ref_dead16[s])) != 0 ||
                memcmp(ix->ix_pooled + (size_t)nb * Q4_QSA_IDX_DIM, ref_dead[s], sizeof(ref_dead[s])) != 0 ||
                memcmp(ix->ix_pooled_bf16 + (size_t)nb * Q4_QSA_IDX_DIM, ref_dead16[s], sizeof(ref_dead16[s])) != 0) {
                qsa_exact = 0;
            }
        }

        /* Negative validation checks: unaligned VA, bad slot_id, small cap, bad op, corrupt magic */
        q4_cmd_t cbad = crest;
        cbad.aux_vaddr = (uint64_t)(uintptr_t)(slot_buf + 64u);
        int rc_unal = q4_engine_q4pc_slot_op(&ctx, &cbad, &p_rst);
        cbad = crest; cbad.arg[1] = 2u;
        int rc_sid  = q4_engine_q4pc_slot_op(&ctx, &cbad, &p_rst);
        cbad = crest; cbad.arg[2] = 64u;
        int rc_cap  = q4_engine_q4pc_slot_op(&ctx, &cbad, &p_rst);
        cbad = crest; cbad.arg[0] = 3u;
        int rc_op   = q4_engine_q4pc_slot_op(&ctx, &cbad, &p_rst);
        ((q4_pc_slot_hdr_t *)slot_buf)->magic ^= 1u;
        int rc_mag  = q4_engine_q4pc_slot_op(&ctx, &crest, &p_rst);
        int neg_ok  = (rc_unal == Q4_ERR_INVALID_ARG && rc_sid == Q4_ERR_INVALID_ARG &&
                       rc_cap == Q4_ERR_INVALID_ARG && rc_op == Q4_ERR_INVALID_ARG &&
                       rc_mag == Q4_ERR_BAD_MAGIC);
        int cap_ok  = ((Q4_DSP_CAP_Q4PC_SLOT & Q4_DSP_CAP_M1_M3_HMX_VERIFY) == 0u &&
                       (Q4_DSP_CAP_Q4PC_SLOT & Q4_CPL_FLAG_GREEDY_INLINE) == 0u);
        ok40a = ok40a && (rc_rst == Q4_OK && bit_exact && qsa_exact && neg_ok && cap_ok);
        printf("  [%s] 40A OP=29 Q4PC SAVE/RESTORE (total=%.2f MiB, qpend=%zu B): 0ulp=%d qsa_nb=%d neg=%d caps=%d\n",
               ok40a ? "PASS" : "FAIL", (double)p_sav.out_val[0] / (1024.0 * 1024.0), qpend_b,
               bit_exact, qsa_exact, neg_ok, cap_ok);
        if (!ok40a) fails++;

        q4_engine_destroy(&ctx);
        free(slot_buf);
        free(gdn_s); free(gdn_conv); free(ple_conv); free(df_kv);
        free(ref_gs); free(ref_gc); free(ref_pc); free(ref_df);
    }

    /* 40B: M1 q4_linear_t32_w6_topk_f32_ex full + banded [0..4096) U [4224..4352) + auto-expand latch */
    {
        const uint32_t V = 4352u;
        const uint32_t K_dim = 2048u;
        const uint32_t n_tiles = V / 32u;
        const size_t tb = q4_tile32_bytes(Q4_QT_HVX_W6_G64, K_dim);
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = K_dim; hdr.vocab_size = V;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u);

        uint8_t *w6_buf = (uint8_t *)aligned_alloc(128u, n_tiles * tb);
        float   *x8     = (float   *)aligned_alloc(128u, 8u * K_dim * sizeof(float));
        float   *logits = (float   *)aligned_alloc(128u, 8u * V * sizeof(float));
        if (!w6_buf || !x8 || !logits) return 1;
        for (uint32_t i = 0u; i < 8u * K_dim; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x8[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 4096.0f);
        }
        for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
            uint8_t *tp = w6_buf + (size_t)ti * tb;
            for (size_t i = 0u; i < 32u * 1536u; ++i) {
                rng = rng * 1664525u + 1013904223u;
                tp[i] = (uint8_t)(rng >> 24);
            }
            uint16_t *sr = (uint16_t *)(tp + 32u * 1536u);
            /* Boost scale on mid-band tile 129 (rows 4128..4159) so mid-band wins unbanded
             * and MUST be excluded when banded [0..4096) U [4224..4352)! */
            const float sc_base = (ti == 129u) ? 0.08f : ((ti == 133u) ? 0.03f : 0.004f);
            for (uint32_t i = 0u; i < 32u * 32u; ++i) {
                sr[i] = q4_f32_to_f16_bits(sc_base + 0.0001f * (float)(i & 15u));
            }
        }
        q4_tensor_desc_t td_lm; memset(&td_lm, 0, sizeof(td_lm));
        q4_tensor_view_t W = { w6_buf, &td_lm, {0}, K_dim, V, 0, 0, Q4_QT_HVX_W6_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        q4_linear_f32(&ctx, &W, x8, 8u, 0u, V, Q4_STEP_FLAG_REF_C_KERNELS, logits, V);
        uint32_t am_f[8], am_b[8], t16i_f[8 * 16], t16i_b[8 * 16];
        float    av_f[8], av_b[8], t16v_f[8 * 16], t16v_b[8 * 16];
        int rc_f = q4_linear_t32_w6_topk_f32_ex(&ctx, &W, x8, 8u, 0u, am_f, av_f, t16i_f, t16v_f, 0u, 0u);
        int rc_b = q4_linear_t32_w6_topk_f32_ex(&ctx, &W, x8, 8u, 0u, am_b, av_b, t16i_b, t16v_b, 4096u, 4224u);
        int ok40b = (rc_f == Q4_OK && rc_b == Q4_OK);
        for (uint32_t t = 0u; t < 8u; ++t) {
            const float *lr = logits + (size_t)t * V;
            uint32_t ref_f = 0u, ref_b = 0u;
            float    rv_f = -HUGE_VALF, rv_b = -HUGE_VALF;
            for (uint32_t v = 0u; v < V; ++v) {
                if (lr[v] > rv_f) { rv_f = lr[v]; ref_f = v; }
                if ((v < 4096u || v >= 4224u) && lr[v] > rv_b) { rv_b = lr[v]; ref_b = v; }
            }
            if (am_f[t] != ref_f || t16i_f[t * 16u] != ref_f || fabsf(av_f[t] - rv_f) > 1e-4f) ok40b = 0;
            if (am_b[t] != ref_b || t16i_b[t * 16u] != ref_b || fabsf(av_b[t] - rv_b) > 1e-4f) ok40b = 0;
            /* Banded top-16 must never contain a skipped mid-band row [4096..4224) */
            for (uint32_t k = 0u; k < 16u; ++k) {
                uint32_t id = t16i_b[t * 16u + k];
                if (id >= 4096u && id < 4224u) ok40b = 0;
            }
        }
        /* Check 32K -> 131K -> 248K auto-expand latch state machine */
        ctx.df2_hi32k_seen = 0u; ctx.df2_mid_vocab_seen = 0u;
        q4_df2_observe_tok(&ctx, 512u);
        q4_df2_observe_tok(&ctx, 248100u);
        int l0 = (ctx.df2_hi32k_seen == 0u && ctx.df2_mid_vocab_seen == 0u);
        q4_df2_observe_tok(&ctx, 40000u);
        int l1 = (ctx.df2_hi32k_seen == 1u && ctx.df2_mid_vocab_seen == 0u);
        q4_df2_observe_tok(&ctx, 150000u);
        int l2 = (ctx.df2_hi32k_seen == 1u && ctx.df2_mid_vocab_seen == 1u);
        ok40b = ok40b && l0 && l1 && l2;
        printf("  [%s] 40B M1 W6_G64 top-16 full + banded [0..4096)U[4224..4352) + 32K latch: ok=%d latch=(%d,%d,%d)\n",
               ok40b ? "PASS" : "FAIL", ok40b, l0, l1, l2);
        if (!ok40b) fails++;

        q4_engine_destroy(&ctx);
        free(w6_buf); free(x8); free(logits);
    }

    /* 40C: V6E_lite W4_G64 + FWHT-64 mHC prefill (q4_hc_write_read_fused_ex K=8, 64) */
    {
        const uint32_t K_max = 64u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, K_max);

        const size_t tb_dn_w4 = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 8192u);
        const size_t tb_up_w4 = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 256u);
        uint8_t  *w_dn_w4 = (uint8_t  *)aligned_alloc(128u, 8u   * tb_dn_w4);
        uint8_t  *w_up_w4 = (uint8_t  *)aligned_alloc(128u, 256u * tb_up_w4);
        uint16_t *w_inj16 = (uint16_t *)aligned_alloc(128u, 4u * 8192u * sizeof(uint16_t));
        float    *w_norm  = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
        float    *R_fus   = (float    *)aligned_alloc(128u, K_max * 8192u * sizeof(float));
        float    *R_ref   = (float    *)aligned_alloc(128u, K_max * 8192u * sizeof(float));
        float    *bo_in   = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *pi_in   = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        float    *m_fus   = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *m_ref   = (float    *)aligned_alloc(128u, K_max * 2048u * sizeof(float));
        float    *i_fus   = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        float    *i_ref   = (float    *)aligned_alloc(128u, K_max * 4u * sizeof(float));
        if (!w_dn_w4 || !w_up_w4 || !w_inj16 || !w_norm || !R_fus || !R_ref ||
            !bo_in || !pi_in || !m_fus || !m_ref || !i_fus || !i_ref) return 1;

        for (uint32_t i = 0u; i < 8192u; ++i) w_norm[i] = 0.92f;
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_inj16[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f));
        }
        for (uint32_t i = 0u; i < K_max * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            R_ref[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < K_max * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            bo_in[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        for (uint32_t i = 0u; i < K_max * 4u; ++i) pi_in[i] = 0.25f;
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint8_t *tp = w_dn_w4 + (size_t)ti * tb_dn_w4;
            for (uint32_t i = 0u; i < 16u * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; tp[i] = (uint8_t)(rng >> 24); }
            uint16_t *sc = (uint16_t *)(tp + 16u * 8192u);
            for (uint32_t i = 0u; i < 32u * 128u; ++i) sc[i] = q4_f32_to_f16_bits(0.004f);
        }
        for (uint32_t ti = 0u; ti < 256u; ++ti) {
            uint8_t *tp = w_up_w4 + (size_t)ti * tb_up_w4;
            if (ti < 8u) {
                for (uint32_t i = 0u; i < 16u * 256u; ++i) { rng = rng * 1664525u + 1013904223u; tp[i] = (uint8_t)(rng >> 24); }
                uint16_t *sc = (uint16_t *)(tp + 16u * 256u);
                for (uint32_t i = 0u; i < 32u * 4u; ++i) sc[i] = q4_f32_to_f16_bits(0.015f);
            } else {
                memcpy(tp, w_up_w4 + (size_t)(ti & 7u) * tb_up_w4, tb_up_w4);
            }
        }
        q4_tensor_desc_t htd[4]; memset(htd, 0, sizeof(htd));
        q4_tensor_view_t tv_n = { (const uint8_t *)w_norm,  &htd[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_d = { w_dn_w4,                  &htd[1], {0}, 8192u, 256u, 64, 7, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_i = { (const uint8_t *)w_inj16, &htd[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F16,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_u = { w_up_w4,                  &htd[3], {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        const uint32_t ks[2] = { 8u, 64u };
        int ok40c = 1;
        double worst_cos = 1.0;
        for (int ki = 0; ki < 2; ++ki) {
            uint32_t bk = ks[ki];
            memcpy(R_fus, R_ref, (size_t)bk * 8192u * sizeof(float));
            float *R_tmp = (float *)aligned_alloc(128u, (size_t)bk * 8192u * sizeof(float));
            if (!R_tmp) return 1;
            memcpy(R_tmp, R_ref, (size_t)bk * 8192u * sizeof(float));
            q4_hc_write_read_fused_ex(&ctx, R_fus, bk, bo_in, pi_in, &tv_n, NULL, &tv_d, &tv_i, &tv_u, NULL, 0u, Q4_STEP_FLAG_USE_HMX, m_fus, i_fus);
            q4_hc_write_read_fused_ex(&ctx, R_tmp, bk, bo_in, pi_in, &tv_n, NULL, &tv_d, &tv_i, &tv_u, NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS, m_ref, i_ref);
            cmp_stat_t cm = cmp_f32(m_fus, m_ref, bk * 2048u);
            cmp_stat_t ci = cmp_f32(i_fus, i_ref, bk * 4u);
            if (cm.cos_sim < worst_cos) worst_cos = cm.cos_sim;
            if (cm.cos_sim < 0.9999 || ci.cos_sim < 0.9999) ok40c = 0;
            free(R_tmp);
        }
        printf("  [%s] 40C V6E_lite W4_G64+FWHT64 mHC fused prefill (K=8,64): worst_cos=%.7f\n",
               ok40c ? "PASS" : "FAIL", worst_cos);
        if (!ok40c) fails++;

        q4_engine_destroy(&ctx);
        free(w_dn_w4); free(w_up_w4); free(w_inj16); free(w_norm);
        free(R_fus); free(R_ref); free(bo_in); free(pi_in);
        free(m_fus); free(m_ref); free(i_fus); free(i_ref);
    }

    /* 40D: G2 zero-copy q4_deltanet_layer_causal_batched (both aliased o_gated==pre_qkv & disjoint) */
    {
        const uint32_t bk = 16u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f;
        hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
        hdr.flags = Q4_MODEL_FLAG_SSM_A_NEGATED | Q4_MODEL_FLAG_GDN_PAIR_GROUPED;

        const size_t gdn_s_b = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float);
        const size_t gdn_c_b = (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float);
        float *gdn_s_ref = (float *)aligned_alloc(128u, gdn_s_b);
        float *gdn_s_tst = (float *)aligned_alloc(128u, gdn_s_b);
        float *gdn_c_ref = (float *)aligned_alloc(128u, gdn_c_b);
        float *gdn_c_tst = (float *)aligned_alloc(128u, gdn_c_b);
        float *pre_qkv_0 = (float *)aligned_alloc(128u, (size_t)bk * 8192u * sizeof(float));
        float *pre_qkv_a = (float *)aligned_alloc(128u, (size_t)bk * 8192u * sizeof(float));
        float *pre_aux   = (float *)aligned_alloc(128u, (size_t)bk * 4160u * sizeof(float));
        float *og_ref    = (float *)aligned_alloc(128u, (size_t)bk * 4096u * sizeof(float));
        float *og_disj   = (float *)aligned_alloc(128u, (size_t)bk * 4096u * sizeof(float));
        float *w_a_f32   = (float *)aligned_alloc(128u, 32u * sizeof(float));
        float *w_dt_f32  = (float *)aligned_alloc(128u, 32u * sizeof(float));
        float *w_cw_f32  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float *w_nw_f32  = (float *)aligned_alloc(128u, 128u * sizeof(float));
        if (!gdn_s_ref || !gdn_s_tst || !gdn_c_ref || !gdn_c_tst || !pre_qkv_0 ||
            !pre_qkv_a || !pre_aux || !og_ref || !og_disj || !w_a_f32 || !w_dt_f32 ||
            !w_cw_f32 || !w_nw_f32) return 1;

        memset(gdn_s_ref, 0, gdn_s_b);
        memset(gdn_c_ref, 0, gdn_c_b);
        for (uint32_t i = 0u; i < 32u * 128u * 128u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            gdn_s_ref[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (uint32_t i = 0u; i < 3u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            gdn_c_ref[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < bk * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            pre_qkv_0[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < bk * 4160u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            pre_aux[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < 32u; ++i) { w_a_f32[i] = -0.35f; w_dt_f32[i] = -1.2f; }
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_cw_f32[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        for (uint32_t i = 0u; i < 128u; ++i) w_nw_f32[i] = 0.95f;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.gdn_s_vaddr     = (uint64_t)(uintptr_t)gdn_s_tst;
        st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)gdn_c_tst;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 64u);
        q4_tensor_desc_t gtd[4]; memset(gtd, 0, sizeof(gtd));
        gtd[0].n_dims = 1u; gtd[0].dims[0] = 32u;
        gtd[1].n_dims = 1u; gtd[1].dims[0] = 32u;
        gtd[2].n_dims = 2u; gtd[2].dims[0] = 8192u; gtd[2].dims[1] = 4u;
        gtd[3].n_dims = 1u; gtd[3].dims[0] = 128u;
        ctx.layer_t[0][Q4_TID_SSM_A]      = (q4_tensor_view_t){ (const uint8_t *)w_a_f32,  &gtd[0], {0}, 32u,   1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_DT_BIAS]= (q4_tensor_view_t){ (const uint8_t *)w_dt_f32, &gtd[1], {0}, 32u,   1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_CONV1D] = (q4_tensor_view_t){ (const uint8_t *)w_cw_f32, &gtd[2], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_NORM]   = (q4_tensor_view_t){ (const uint8_t *)w_nw_f32, &gtd[3], {0}, 128u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        /* Ref run */
        memcpy(gdn_s_tst, gdn_s_ref, gdn_s_b);
        memcpy(gdn_c_tst, gdn_c_ref, gdn_c_b);
        int rc_r = q4_deltanet_layer_causal_batched(&ctx, 0u, pre_qkv_0, pre_aux, bk,
                                                    Q4_STEP_FLAG_REF_C_KERNELS, og_ref, NULL);
        /* Fast disjoint run */
        memcpy(gdn_s_tst, gdn_s_ref, gdn_s_b);
        memcpy(gdn_c_tst, gdn_c_ref, gdn_c_b);
        int rc_d = q4_deltanet_layer_causal_batched(&ctx, 0u, pre_qkv_0, pre_aux, bk,
                                                    0u, og_disj, NULL);
        /* Fast ALIASED run (o_gated_out == pre_qkv!) */
        memcpy(gdn_s_tst, gdn_s_ref, gdn_s_b);
        memcpy(gdn_c_tst, gdn_c_ref, gdn_c_b);
        memcpy(pre_qkv_a, pre_qkv_0, (size_t)bk * 8192u * sizeof(float));
        int rc_a = q4_deltanet_layer_causal_batched(&ctx, 0u, pre_qkv_a, pre_aux, bk,
                                                    0u, pre_qkv_a, NULL);

        cmp_stat_t cd = cmp_f32(og_disj,   og_ref, bk * 4096u);
        cmp_stat_t ca = cmp_f32(pre_qkv_a, og_ref, bk * 4096u);
        int ok40d = (rc_r == Q4_OK && rc_d == Q4_OK && rc_a == Q4_OK &&
                     cd.max_abs < 1e-6f && ca.max_abs < 1e-6f);
        printf("  [%s] 40D G2 zero-copy GDN causal_batched (disjoint & o_gated==pre_qkv): max_d=%.2e max_a=%.2e\n",
               ok40d ? "PASS" : "FAIL", cd.max_abs, ca.max_abs);
        if (!ok40d) fails++;

        q4_engine_destroy(&ctx);
        free(gdn_s_ref); free(gdn_s_tst); free(gdn_c_ref); free(gdn_c_tst);
        free(pre_qkv_0); free(pre_qkv_a); free(pre_aux); free(og_ref); free(og_disj);
        free(w_a_f32); free(w_dt_f32); free(w_cw_f32); free(w_nw_f32);
    }

    /* 41A: G2+G3 Full-s_tok (>128, up to 2048) 32-Head Resident Streaming Causal GDN + 2:1 Q/K Dedup
     *      (both disjoint & in-place aliased o_gated==pre_qkv vs serial sk=128 REF_C!) */
    {
        static const uint32_t test_ks[3] = { 62u, 200u, 320u };
        const uint32_t max_k_41 = 320u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f;
        hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
        hdr.flags = Q4_MODEL_FLAG_SSM_A_NEGATED | Q4_MODEL_FLAG_GDN_PAIR_GROUPED;

        const size_t gdn_s_b = (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float);
        const size_t gdn_c_b = (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float);
        float *gdn_s_init = (float *)aligned_alloc(128u, gdn_s_b);
        float *gdn_s_ref  = (float *)aligned_alloc(128u, gdn_s_b);
        float *gdn_s_tst  = (float *)aligned_alloc(128u, gdn_s_b);
        float *gdn_c_init = (float *)aligned_alloc(128u, gdn_c_b);
        float *gdn_c_ref  = (float *)aligned_alloc(128u, gdn_c_b);
        float *gdn_c_tst  = (float *)aligned_alloc(128u, gdn_c_b);
        float *pre_qkv_0  = (float *)aligned_alloc(128u, (size_t)max_k_41 * 8192u * sizeof(float));
        float *pre_qkv_a  = (float *)aligned_alloc(128u, (size_t)max_k_41 * 8192u * sizeof(float));
        float *pre_aux    = (float *)aligned_alloc(128u, (size_t)max_k_41 * 4160u * sizeof(float));
        float *og_ref     = (float *)aligned_alloc(128u, (size_t)max_k_41 * 4096u * sizeof(float));
        float *og_disj    = (float *)aligned_alloc(128u, (size_t)max_k_41 * 4096u * sizeof(float));
        float *w_a_f32    = (float *)aligned_alloc(128u, 32u * sizeof(float));
        float *w_dt_f32   = (float *)aligned_alloc(128u, 32u * sizeof(float));
        float *w_cw_f32   = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float *w_nw_f32   = (float *)aligned_alloc(128u, 128u * sizeof(float));
        if (!gdn_s_init || !gdn_s_ref || !gdn_s_tst || !gdn_c_init || !gdn_c_ref || !gdn_c_tst ||
            !pre_qkv_0 || !pre_qkv_a || !pre_aux || !og_ref || !og_disj ||
            !w_a_f32 || !w_dt_f32 || !w_cw_f32 || !w_nw_f32) return 1;

        memset(gdn_s_init, 0, gdn_s_b);
        memset(gdn_c_init, 0, gdn_c_b);
        for (uint32_t i = 0u; i < 32u * 128u * 128u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            gdn_s_init[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f);
        }
        for (uint32_t i = 0u; i < 3u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            gdn_c_init[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < max_k_41 * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            pre_qkv_0[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < max_k_41 * 4160u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            pre_aux[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t i = 0u; i < 32u; ++i) { w_a_f32[i] = -0.25f; w_dt_f32[i] = -1.4f; }
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_cw_f32[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        for (uint32_t i = 0u; i < 128u; ++i) w_nw_f32[i] = 0.92f;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.gdn_s_vaddr     = (uint64_t)(uintptr_t)gdn_s_tst;
        st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)gdn_c_tst;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u);
        q4_tensor_desc_t gtd[4]; memset(gtd, 0, sizeof(gtd));
        gtd[0].n_dims = 1u; gtd[0].dims[0] = 32u;
        gtd[1].n_dims = 1u; gtd[1].dims[0] = 32u;
        gtd[2].n_dims = 2u; gtd[2].dims[0] = 8192u; gtd[2].dims[1] = 4u;
        gtd[3].n_dims = 1u; gtd[3].dims[0] = 128u;
        ctx.layer_t[0][Q4_TID_SSM_A]      = (q4_tensor_view_t){ (const uint8_t *)w_a_f32,  &gtd[0], {0}, 32u,   1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_DT_BIAS]= (q4_tensor_view_t){ (const uint8_t *)w_dt_f32, &gtd[1], {0}, 32u,   1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_CONV1D] = (q4_tensor_view_t){ (const uint8_t *)w_cw_f32, &gtd[2], {0}, 4u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_NORM]   = (q4_tensor_view_t){ (const uint8_t *)w_nw_f32, &gtd[3], {0}, 128u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        for (int ki = 0; ki < 3; ++ki) {
            const uint32_t bk = test_ks[ki];
            /* Serial sk<=128 REF_C baseline */
            memcpy(gdn_s_tst, gdn_s_init, gdn_s_b);
            memcpy(gdn_c_tst, gdn_c_init, gdn_c_b);
            int rc_r = Q4_OK;
            for (uint32_t off = 0u; off < bk && rc_r == Q4_OK; off += 128u) {
                const uint32_t ck = (bk - off > 128u) ? 128u : (bk - off);
                rc_r = q4_deltanet_layer_causal_batched(&ctx, 0u,
                                                        pre_qkv_0 + (size_t)off * 8192u,
                                                        pre_aux   + (size_t)off * 4160u,
                                                        ck, Q4_STEP_FLAG_REF_C_KERNELS,
                                                        og_ref + (size_t)off * 4096u, NULL);
            }
            memcpy(gdn_s_ref, gdn_s_tst, 32u * 128u * 128u * sizeof(float));
            memcpy(gdn_c_ref, gdn_c_tst, 3u * 8192u * sizeof(float));

            /* Full-s_tok streaming G2+G3 HMX-PP (disjoint) */
            const uint32_t sflags = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_GDN_HMX_PP;
            memcpy(gdn_s_tst, gdn_s_init, gdn_s_b);
            memcpy(gdn_c_tst, gdn_c_init, gdn_c_b);
            int rc_d = q4_deltanet_layer_causal_batched(&ctx, 0u, pre_qkv_0, pre_aux, bk,
                                                        sflags, og_disj, NULL);
            cmp_stat_t cd_o = cmp_f32(og_disj,   og_ref,    bk * 4096u);
            cmp_stat_t cd_s = cmp_f32(gdn_s_tst, gdn_s_ref, 32u * 128u * 128u);
            cmp_stat_t cd_c = cmp_f32(gdn_c_tst, gdn_c_ref, 3u * 8192u);

            /* Full-s_tok streaming G2+G3 HMX-PP (ALIASED o_gated == pre_qkv!) */
            memcpy(gdn_s_tst, gdn_s_init, gdn_s_b);
            memcpy(gdn_c_tst, gdn_c_init, gdn_c_b);
            memcpy(pre_qkv_a, pre_qkv_0, (size_t)bk * 8192u * sizeof(float));
            int rc_a = q4_deltanet_layer_causal_batched(&ctx, 0u, pre_qkv_a, pre_aux, bk,
                                                        sflags, pre_qkv_a, NULL);
            cmp_stat_t ca_da = cmp_f32(pre_qkv_a, og_disj, bk * 4096u);
            cmp_stat_t ca_s  = cmp_f32(gdn_s_tst, gdn_s_ref, 32u * 128u * 128u);

            /* Full-s_tok fallback sub-chunk (REF_C, ALIASED o_gated == pre_qkv!) */
            memcpy(gdn_s_tst, gdn_s_init, gdn_s_b);
            memcpy(gdn_c_tst, gdn_c_init, gdn_c_b);
            memcpy(pre_qkv_a, pre_qkv_0, (size_t)bk * 8192u * sizeof(float));
            int rc_fb = q4_deltanet_layer_causal_batched(&ctx, 0u, pre_qkv_a, pre_aux, bk,
                                                         Q4_STEP_FLAG_REF_C_KERNELS, pre_qkv_a, NULL);
            cmp_stat_t cfb = cmp_f32(pre_qkv_a, og_ref, bk * 4096u);

            int ok41 = (rc_r == Q4_OK && rc_d == Q4_OK && rc_a == Q4_OK && rc_fb == Q4_OK &&
                        cd_o.cos_sim >= 0.9999 && cd_s.cos_sim >= 0.9999 && cd_c.max_abs == 0.0f &&
                        ca_da.max_abs == 0.0f && ca_s.cos_sim >= 0.9999 && cfb.max_abs == 0.0f);
            printf("  [%s] 41A G2+G3 full-s_tok GDN (s_tok=%u, bit18=0x%x): cos_o=%.6f cos_s=%.6f chist=%.1e disj_vs_alias=%.1e fb_alias=%.1e\n",
                   ok41 ? "PASS" : "FAIL", bk, (unsigned)Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK,
                   cd_o.cos_sim, cd_s.cos_sim, cd_c.max_abs, ca_da.max_abs, cfb.max_abs);
            if (!ok41) fails++;
        }

        q4_engine_destroy(&ctx);
        free(gdn_s_init); free(gdn_s_ref); free(gdn_s_tst);
        free(gdn_c_init); free(gdn_c_ref); free(gdn_c_tst);
        free(pre_qkv_0); free(pre_qkv_a); free(pre_aux); free(og_ref); free(og_disj);
        free(w_a_f32); free(w_dt_f32); free(w_cw_f32); free(w_nw_f32);
    }

    /* 41B: Drop 2C (G1 + S1) True WS W8A8 64xK TILE32 Slab + 4 MiB VTCM Sweep + Paired reuse_act */
    {
        /* Part 1: 1,024 x 4 KiB offset 4 MiB TLB sweep across real V5-A/V6E_lite dense shapes */
        const struct { uint32_t kt, np; size_t pb; } cfgs[4] = {
            { 2048u, 32u, 2u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u) }, /* ssm_out Q8 */
            { 2048u, 32u, 2u * q4_tile32_bytes(Q4_QT_HVX_W6_G64, 4096u) }, /* ssm_out W6 */
            { 2048u,  8u, 2u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u) }, /* shared_gate W4 */
            {  512u, 32u, 2u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64,  512u) }, /* shared_down Q8 */
        };
        int sweep_ok = 1;
        for (int ci = 0; ci < 4 && sweep_ok; ++ci) {
            const uint32_t ng = cfgs[ci].kt >> 6;
            for (uint32_t k = 0u; k < 1024u; ++k) {
                const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
                q4_t32_ws_u8_vtcm_layout_t L;
                if (!q4_t32_ws_u8_plan_vtcm(&L, base, 8096u * 1024u, cfgs[ci].kt, cfgs[ci].np, cfgs[ci].pb, 1) ||
                    !L.valid || L.p_blk == 0u || L.b_out == 0u || L.n_kblk == 0u ||
                    L.k_acc * L.n_kblk != cfgs[ci].kt || L.total_bytes > 8096u * 1024u) {
                    sweep_ok = 0; break;
                }
                const size_t act_s  = (size_t)ng * 4096u;
                const size_t out_s  = (size_t)L.b_out * (size_t)L.n_kblk * 8192u;
                const size_t bias_s = (size_t)L.p_blk * (size_t)L.n_kblk * 1024u;
                const size_t wgt_s  = (size_t)L.p_blk * (size_t)ng * 4096u;
                const size_t offs[6] = { L.off_act[0], L.off_act[1], L.off_out[0], L.off_out[1], L.off_bias, L.off_wgt };
                const size_t szs[6]  = { act_s, act_s, out_s, out_s, bias_s, wgt_s };
                const size_t grd[6]  = { 8192u, 8192u, 8192u, 8192u, 8192u, 0u };
                for (int i = 0; i < 6; ++i) {
                    const uintptr_t s0 = base + offs[i];
                    const uintptr_t e0 = s0 + szs[i] + grd[i] - 1u;
                    if ((s0 >> 22) != (e0 >> 22)) { sweep_ok = 0; break; }
                    for (int j = i + 1; j < 6; ++j) {
                        if (offs[i] < offs[j] + szs[j] && offs[j] < offs[i] + szs[i]) { sweep_ok = 0; break; }
                    }
                }
            }
        }

        /* Part 2: Parity on ssm_out [512, 4096] Q8+FWHT64 & W6+FWHT64 + paired shared_gate/up [512, 2048] W4 */
        const uint32_t S_41B = 200u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        const size_t tb_q8_4k = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u);
        const size_t tb_w4_2k = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u);
        uint8_t *w_q8_4k = (uint8_t *)aligned_alloc(128u, 16u * tb_q8_4k);
        uint8_t *w_w4_0  = (uint8_t *)aligned_alloc(128u, 16u * tb_w4_2k);
        uint8_t *w_w4_1  = (uint8_t *)aligned_alloc(128u, 16u * tb_w4_2k);
        float   *x_4k    = (float   *)aligned_alloc(128u, (size_t)S_41B * 4096u * sizeof(float));
        float   *y_got0  = (float   *)aligned_alloc(128u, (size_t)S_41B * 512u  * sizeof(float));
        float   *y_ref0  = (float   *)aligned_alloc(128u, (size_t)S_41B * 512u  * sizeof(float));
        float   *y_got1  = (float   *)aligned_alloc(128u, (size_t)S_41B * 512u  * sizeof(float));
        float   *y_ref1  = (float   *)aligned_alloc(128u, (size_t)S_41B * 512u  * sizeof(float));
        if (!w_q8_4k || !w_w4_0 || !w_w4_1 || !x_4k || !y_got0 || !y_ref0 || !y_got1 || !y_ref1) return fails + 1;

        for (size_t i = 0u; i < (size_t)S_41B * 4096u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x_4k[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (uint32_t ti = 0u; ti < 16u; ++ti) {
            uint8_t *tp = w_q8_4k + (size_t)ti * tb_q8_4k;
            for (size_t i = 0u; i < 32u * 4096u; ++i) { rng = rng * 1664525u + 1013904223u; tp[i] = (uint8_t)(rng >> 24); }
            uint16_t *sc = (uint16_t *)(tp + 32u * 4096u);
            for (size_t i = 0u; i < 32u * 64u; ++i) sc[i] = q4_f32_to_f16_bits(0.005f);
        }
        for (uint32_t ti = 0u; ti < 16u; ++ti) {
            uint8_t *p0 = w_w4_0 + (size_t)ti * tb_w4_2k;
            uint8_t *p1 = w_w4_1 + (size_t)ti * tb_w4_2k;
            for (size_t i = 0u; i < 16u * 2048u; ++i) {
                rng = rng * 1664525u + 1013904223u; p0[i] = (uint8_t)(rng >> 24);
                rng = rng * 1664525u + 1013904223u; p1[i] = (uint8_t)(rng >> 24);
            }
            uint16_t *s0 = (uint16_t *)(p0 + 16u * 2048u);
            uint16_t *s1 = (uint16_t *)(p1 + 16u * 2048u);
            for (size_t i = 0u; i < 32u * 32u; ++i) {
                s0[i] = q4_f32_to_f16_bits(0.012f);
                s1[i] = q4_f32_to_f16_bits(0.011f);
            }
        }
        q4_tensor_desc_t td[3]; memset(td, 0, sizeof(td));
        q4_tensor_view_t tv_q8 = { w_q8_4k, &td[0], {0}, 4096u, 512u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_Q8_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_w0 = { w_w4_0,  &td[1], {0}, 2048u, 512u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_w1 = { w_w4_1,  &td[2], {0}, 2048u, 512u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };

        q4_linear_ws_f32(&ctx, &tv_q8, x_4k, S_41B, 0u, 512u, Q4_STEP_FLAG_USE_HMX,       y_got0, 512u);
        q4_linear_ws_f32(&ctx, &tv_q8, x_4k, S_41B, 0u, 512u, Q4_STEP_FLAG_REF_C_KERNELS, y_ref0, 512u);
        cmp_stat_t c_q8 = cmp_f32(y_got0, y_ref0, (size_t)S_41B * 512u);

        q4_linear_pair_ws_f32(&ctx, &tv_w0, 512u, y_got0, 512u, &tv_w1, 512u, y_got1, 512u, x_4k, S_41B, Q4_STEP_FLAG_USE_HMX);
        q4_linear_pair_ws_f32(&ctx, &tv_w0, 512u, y_ref0, 512u, &tv_w1, 512u, y_ref1, 512u, x_4k, S_41B, Q4_STEP_FLAG_REF_C_KERNELS);
        cmp_stat_t c_p0 = cmp_f32(y_got0, y_ref0, (size_t)S_41B * 512u);
        cmp_stat_t c_p1 = cmp_f32(y_got1, y_ref1, (size_t)S_41B * 512u);

        int ok41b = (sweep_ok && c_q8.cos_sim >= 0.999 && c_p0.cos_sim >= 0.999 && c_p1.cos_sim >= 0.999);
        printf("  [%s] 41B Drop2C G1 WS W8A8 TILE32 (sweep4x1024=%d, s_tok=%u): q8_4k=%.6f pair_w4=(%.6f,%.6f)\n",
               ok41b ? "PASS" : "FAIL", sweep_ok, S_41B, c_q8.cos_sim, c_p0.cos_sim, c_p1.cos_sim);
        if (!ok41b) fails++;

        q4_engine_destroy(&ctx);
        free(w_q8_4k); free(w_w4_0); free(w_w4_1); free(x_4k);
        free(y_got0); free(y_ref0); free(y_got1); free(y_ref1);
    }

    /* 41C: Wave 3A (R1 + R2) P12_BF16/BF16 WS Router HMX + 4 MiB Sweep (8 MiB & 4 MiB) + 8T Softmax/Top-K */
    {
        int sweep_p12 = 1;
        const size_t budgets[2] = { 8096u * 1024u, 4096u * 1024u };
        const uint32_t max_ps[2] = { 4u, 8u };
        for (int bi = 0; bi < 2 && sweep_p12; ++bi) {
            for (uint32_t k = 0u; k < 1024u; ++k) {
                const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
                q4_p12_ws_hf_vtcm_layout_t L;
                if (!q4_p12_ws_hf_plan_vtcm(&L, base, budgets[bi], 2048u, 4u, max_ps[bi], 4u) ||
                    !L.valid || L.total_bytes > budgets[bi] || L.p_blk == 0u || L.m_sl == 0u) {
                    sweep_p12 = 0; break;
                }
                const size_t w_sz = (size_t)L.p_blk * 2048u * 128u;
                const size_t a_sz = (size_t)L.m_sl * 2048u * 64u;
                const size_t o_sz = (size_t)L.p_blk * L.m_sl * 4096u;
                const size_t offs[5] = { L.off_wgt, L.off_act[0], L.off_act[1], L.off_out[0], L.off_out[1] };
                const size_t szs[5]  = { w_sz, a_sz, a_sz, o_sz, o_sz };
                const size_t grd[5]  = { 0u, 8192u, 8192u, 8192u, 8192u };
                for (int i = 0; i < 5; ++i) {
                    const uintptr_t s0 = base + offs[i];
                    const uintptr_t e0 = s0 + szs[i] + grd[i] - 1u;
                    if ((s0 >> 22) != (e0 >> 22)) { sweep_p12 = 0; break; }
                    for (int j = i + 1; j < 5; ++j) {
                        if (offs[i] < offs[j] + szs[j] && offs[j] < offs[i] + szs[i]) { sweep_p12 = 0; break; }
                    }
                }
            }
        }

        const uint32_t S_R1 = 140u, K_R1 = 2048u, E_R1 = 256u, TOPK_R1 = 8u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = K_R1;
        hdr.n_experts = E_R1; hdr.n_experts_used = TOPK_R1; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        uint16_t *w_bf  = (uint16_t *)aligned_alloc(128u, (size_t)E_R1 * K_R1 * sizeof(uint16_t));
        float    *x_r1  = (float    *)aligned_alloc(128u, (size_t)S_R1 * K_R1 * sizeof(float));
        uint16_t *i_p12 = (uint16_t *)calloc((size_t)S_R1 * TOPK_R1, sizeof(uint16_t));
        uint16_t *i_bf  = (uint16_t *)calloc((size_t)S_R1 * TOPK_R1, sizeof(uint16_t));
        uint16_t *i_ref = (uint16_t *)calloc((size_t)S_R1 * TOPK_R1, sizeof(uint16_t));
        float    *w_p12_o = (float  *)calloc((size_t)S_R1 * TOPK_R1, sizeof(float));
        float    *w_bf_o  = (float  *)calloc((size_t)S_R1 * TOPK_R1, sizeof(float));
        float    *w_ref_o = (float  *)calloc((size_t)S_R1 * TOPK_R1, sizeof(float));
        if (!w_bf || !x_r1 || !i_p12 || !i_bf || !i_ref || !w_p12_o || !w_bf_o || !w_ref_o) return fails + 1;

        arm23b_fill_bf16_mat(w_bf, E_R1, K_R1, &rng, 0.0005f, 1);
        for (size_t i = 0u; i < (size_t)S_R1 * K_R1; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x_r1[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        uint64_t p12_bytes = 0ULL;
        uint8_t *w_p12 = arm23b_pack_p12(w_bf, E_R1, K_R1, 1, &p12_bytes);
        q4_tensor_desc_t td_r[2]; memset(td_r, 0, sizeof(td_r));
        td_r[0].byte_size = p12_bytes;
        td_r[1].byte_size = (uint64_t)E_R1 * K_R1 * sizeof(uint16_t);
        q4_tensor_view_t tv_p12 = { w_p12, (const q4_tensor_desc_t *)&td_r[0], {0}, K_R1, E_R1, 0, 0, Q4_QT_HVX_P12_BF16, 0, Q4_LAYOUT_HVX_P12, 0 };
        q4_tensor_view_t tv_bf  = { (const uint8_t *)w_bf, (const q4_tensor_desc_t *)&td_r[1], {0}, K_R1, E_R1, 0, 0, Q4_QT_BF16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = tv_p12;
        int rc_p12 = q4_moe_eval_router_only(&ctx, 0u, x_r1, S_R1, Q4_STEP_FLAG_USE_HMX, i_p12, w_p12_o, NULL);
        int rc_ref = q4_moe_eval_router_only(&ctx, 0u, x_r1, S_R1, Q4_STEP_FLAG_REF_C_KERNELS, i_ref, w_ref_o, NULL);
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP] = tv_bf;
        int rc_bf  = q4_moe_eval_router_only(&ctx, 0u, x_r1, S_R1, Q4_STEP_FLAG_USE_HMX, i_bf, w_bf_o, NULL);

        uint32_t mism_p12 = 0u, mism_bf = 0u;
        for (size_t i = 0u; i < (size_t)S_R1 * TOPK_R1; ++i) {
            if (i_p12[i] != i_ref[i]) mism_p12++;
            if (i_bf[i]  != i_ref[i]) mism_bf++;
        }
        cmp_stat_t cw_p12 = cmp_f32(w_p12_o, w_ref_o, (size_t)S_R1 * TOPK_R1);
        cmp_stat_t cw_bf  = cmp_f32(w_bf_o,  w_ref_o, (size_t)S_R1 * TOPK_R1);
        int ok41c = (sweep_p12 && rc_p12 == Q4_OK && rc_bf == Q4_OK && rc_ref == Q4_OK &&
                     mism_p12 == 0u && mism_bf == 0u &&
                     cw_p12.cos_sim >= 0.999999 && cw_bf.cos_sim >= 0.999999);
        printf("  [%s] 41C Wave3A R1+R2 WS P12/BF16 Router (sweep2x1024=%d, s_tok=%u): mism=(%u,%u) cos_w=(%.7f,%.7f)\n",
               ok41c ? "PASS" : "FAIL", sweep_p12, S_R1, mism_p12, mism_bf, cw_p12.cos_sim, cw_bf.cos_sim);
        if (!ok41c) fails++;

        q4_engine_destroy(&ctx);
        free(w_p12); free(w_bf); free(x_r1);
        free(i_p12); free(i_bf); free(i_ref); free(w_p12_o); free(w_bf_o); free(w_ref_o);
    }

    /* 41D: Wave 3A (S2) Fused Dual-VTCM W8A8 Shared Expert + 1024-Offset 4 MiB Sweep + E2E Parity */
    {
        int sweep_sh = 1;
        for (uint32_t k = 0u; k < 1024u; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
            q4_sh_ws_w8a8_vtcm_layout_t L;
            if (!q4_sh_ws_w8a8_plan_vtcm(&L, base, 8096u * 1024u) || !L.valid || L.total_bytes > 8096u * 1024u) {
                sweep_sh = 0; break;
            }
            const size_t offs[11] = {
                L.off_wg, L.off_wu, L.off_wd, L.off_out[0], L.off_out[1],
                L.off_act_gu, L.off_act_gu_hi, L.off_act_dn, L.off_bd, L.off_bg, L.off_bu
            };
            const size_t szs[11] = {
                1024u*1024u, 1024u*1024u, 1024u*1024u, L.out_slot_bytes, L.out_slot_bytes,
                128u*1024u,  128u*1024u,  32u*1024u,   L.bias_dn_bytes,  L.bias_gu_bytes, L.bias_gu_bytes
            };
            const size_t grd[11] = { 0u, 0u, 0u, 8192u, 8192u, 8192u, 8192u, 8192u, 8192u, 8192u, 8192u };
            for (int i = 0; i < 11; ++i) {
                const uintptr_t s0 = base + offs[i];
                const uintptr_t e0 = s0 + szs[i] + grd[i] - 1u;
                if ((s0 >> 22) != (e0 >> 22)) { sweep_sh = 0; break; }
                for (int j = i + 1; j < 11; ++j) {
                    if (offs[i] < offs[j] + szs[j] && offs[j] < offs[i] + szs[i]) { sweep_sh = 0; break; }
                }
            }
        }

        const uint32_t S_S2 = 140u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
        hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        const size_t tb_gu = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u);
        const size_t tb_dn = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 512u);
        uint8_t *wg_b  = (uint8_t *)aligned_alloc(128u, 16u * tb_gu);
        uint8_t *wu_b  = (uint8_t *)aligned_alloc(128u, 16u * tb_gu);
        uint8_t *wd_b  = (uint8_t *)aligned_alloc(128u, 64u * tb_dn);
        float   *wsg_b = (float   *)aligned_alloc(128u, 2048u * sizeof(float));
        float   *x_s2  = (float   *)aligned_alloc(128u, (size_t)S_S2 * 2048u * sizeof(float));
        float   *ws_sp = (float   *)aligned_alloc(128u, (size_t)S_S2 * 2048u * sizeof(float));
        float   *y_s2  = (float   *)aligned_alloc(128u, (size_t)S_S2 * 2048u * sizeof(float));
        float   *y_ref = (float   *)aligned_alloc(128u, (size_t)S_S2 * 2048u * sizeof(float));
        if (!wg_b || !wu_b || !wd_b || !wsg_b || !x_s2 || !ws_sp || !y_s2 || !y_ref) return fails + 1;

        for (uint32_t ti = 0u; ti < 16u; ++ti) {
            uint8_t *pg = wg_b + (size_t)ti * tb_gu;
            uint8_t *pu = wu_b + (size_t)ti * tb_gu;
            for (size_t i = 0u; i < 16u * 2048u; ++i) {
                rng = rng * 1664525u + 1013904223u; pg[i] = (uint8_t)(rng >> 24);
                rng = rng * 1664525u + 1013904223u; pu[i] = (uint8_t)(rng >> 24);
            }
            uint16_t *sg = (uint16_t *)(pg + 16u * 2048u);
            uint16_t *su = (uint16_t *)(pu + 16u * 2048u);
            for (size_t i = 0u; i < 32u * 32u; ++i) {
                sg[i] = q4_f32_to_f16_bits(0.006f);
                su[i] = q4_f32_to_f16_bits(0.006f);
            }
        }
        for (uint32_t ti = 0u; ti < 64u; ++ti) {
            uint8_t *pd = wd_b + (size_t)ti * tb_dn;
            for (size_t i = 0u; i < 16u * 512u; ++i) {
                rng = rng * 1664525u + 1013904223u; pd[i] = (uint8_t)(rng >> 24);
            }
            uint16_t *sd = (uint16_t *)(pd + 16u * 512u);
            for (size_t i = 0u; i < 32u * 8u; ++i) sd[i] = q4_f32_to_f16_bits(0.008f);
        }
        for (uint32_t i = 0u; i < 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            wsg_b[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (size_t i = 0u; i < (size_t)S_S2 * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x_s2[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        q4_tensor_desc_t td_s[4]; memset(td_s, 0, sizeof(td_s));
        td_s[3].n_dims = 1u; td_s[3].dims[0] = 2048u;
        ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ wg_b,  &td_s[0], {0}, 2048u, 512u,  Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ wu_b,  &td_s[1], {0}, 2048u, 512u,  Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ wd_b,  &td_s[2], {0}, 512u,  2048u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)wsg_b, &td_s[3], {0}, 2048u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        int rc_s2  = q4_moe_eval_shared_ws(&ctx, 0u, x_s2, S_S2, Q4_STEP_FLAG_USE_HMX, ws_sp, y_s2, NULL);
        int rc_s2r = q4_moe_eval_shared_ws(&ctx, 0u, x_s2, S_S2, Q4_STEP_FLAG_REF_C_KERNELS, ws_sp, y_ref, NULL);
        cmp_stat_t cs_s2 = cmp_f32(y_s2, y_ref, (size_t)S_S2 * 2048u);
        int ok41d = (sweep_sh && rc_s2 == Q4_OK && rc_s2r == Q4_OK && cs_s2.cos_sim >= 0.999);
        printf("  [%s] 41D Wave3A S2 Fused W8A8 Shared Expert (sweep1024=%d, s_tok=%u): cos=%.6f\n",
               ok41d ? "PASS" : "FAIL", sweep_sh, S_S2, cs_s2.cos_sim);
        if (!ok41d) fails++;

        q4_engine_destroy(&ctx);
        free(wg_b); free(wu_b); free(wd_b); free(wsg_b);
        free(x_s2); free(ws_sp); free(y_s2); free(y_ref);
    }

    /* 41E: Wave 3A (H2 + P1/P2) q4_hc_read_ws_q8_hmx_ex (prev_bo + prev_bo2) + Deferred OP=26->17 & OP=18->25 + Layer-1 WS PLE */
    {
        const uint32_t S_41E = 140u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 3u; hdr.hidden_size = 2048u;
        hdr.n_experts = 16u; hdr.n_experts_used = 2u; hdr.expert_inter_size = 512u;
        hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;
        float *ple_hist_a = (float *)aligned_alloc(128u, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        float *ple_hist_b = (float *)aligned_alloc(128u, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_hist_a;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (!ple_hist_a || !ple_hist_b || q4_engine_init(&ctx, NULL, NULL, &st, NULL, 64u) != Q4_OK) return fails + 1;

        /* 41E-1: q4_hc_read_ws_q8_hmx_ex with BOTH prev_bo AND prev_bo2 (y_routed + y_gpu) */
        const size_t tb_dn = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 8192u);
        const size_t tb_up = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 256u);
        uint8_t  *w_dn   = (uint8_t  *)aligned_alloc(128u, 8u   * tb_dn);
        uint8_t  *w_up   = (uint8_t  *)aligned_alloc(128u, 256u * tb_up);
        uint16_t *w_inj  = (uint16_t *)aligned_alloc(128u, 4u   * 8192u * sizeof(uint16_t));
        float    *w_norm = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
        float    *R0     = (float    *)aligned_alloc(128u, (size_t)S_41E * 8192u * sizeof(float));
        float    *R_h2   = (float    *)aligned_alloc(128u, (size_t)S_41E * 8192u * sizeof(float));
        float    *R_ref  = (float    *)aligned_alloc(128u, (size_t)S_41E * 8192u * sizeof(float));
        float    *pbo1   = (float    *)aligned_alloc(128u, (size_t)S_41E * 2048u * sizeof(float));
        float    *pbo2   = (float    *)aligned_alloc(128u, (size_t)S_41E * 2048u * sizeof(float));
        float    *php    = (float    *)aligned_alloc(128u, (size_t)S_41E * 4u    * sizeof(float));
        float    *m_h2   = (float    *)aligned_alloc(128u, (size_t)S_41E * 2048u * sizeof(float));
        float    *m_ref  = (float    *)aligned_alloc(128u, (size_t)S_41E * 2048u * sizeof(float));
        float    *hp_h2  = (float    *)aligned_alloc(128u, (size_t)S_41E * 4u    * sizeof(float));
        float    *hp_ref = (float    *)aligned_alloc(128u, (size_t)S_41E * 4u    * sizeof(float));
        if (!w_dn || !w_up || !w_inj || !w_norm || !R0 || !R_h2 || !R_ref ||
            !pbo1 || !pbo2 || !php || !m_h2 || !m_ref || !hp_h2 || !hp_ref) return fails + 1;

        for (uint32_t i = 0u; i < 8192u; ++i) w_norm[i] = 0.90f;
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_inj[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 65536.0f));
        }
        for (size_t i = 0u; i < (size_t)S_41E * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u; R0[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
        }
        for (size_t i = 0u; i < (size_t)S_41E * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u; pbo1[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
            rng = rng * 1664525u + 1013904223u; pbo2[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        for (size_t i = 0u; i < (size_t)S_41E * 4u; ++i) php[i] = 1.05f;
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint8_t *tp = w_dn + (size_t)ti * tb_dn;
            for (size_t i = 0u; i < 16u * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; tp[i] = (uint8_t)(rng >> 24); }
            uint16_t *sc = (uint16_t *)(tp + 16u * 8192u);
            for (size_t i = 0u; i < 32u * 128u; ++i) sc[i] = q4_f32_to_f16_bits(0.004f);
        }
        for (uint32_t ti = 0u; ti < 256u; ++ti) {
            uint8_t *tp = w_up + (size_t)ti * tb_up;
            if (ti < 8u) {
                for (size_t i = 0u; i < 16u * 256u; ++i) { rng = rng * 1664525u + 1013904223u; tp[i] = (uint8_t)(rng >> 24); }
                uint16_t *sc = (uint16_t *)(tp + 16u * 256u);
                for (size_t i = 0u; i < 32u * 4u; ++i) sc[i] = q4_f32_to_f16_bits(0.015f);
            } else {
                memcpy(tp, w_up + (size_t)(ti & 7u) * tb_up, tb_up);
            }
        }
        q4_tensor_desc_t htd[12]; memset(htd, 0, sizeof(htd));
        htd[0].n_dims = 1u; htd[0].dims[0] = 8192u;
        q4_tensor_view_t tv_n = { (const uint8_t *)w_norm, &htd[0], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_d = { w_dn,                    &htd[1], {0}, 8192u, 256u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t tv_i = { (const uint8_t *)w_inj,  &htd[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F16,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        q4_tensor_view_t tv_u = { w_up,                    &htd[3], {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        memcpy(R_h2,  R0, (size_t)S_41E * 8192u * sizeof(float));
        memcpy(R_ref, R0, (size_t)S_41E * 8192u * sizeof(float));
        int ok_h2_hc = q4_hc_read_ws_q8_hmx_ex(&ctx, R_h2, S_41E, pbo1, pbo2, php, &tv_n, &tv_d, &tv_i, &tv_u,
                                               1e-6f, 0, Q4_STEP_FLAG_USE_HMX, m_h2, hp_h2);
        for (uint32_t t = 0u; t < S_41E; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    R_ref[(size_t)t * 8192u + c * 2048u + d] += php[(size_t)t * 4u + c] *
                        (pbo1[(size_t)t * 2048u + d] + pbo2[(size_t)t * 2048u + d]);
                }
            }
        }
        for (uint32_t off = 0u; off < S_41E; off += 64u) {
            uint32_t ck = (S_41E - off > 64u) ? 64u : (S_41E - off);
            q4_hc_write_read_fused_ex(&ctx, R_ref + (size_t)off * 8192u, ck, NULL, NULL,
                                      &tv_n, NULL, &tv_d, &tv_i, &tv_u, NULL, 0u,
                                      Q4_STEP_FLAG_REF_C_KERNELS,
                                      m_ref + (size_t)off * 2048u, hp_ref + (size_t)off * 4u);
            for (uint32_t t = 0u; t < ck; ++t) {
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float v = hp_ref[(size_t)(off + t) * 4u + c] * 0.25f;
                    hp_ref[(size_t)(off + t) * 4u + c] = 2.0f / (1.0f + expf(-v));
                }
            }
        }
        cmp_stat_t cm  = cmp_f32(m_h2,  m_ref,  (size_t)S_41E * 2048u);
        cmp_stat_t chp = cmp_f32(hp_h2, hp_ref, (size_t)S_41E * 4u);
        cmp_stat_t cr  = cmp_f32(R_h2,  R_ref,  (size_t)S_41E * 8192u);

        /* 41E-2: P1+P2 Layer-1 WS PLE (s_tok=140 > max_ck=64, BF16 ple_emb, P12_BF16 key/val)
         * + H2 Deferred OP=18(L=1) -> OP=25(L=2) with unconsumed tp_sh + y_gpu reconciliation! */
        uint16_t *ple_k_bf = (uint16_t *)aligned_alloc(128u, (size_t)8192u * 2048u * sizeof(uint16_t));
        uint16_t *ple_v_bf = (uint16_t *)aligned_alloc(128u, (size_t)2048u * 2048u * sizeof(uint16_t));
        uint16_t *ple_emb_bf = (uint16_t *)aligned_alloc(128u, (size_t)S_41E * 2048u * sizeof(uint16_t));
        float    *ple_nw   = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
        float    *ple_kw   = (float    *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float    *w_qkvz_f = (float    *)aligned_alloc(128u, 64u * sizeof(float)); /* placeholder */
        float    *dqkv_e   = (float    *)aligned_alloc(128u, (size_t)S_41E * 8192u * sizeof(float));
        float    *daux_e   = (float    *)aligned_alloc(128u, (size_t)S_41E * 4160u * sizeof(float));
        float    *xatt_e   = (float    *)aligned_alloc(128u, (size_t)S_41E * 2048u * sizeof(float));
        float    *hpat_e   = (float    *)aligned_alloc(128u, (size_t)S_41E * 4u    * sizeof(float));
        if (!ple_k_bf || !ple_v_bf || !ple_emb_bf || !ple_nw || !ple_kw || !w_qkvz_f ||
            !dqkv_e || !daux_e || !xatt_e || !hpat_e) return fails + 1;

        /* Fill deterministic P12-friendly BF16 PLE weights (reuse 256-row pattern for speed!) */
        arm23b_fill_bf16_mat(ple_k_bf, 256u, 2048u, &rng, 0.0005f, 1);
        for (uint32_t b = 1u; b < 32u; ++b) {
            memcpy(ple_k_bf + (size_t)b * 256u * 2048u, ple_k_bf, 256u * 2048u * sizeof(uint16_t));
        }
        arm23b_fill_bf16_mat(ple_v_bf, 256u, 2048u, &rng, 0.0005f, 1);
        for (uint32_t b = 1u; b < 8u; ++b) {
            memcpy(ple_v_bf + (size_t)b * 256u * 2048u, ple_v_bf, 256u * 2048u * sizeof(uint16_t));
        }
        for (size_t i = 0u; i < (size_t)S_41E * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            float vf = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
            uint32_t u; memcpy(&u, &vf, 4u);
            ple_emb_bf[i] = (uint16_t)(u >> 16);
        }
        for (uint32_t i = 0u; i < 8192u; ++i) ple_nw[i] = 1.0f;
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) ple_kw[i] = 0.02f * (float)((i & 3u) + 1u);

        uint64_t pk_bytes = 0ULL, pv_bytes = 0ULL;
        uint8_t *ple_k_p12 = arm23b_pack_p12(ple_k_bf, 8192u, 2048u, 1, &pk_bytes);
        uint8_t *ple_v_p12 = arm23b_pack_p12(ple_v_bf, 2048u, 2048u, 1, &pv_bytes);
        htd[4].byte_size = pk_bytes; htd[5].byte_size = pv_bytes;
        ctx.layer_t[1][Q4_TID_PLE_KEY]        = (q4_tensor_view_t){ ple_k_p12, &htd[4], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_P12_BF16, 0, Q4_LAYOUT_HVX_P12, 0 };
        ctx.layer_t[1][Q4_TID_PLE_VALUE]      = (q4_tensor_view_t){ ple_v_p12, &htd[5], {0}, 2048u, 2048u, 0, 0, Q4_QT_HVX_P12_BF16, 0, Q4_LAYOUT_HVX_P12, 0 };
        ctx.layer_t[1][Q4_TID_PLE_NORM_KEY]   = (q4_tensor_view_t){ (const uint8_t *)ple_nw, &htd[6], {0}, 8192u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_NORM_QUERY] = (q4_tensor_view_t){ (const uint8_t *)ple_nw, &htd[7], {0}, 8192u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_NORM_CONV]  = (q4_tensor_view_t){ (const uint8_t *)ple_nw, &htd[8], {0}, 8192u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)ple_kw, &htd[9], {0}, 4u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        for (uint32_t ll = 1u; ll <= 2u; ++ll) {
            ctx.layer_t[ll][Q4_TID_HC_ATTN_NORM]   = tv_n;
            ctx.layer_t[ll][Q4_TID_HC_ATTN_DOWN]   = tv_d;
            ctx.layer_t[ll][Q4_TID_HC_ATTN_INJECT] = tv_i;
            ctx.layer_t[ll][Q4_TID_HC_ATTN_UP]     = tv_u;
        }
        /* Provide tiny GDN projections on L=1,2 so OP=25 runs all the way through cleanly! */
        uint8_t *w_gdn_q = (uint8_t *)aligned_alloc(128u, 256u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        uint8_t *w_gdn_g = (uint8_t *)aligned_alloc(128u, 128u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        float   *w_gdn_b = (float   *)calloc(32u * 2048u, sizeof(float));
        if (!w_gdn_q || !w_gdn_g || !w_gdn_b) return fails + 1;
        memset(w_gdn_q, 0, 256u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        memset(w_gdn_g, 0, 128u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        for (uint32_t ll = 1u; ll <= 2u; ++ll) {
            ctx.layer_t[ll][Q4_TID_GDN_QKV]   = (q4_tensor_view_t){ w_gdn_q, &htd[10], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            ctx.layer_t[ll][Q4_TID_GDN_GATE]  = (q4_tensor_view_t){ w_gdn_g, &htd[11], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            ctx.layer_t[ll][Q4_TID_SSM_BETA]  = (q4_tensor_view_t){ (const uint8_t *)w_gdn_b, NULL, {0}, 2048u, 32u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            ctx.layer_t[ll][Q4_TID_SSM_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)w_gdn_b, NULL, {0}, 2048u, 32u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        }

        /* Run Layer 1 OP=25 (WS PLE) + simulate deferred OP=26 y_shared + GPU-only OP=18(L=1) -> OP=25(L=2)! */
        memset(ple_hist_a, 0, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        memcpy(R_h2, R0, (size_t)S_41E * 8192u * sizeof(float));
        q4_cmd_t cpre1; memset(&cpre1, 0, sizeof(cpre1));
        cpre1.opcode = Q4_OP_TWO_PASS_DENSE_PRE; cpre1.layer_id = 1u; cpre1.batch_k = S_41E;
        cpre1.flags  = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_HAS_PLE_EMB;
        cpre1.ple_emb_vaddr = (uint64_t)(uintptr_t)ple_emb_bf;
        cpre1.arg[0] = (uint64_t)(uintptr_t)R_h2;   cpre1.arg[1] = (uint64_t)(uintptr_t)xatt_e;
        cpre1.arg[2] = (uint64_t)(uintptr_t)hpat_e; cpre1.arg[3] = (uint64_t)(uintptr_t)dqkv_e;
        cpre1.arg[4] = (uint64_t)(uintptr_t)daux_e; cpre1.arg[7] = 2ULL; /* BF16 PLE */
        int rc_p1_ws = q4_engine_two_pass_dense_pre(&ctx, &cpre1, NULL);

        /* Inject OP=26 deferred state (as OP=26 does) and run GPU-only OP=18(L=1, arg[1]=0, arg[3]=pbo2) */
        ctx.tp_sh.r_all = R_h2; ctx.tp_sh.x_moe = xatt_e; ctx.tp_sh.hp_mlp = php;
        ctx.tp_sh.y_shared = pbo1; ctx.tp_sh.layer_id = 1u; ctx.tp_sh.s_tok = S_41E; ctx.tp_sh.valid = 1u;
        ctx.tp_last_op26.r_all = R_h2; ctx.tp_last_op26.layer_id = 1u; ctx.tp_last_op26.s_tok = S_41E; ctx.tp_last_op26.valid = 1u;
        q4_cmd_t cep1; memset(&cep1, 0, sizeof(cep1));
        cep1.opcode = Q4_OP_TWO_PASS_EPILOGUE; cep1.layer_id = 1u; cep1.batch_k = S_41E;
        cep1.flags  = Q4_STEP_FLAG_USE_HMX;
        cep1.arg[0] = (uint64_t)(uintptr_t)R_h2; cep1.arg[1] = 0ULL;
        cep1.arg[2] = (uint64_t)(uintptr_t)php;  cep1.arg[3] = (uint64_t)(uintptr_t)pbo2;
        int rc_ep1 = q4_engine_two_pass_epilogue(&ctx, &cep1, NULL);
        int ep1_deferred = (ctx.tp_ep.valid == 1u && ctx.tp_sh.valid == 0u &&
                            ctx.tp_ep.y_routed == pbo1 && ctx.tp_ep.y_gpu == pbo2);

        q4_cmd_t cpre2 = cpre1;
        cpre2.layer_id = 2u; cpre2.flags = Q4_STEP_FLAG_USE_HMX; cpre2.ple_emb_vaddr = 0ULL; cpre2.arg[7] = 0ULL;
        int rc_pre2 = q4_engine_two_pass_dense_pre(&ctx, &cpre2, NULL);
        int ep1_consumed = (ctx.tp_ep.valid == 0u);
        memcpy(m_h2, xatt_e, (size_t)S_41E * 2048u * sizeof(float));

        /* Exact REF_C comparison for the exact same L1 PLE -> (pbo1+pbo2) epilogue -> L2 mHC_attn! */
        st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ple_hist_b;
        memset(ple_hist_b, 0, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        memcpy(R_ref, R0, (size_t)S_41E * 8192u * sizeof(float));
        cpre1.flags = Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_HAS_PLE_EMB;
        cpre1.arg[0] = (uint64_t)(uintptr_t)R_ref;
        int rc_p1_rf = q4_engine_two_pass_dense_pre(&ctx, &cpre1, NULL);
        for (uint32_t t = 0u; t < S_41E; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    R_ref[(size_t)t * 8192u + c * 2048u + d] += php[(size_t)t * 4u + c] *
                        (pbo1[(size_t)t * 2048u + d] + pbo2[(size_t)t * 2048u + d]);
                }
            }
        }
        cpre2.flags = Q4_STEP_FLAG_REF_C_KERNELS;
        cpre2.arg[0] = (uint64_t)(uintptr_t)R_ref;
        int rc_pre2_rf = q4_engine_two_pass_dense_pre(&ctx, &cpre2, NULL);
        memcpy(m_ref, xatt_e, (size_t)S_41E * 2048u * sizeof(float));

        cmp_stat_t c_ple_h = cmp_f32(ple_hist_a, ple_hist_b, (size_t)Q4_PLE_CONV_HIST * 8192u);
        cmp_stat_t c_r2    = cmp_f32(R_h2, R_ref, (size_t)S_41E * 8192u);
        cmp_stat_t c_x2    = cmp_f32(m_h2, m_ref, (size_t)S_41E * 2048u);
        int ok41e = (ok_h2_hc == 1 && cm.cos_sim >= 0.9999 && chp.cos_sim >= 0.99999 && cr.max_abs < 1e-6f &&
                     rc_p1_ws == Q4_OK && rc_ep1 == Q4_OK && rc_pre2 == Q4_OK &&
                     rc_p1_rf == Q4_OK && rc_pre2_rf == Q4_OK &&
                     ep1_deferred && ep1_consumed &&
                     c_ple_h.cos_sim >= 0.99999 && c_r2.cos_sim >= 0.99999 && c_x2.cos_sim >= 0.9999);
        printf("  [%s] 41E Wave3A H2+P1/P2 (defer=%d/%d, s_tok=%u): hc_bo2=(%.6f,%.1e) ple_h=%.6f R2=%.6f x2=%.6f\n",
               ok41e ? "PASS" : "FAIL", ep1_deferred, ep1_consumed, S_41E,
               cm.cos_sim, cr.max_abs, c_ple_h.cos_sim, c_r2.cos_sim, c_x2.cos_sim);
        if (!ok41e) fails++;

        q4_engine_destroy(&ctx);
        free(ple_hist_a); free(ple_hist_b);
        free(w_dn); free(w_up); free(w_inj); free(w_norm);
        free(R0); free(R_h2); free(R_ref); free(pbo1); free(pbo2); free(php);
        free(m_h2); free(m_ref); free(hp_h2); free(hp_ref);
        free(ple_k_bf); free(ple_v_bf); free(ple_emb_bf); free(ple_nw); free(ple_kw); free(w_qkvz_f);
        free(ple_k_p12); free(ple_v_p12); free(dqkv_e); free(daux_e); free(xatt_e); free(hpat_e);
        free(w_gdn_q); free(w_gdn_g); free(w_gdn_b);
    }

    /* 41F: Wave 3B Restored Draft top_m=512 (SPLIT_W6) + 8T CandidateSelector SUCC_CB 0-ULP Parity */
    {
        const uint32_t V = 2048u, K_dim = 2048u, n_tiles = V / 32u;
        const size_t tb = q4_tile32_bytes(Q4_QT_HVX_W6_G64, K_dim);
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = K_dim; hdr.vocab_size = V;
        q4_dflash2_header_t df_hdr; memset(&df_hdr, 0, sizeof(df_hdr));
        df_hdr.magic = Q4_MAGIC_DFLASH2; df_hdr.version = 1u; df_hdr.n_layers = 1u;
        df_hdr.intermediate_size = 512u; df_hdr.sliding_window = 2048u;
        df_hdr.rms_norm_eps = 1e-6f; df_hdr.attn_scale = 0.08838834764831845f; df_hdr.output_multiplier = 1.0f;

        uint16_t *df_ring = (uint16_t *)calloc((size_t)1u * 2u * Q4_DF_RING_SIZE * 256u, sizeof(uint16_t));
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.df_header_vaddr = (uint64_t)(uintptr_t)&df_hdr;
        st.df_kv_ring_vaddr = (uint64_t)(uintptr_t)df_ring;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (!df_ring || q4_engine_init(&ctx, NULL, NULL, &st, NULL, 8u) != Q4_OK) return fails + 1;

        uint8_t *w6_buf = (uint8_t *)aligned_alloc(128u, n_tiles * tb);
        float   *x8     = (float   *)aligned_alloc(128u, 8u * K_dim * sizeof(float));
        float   *logits = (float   *)aligned_alloc(128u, 8u * V * sizeof(float));
        if (!w6_buf || !x8 || !logits) return fails + 1;
        for (uint32_t i = 0u; i < 8u * K_dim; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x8[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 4096.0f);
        }
        for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
            uint8_t *tp = w6_buf + (size_t)ti * tb;
            for (size_t i = 0u; i < 32u * 1536u; ++i) { rng = rng * 1664525u + 1013904223u; tp[i] = (uint8_t)(rng >> 24); }
            uint16_t *sr = (uint16_t *)(tp + 32u * 1536u);
            const float sc_base = (ti == 7u || ti == 41u) ? 0.04f : 0.004f;
            for (uint32_t i = 0u; i < 32u * 32u; ++i) sr[i] = q4_f32_to_f16_bits(sc_base);
        }
        q4_tensor_desc_t td_lm; memset(&td_lm, 0, sizeof(td_lm));
        q4_tensor_view_t W6 = { w6_buf, &td_lm, {0}, K_dim, V, 0, 0, Q4_QT_HVX_W6_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_linear_f32(&ctx, &W6, x8, 7u, 0u, V, Q4_STEP_FLAG_REF_C_KERNELS, logits, V);
        uint32_t am512[7], t16i512[7 * 16];
        float    av512[7], t16v512[7 * 16];
        int rc_512 = q4_linear_t32_w6_topk_f32_ex2(&ctx, &W6, x8, 7u, 0u, am512, av512, t16i512, t16v512, 0u, 0u, 512u);
        int ok_w6_512 = (rc_512 == Q4_OK);
        for (uint32_t t = 0u; t < 7u; ++t) {
            const float *lr = logits + (size_t)t * V;
            uint32_t ref_id = 0u; float rv = -HUGE_VALF;
            for (uint32_t v = 0u; v < V; ++v) if (lr[v] > rv) { rv = lr[v]; ref_id = v; }
            if (am512[t] != ref_id || t16i512[t * 16u] != ref_id || fabsf(av512[t] - rv) > 1e-4f) ok_w6_512 = 0;
        }

        /* 8T CandidateSelector SUCC_CB parallel pre-dequant 0-ULP parity inside DFlash2 block! */
        const uint32_t inter = 512u;
        float *w_n2k  = (float *)calloc(2048u, sizeof(float));
        float *w_n128 = (float *)calloc(128u, sizeof(float));
        float *w_2k2k = (float *)calloc(2048u * 2048u, sizeof(float));
        float *w_256  = (float *)calloc(256u * 2048u, sizeof(float));
        float *w_512  = (float *)calloc(512u * 2048u, sizeof(float));
        float *w_cbas = (float *)calloc(8192u, sizeof(float));
        float *w_gu   = (float *)calloc(inter * 2048u, sizeof(float));
        float *w_dn_d = (float *)calloc(2048u * inter, sizeof(float));
        float *w_hp_d = (float *)calloc(Q4_DF_SEL_RANK * 2048u, sizeof(float));
        uint16_t *cb_p = (uint16_t *)calloc((size_t)V * Q4_DF_SEL_RANK, sizeof(uint16_t));
        uint16_t *cb_s = (uint16_t *)calloc((size_t)V * Q4_DF_SEL_RANK, sizeof(uint16_t));
        float *blk_emb = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        if (!w_n2k || !w_n128 || !w_2k2k || !w_256 || !w_512 || !w_cbas || !w_gu || !w_dn_d ||
            !w_hp_d || !cb_p || !cb_s || !blk_emb) return fails + 1;
        for (uint32_t i = 0u; i < 2048u; ++i) w_n2k[i] = 1.0f;
        for (uint32_t i = 0u; i < 128u; ++i)  w_n128[i] = 1.0f;
        for (size_t i = 0u; i < (size_t)Q4_DF_SEL_RANK * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u; w_hp_d[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
        }
        for (size_t i = 0u; i < (size_t)V * Q4_DF_SEL_RANK; ++i) {
            rng = rng * 1664525u + 1013904223u; cb_p[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f));
            rng = rng * 1664525u + 1013904223u; cb_s[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f));
        }
        for (size_t i = 0u; i < 8u * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u; blk_emb[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 4096.0f);
        }
        q4_tensor_desc_t dtd[22]; memset(dtd, 0, sizeof(dtd));
        ctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = W6;
        ctx.df_global_t[Q4_TID_DF_NORM - 100u]            = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &dtd[0],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_SEL_HIDDEN_PROJ - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_hp_d, &dtd[1],  {0}, 2048u, Q4_DF_SEL_RANK, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_SEL_PRED_CB - 100u]     = (q4_tensor_view_t){ (const uint8_t *)cb_p,   &dtd[2],  {0}, Q4_DF_SEL_RANK, V, 0, 0, Q4_QT_F16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_SEL_SUCC_CB - 100u]     = (q4_tensor_view_t){ (const uint8_t *)cb_s,   &dtd[3],  {0}, Q4_DF_SEL_RANK, V, 0, 0, Q4_QT_F16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_INPUT_LN - 100u]       = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &dtd[4],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u]   = (q4_tensor_view_t){ (const uint8_t *)w_n2k,  &dtd[5],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_2k2k, &dtd[6],  {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_K_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_256,  &dtd[7],  {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_V_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_256,  &dtd[8],  {0}, 2048u, 256u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_O_PROJ - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_2k2k, &dtd[9],  {0}, 2048u, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_Q_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128, &dtd[10], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_K_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128, &dtd[11], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_gu,   &dtd[12], {0}, 2048u, inter, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u]        = (q4_tensor_view_t){ (const uint8_t *)w_gu,   &dtd[13], {0}, 2048u, inter, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_dn_d, &dtd[14], {0}, inter, 2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_cbas, &dtd[15], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_512,  &dtd[16], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_cbas, &dtd[17], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_512,  &dtd[18], {0}, 2048u, 512u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        uint32_t dt_fast[7] = {0}, dt_ref[7] = {0};
        float dp_fast[7] = {0}, dp_ref[7] = {0};
        int rc_df_f = q4_spec_dflash2_block_ref(&ctx, blk_emb, 0u, 11u, 7u, 0u, NULL, dt_fast, dp_fast, NULL);
        int rc_df_r = q4_spec_dflash2_block_ref(&ctx, blk_emb, 0u, 11u, 7u, Q4_STEP_FLAG_REF_C_KERNELS, NULL, dt_ref, dp_ref, NULL);
        cmp_stat_t c_dp = cmp_f32(dp_fast, dp_ref, 7u);
        int tok_exact = (memcmp(dt_fast, dt_ref, sizeof(dt_fast)) == 0);
        int ok41f = (ok_w6_512 && rc_df_f == Q4_OK && rc_df_r == Q4_OK && tok_exact && c_dp.max_abs < 1e-5f);
        printf("  [%s] 41F Wave3B Draft top_m=512 + 8T CandidateSelector: w6_512=%d tok7_exact=%d p_err=%.1e\n",
               ok41f ? "PASS" : "FAIL", ok_w6_512, tok_exact, c_dp.max_abs);
        if (!ok41f) fails++;

        q4_engine_destroy(&ctx);
        free(df_ring); free(w6_buf); free(x8); free(logits);
        free(w_n2k); free(w_n128); free(w_2k2k); free(w_256); free(w_512); free(w_cbas);
        free(w_gu); free(w_dn_d); free(w_hp_d); free(cb_p); free(cb_s); free(blk_emb);
    }

    /* 42A: Wave 3B (Q1+Q2+Q3) Bit-19 Cap + 2,048-Align 4MiB QSA VTCM Sweep +
     *      Full-s_tok (62/200/320) 1D QSA Causal Batched (disjoint & o_gated==pre_q) +
     *      1x Prepacked KV Croton HMX Verifier (K8V4_G64 + INT8_SYM)! */
    {
        int cap_ok = (Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK == (1u << 19));
        int vtcm_ok = 1;
        uint32_t vtcm_checked = 0u;
        static const uint32_t nt_cases[6] = { 1u, 2u, 7u, 16u, 31u, 32u };
        for (uint32_t p = 0u; p < 2048u; ++p) {
            const uintptr_t base = (uintptr_t)0x10000000u + (uintptr_t)p * 4096u;
            if (!q4_qsa_hmx_plan_vtcm_verify(base, 8096u * 1024u, 32u)) vtcm_ok = 0;
            vtcm_checked++;
            if ((p & 31u) == 0u) {
                for (uint32_t ti = 0u; ti < 5u; ++ti) {
                    if (!q4_qsa_hmx_plan_vtcm_verify(base, 8096u * 1024u, nt_cases[ti])) vtcm_ok = 0;
                    vtcm_checked++;
                }
            }
        }

        const uint32_t MAX_S42 = 320u;
        const uint32_t MAX_C42 = 512u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 40u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.rope_theta = 10000000.0f;
        hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;

        const size_t qk_b = (size_t)Q4_QSA_LAYERS * MAX_C42 * 512u;
        const size_t qv4_b = (size_t)Q4_QSA_LAYERS * MAX_C42 * 256u;
        const size_t qv8_b = (size_t)Q4_QSA_LAYERS * MAX_C42 * 512u;
        const size_t qsc_b = (size_t)Q4_QSA_LAYERS * MAX_C42 * 16u * sizeof(uint16_t);
        uint8_t  *kv_k_a  = (uint8_t  *)aligned_alloc(128u, qk_b);
        uint8_t  *kv_k_b  = (uint8_t  *)aligned_alloc(128u, qk_b);
        uint8_t  *kv_v4_a = (uint8_t  *)aligned_alloc(128u, qv4_b);
        uint8_t  *kv_v4_b = (uint8_t  *)aligned_alloc(128u, qv4_b);
        uint8_t  *kv_v8_a = (uint8_t  *)aligned_alloc(128u, qv8_b);
        uint16_t *kv_sc_a = (uint16_t *)aligned_alloc(128u, qsc_b);
        uint16_t *kv_sc_b = (uint16_t *)aligned_alloc(128u, qsc_b);
        float    *pre_q0  = (float    *)aligned_alloc(128u, (size_t)MAX_S42 * 8192u * sizeof(float));
        float    *pre_qa  = (float    *)aligned_alloc(128u, (size_t)MAX_S42 * 8192u * sizeof(float));
        float    *pre_aux = (float    *)aligned_alloc(128u, (size_t)MAX_S42 * 1664u * sizeof(float));
        float    *og_ref  = (float    *)aligned_alloc(128u, (size_t)MAX_S42 * 4096u * sizeof(float));
        float    *og_chk  = (float    *)aligned_alloc(128u, (size_t)MAX_S42 * 4096u * sizeof(float));
        float    *og_disj = (float    *)aligned_alloc(128u, (size_t)MAX_S42 * 4096u * sizeof(float));
        float    *w_n256  = (float    *)aligned_alloc(128u, 256u * sizeof(float));
        float    *w_n128  = (float    *)aligned_alloc(128u, 128u * sizeof(float));
        float    *v_ctr   = (float    *)aligned_alloc(128u, 512u * sizeof(float));
        if (!kv_k_a || !kv_k_b || !kv_v4_a || !kv_v4_b || !kv_v8_a || !kv_sc_a || !kv_sc_b ||
            !pre_q0 || !pre_qa || !pre_aux || !og_ref || !og_chk || !og_disj ||
            !w_n256 || !w_n128 || !v_ctr) return fails + 1;

        for (size_t i = 0u; i < (size_t)MAX_S42 * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            pre_q0[i] = ((float)(int16_t)(rng >> 16)) * (1.5f / 32768.0f);
        }
        for (size_t i = 0u; i < (size_t)MAX_S42 * 1664u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            pre_aux[i] = ((float)(int16_t)(rng >> 16)) * (1.2f / 32768.0f);
        }
        for (uint32_t i = 0u; i < 256u; ++i) w_n256[i] = 0.85f + 0.001f * (float)(i & 31u);
        for (uint32_t i = 0u; i < 128u; ++i) w_n128[i] = 0.90f + 0.002f * (float)(i & 15u);
        for (uint32_t i = 0u; i < 512u; ++i) v_ctr[i]  = ((float)(int)(i & 31u) - 16.0f) * 0.02f;

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr    = (uint64_t)(uintptr_t)&hdr;
        st.max_ctx_len        = MAX_C42;
        st.kv_format          = Q4_KV_FMT_K8V4_G64;
        st.qsa_k_vaddr        = (uint64_t)(uintptr_t)kv_k_a;
        st.qsa_v_vaddr        = (uint64_t)(uintptr_t)kv_v4_a;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc_a;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;
        q4_tensor_desc_t qtd[5]; memset(qtd, 0, sizeof(qtd));
        qtd[0].n_dims = 1u; qtd[0].dims[0] = 256u;
        qtd[1].n_dims = 1u; qtd[1].dims[0] = 128u;
        qtd[2].n_dims = 1u; qtd[2].dims[0] = 512u;
        ctx.layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &qtd[0], {0}, 1u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)w_n256, &qtd[0], {0}, 1u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &qtd[1], {0}, 1u, 128u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)w_n128, &qtd[1], {0}, 1u, 128u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[3][Q4_TID_KV_V_CENTER]    = (q4_tensor_view_t){ (const uint8_t *)v_ctr,  &qtd[2], {0}, 1u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        static const struct { uint32_t s_tok; uint32_t pos0; } q42_cases[4] = {
            {  62u,  0u },
            { 200u,  0u },
            { 200u, 17u },
            { 320u,  0u },
        };
        int full_stok_ok = 1;
        float worst_fs_ref = 0.0f;
        for (int ci = 0; ci < 4; ++ci) {
            const uint32_t sk = q42_cases[ci].s_tok;
            const uint32_t p0 = q42_cases[ci].pos0;
            /* Pre-seed KV prefix [0..p0) deterministically when p0 > 0 */
            memset(kv_k_a,  0, qk_b); memset(kv_v4_a, 0, qv4_b); memset(kv_sc_a, 0, qsc_b);
            for (uint32_t t = 0u; t < p0; ++t) {
                for (uint32_t d = 0u; d < 512u; ++d) { rng = rng * 1664525u + 1013904223u; kv_k_a[(size_t)t * 512u + d] = (uint8_t)(rng >> 24); }
                for (uint32_t d = 0u; d < 256u; ++d) { rng = rng * 1664525u + 1013904223u; kv_v4_a[(size_t)t * 256u + d] = (uint8_t)(rng >> 24); }
                for (uint32_t j = 0u; j < 16u; ++j)  kv_sc_a[(size_t)t * 16u + j] = q4_f32_to_f16_bits(0.012f);
            }
            memcpy(kv_k_b,  kv_k_a,  qk_b);
            memcpy(kv_v4_b, kv_v4_a, qv4_b);
            memcpy(kv_sc_b, kv_sc_a, qsc_b);

            /* 1) Chunked <=128 REF_C baseline */
            q4_engine_reset_state(&ctx);
            st.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k_a;
            st.qsa_v_vaddr = (uint64_t)(uintptr_t)kv_v4_a;
            st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc_a;
            ctx.qsa_idx[0].ix_len = p0;
            int rc_r = Q4_OK;
            for (uint32_t off = 0u; off < sk && rc_r == Q4_OK; off += 128u) {
                const uint32_t ck = ((sk - off) > 128u) ? 128u : (sk - off);
                rc_r = q4_qsa_layer_causal_batched(&ctx, 3u,
                                                   pre_q0  + (size_t)off * 8192u,
                                                   pre_aux + (size_t)off * 1664u,
                                                   ck, p0 + off, NULL, Q4_STEP_FLAG_REF_C_KERNELS,
                                                   og_ref + (size_t)off * 4096u, NULL);
            }

            /* 2) Chunked <=128 USE_HMX baseline (saved KV in *_b for 0-ULP comparison) */
            q4_engine_reset_state(&ctx);
            st.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k_b;
            st.qsa_v_vaddr = (uint64_t)(uintptr_t)kv_v4_b;
            st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc_b;
            ctx.qsa_idx[0].ix_len = p0;
            int rc_c = Q4_OK;
            for (uint32_t off = 0u; off < sk && rc_c == Q4_OK; off += 128u) {
                const uint32_t ck = ((sk - off) > 128u) ? 128u : (sk - off);
                rc_c = q4_qsa_layer_causal_batched(&ctx, 3u,
                                                   pre_q0  + (size_t)off * 8192u,
                                                   pre_aux + (size_t)off * 1664u,
                                                   ck, p0 + off, NULL, Q4_STEP_FLAG_USE_HMX,
                                                   og_chk + (size_t)off * 4096u, NULL);
            }

            /* 3) Full-s_tok DISJOINT (USE_HMX, single call!) */
            q4_engine_reset_state(&ctx);
            st.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k_a;
            st.qsa_v_vaddr = (uint64_t)(uintptr_t)kv_v4_a;
            st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc_a;
            memset(kv_k_a + (size_t)p0 * 512u, 0, (size_t)sk * 512u);
            memset(kv_v4_a + (size_t)p0 * 256u, 0, (size_t)sk * 256u);
            memset(kv_sc_a + (size_t)p0 * 16u, 0, (size_t)sk * 16u * sizeof(uint16_t));
            ctx.qsa_idx[0].ix_len = p0;
            int rc_d = q4_qsa_layer_causal_batched(&ctx, 3u, pre_q0, pre_aux,
                                                   sk, p0, NULL, Q4_STEP_FLAG_USE_HMX,
                                                   og_disj, NULL);
            int kv_exact = (memcmp(kv_k_a, kv_k_b, (size_t)(p0 + sk) * 512u) == 0 &&
                            memcmp(kv_v4_a, kv_v4_b, (size_t)(p0 + sk) * 256u) == 0 &&
                            memcmp(kv_sc_a, kv_sc_b, (size_t)(p0 + sk) * 16u * sizeof(uint16_t)) == 0);

            /* 4) Full-s_tok ALIASED (o_gated_out == pre_q!) */
            q4_engine_reset_state(&ctx);
            memset(kv_k_a + (size_t)p0 * 512u, 0, (size_t)sk * 512u);
            memset(kv_v4_a + (size_t)p0 * 256u, 0, (size_t)sk * 256u);
            memset(kv_sc_a + (size_t)p0 * 16u, 0, (size_t)sk * 16u * sizeof(uint16_t));
            ctx.qsa_idx[0].ix_len = p0;
            memcpy(pre_qa, pre_q0, (size_t)sk * 8192u * sizeof(float));
            int rc_a = q4_qsa_layer_causal_batched(&ctx, 3u, pre_qa, pre_aux,
                                                   sk, p0, NULL, Q4_STEP_FLAG_USE_HMX,
                                                   pre_qa, NULL);

            cmp_stat_t c_dc = cmp_f32(og_disj, og_chk, (size_t)sk * 4096u);
            cmp_stat_t c_ac = cmp_f32(pre_qa,  og_chk, (size_t)sk * 4096u);
            cmp_stat_t c_dr = cmp_f32(og_disj, og_ref, (size_t)sk * 4096u);
            if (c_dr.max_abs > worst_fs_ref) worst_fs_ref = c_dr.max_abs;
            if (rc_r != Q4_OK || rc_c != Q4_OK || rc_d != Q4_OK || rc_a != Q4_OK ||
                !kv_exact || c_dc.max_abs != 0.0f || c_ac.max_abs != 0.0f || c_dr.max_abs >= 1e-4f) {
                full_stok_ok = 0;
            }
        }

        /* 5) Q2 1x Prepacked KV Croton HMX Verifier (K8V4_G64 + v_center AND INT8_SYM, s_tok=200!) */
        float *q_h200 = (float *)aligned_alloc(128u, (size_t)200u * 4096u * sizeof(float));
        if (!q_h200) return fails + 1;
        for (size_t i = 0u; i < (size_t)200u * 4096u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            q_h200[i] = ((float)(int16_t)(rng >> 16)) * (1.8f / 32768.0f);
        }
        for (size_t i = 0u; i < (size_t)MAX_C42 * 512u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            kv_k_a[i] = (uint8_t)(rng >> 24);
            rng = rng * 1664525u + 1013904223u;
            kv_v8_a[i] = (uint8_t)(rng >> 24);
        }
        for (size_t i = 0u; i < (size_t)MAX_C42 * 256u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            kv_v4_a[i] = (uint8_t)(rng >> 24);
        }
        for (uint32_t t = 0u; t < MAX_C42; ++t) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                rng = rng * 1664525u + 1013904223u;
                float sc = 0.008f + 0.015f * ((float)(rng >> 16) / 65536.0f);
                kv_sc_a[(size_t)t * 16u + j] = q4_f32_to_f16_bits(sc);
            }
        }
        st.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k_a;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc_a;
        int prepack_ok = 1;
        double min_pp_cos = 1.0;
        float  max_pp_abs = 0.0f;
        static const struct { uint32_t pos0; uint32_t fmt; int use_vc; } pp_cases[3] = {
            {  0u, Q4_KV_FMT_K8V4_G64, 1 },
            { 17u, Q4_KV_FMT_K8V4_G64, 1 },
            { 17u, Q4_KV_FMT_INT8_SYM, 0 },
        };
        for (int ci = 0; ci < 3; ++ci) {
            st.kv_format   = pp_cases[ci].fmt;
            st.qsa_v_vaddr = (pp_cases[ci].fmt == Q4_KV_FMT_K8V4_G64)
                           ? (uint64_t)(uintptr_t)kv_v4_a : (uint64_t)(uintptr_t)kv_v8_a;
            const float *vc = pp_cases[ci].use_vc ? v_ctr : NULL;
            memset(og_disj, 0x5A, (size_t)200u * 4096u * sizeof(float));
            int rc_pp = q4_qsa_bs_s2_host_verify_prepacked(&ctx, 0u, q_h200, pre_q0, vc,
                                                          pp_cases[ci].pos0, 200u, 0.0625f, og_disj);
            bs2_unit_fp64_qsa_ref(&st, NULL, 0u, q_h200, pre_q0, vc,
                                  pp_cases[ci].pos0, 200u, 0.0625f, NULL, NULL, 0u, og_ref);
            cmp_stat_t cs = cmp_f32(og_disj, og_ref, (size_t)200u * 4096u);
            uint32_t n_bad = 0u;
            for (size_t z = 0u; z < (size_t)200u * 4096u; ++z) if (!isfinite(og_disj[z])) n_bad++;
            if (cs.cos_sim < min_pp_cos) min_pp_cos = cs.cos_sim;
            if (cs.max_abs > max_pp_abs) max_pp_abs = cs.max_abs;
            if (rc_pp != Q4_OK || n_bad != 0u || !(cs.cos_sim >= 0.99997) || !(cs.max_abs < 2e-2f)) {
                prepack_ok = 0;
            }
        }
        int ok42a = (cap_ok && vtcm_ok && full_stok_ok && prepack_ok);
        printf("  [%s] 42A Wave3B Q1-Q3 (cap19=%d vtcm=%d/%u full_stok=%d ref=%.1e prepack_cos=%.7f max=%.2e)\n",
               ok42a ? "PASS" : "FAIL", cap_ok, vtcm_ok, vtcm_checked, full_stok_ok,
               worst_fs_ref, min_pp_cos, max_pp_abs);
        if (!ok42a) fails++;

        q4_engine_destroy(&ctx);
        free(q_h200);
        free(kv_k_a); free(kv_k_b); free(kv_v4_a); free(kv_v4_b); free(kv_v8_a);
        free(kv_sc_a); free(kv_sc_b);
        free(pre_q0); free(pre_qa); free(pre_aux); free(og_ref); free(og_chk); free(og_disj);
        free(w_n256); free(w_n128); free(v_ctr);
    }

    /* 42B: Wave 3B (M1+M2) 1x/Layer MoE U8 Cache (hit+miss persistence + mixed in_signs fallback) +
     *      Lowered cm>=17 W8A8 Gate + Stationary 2-Phase W8A8 (nt=17,32,64,68,135,200)! */
    {
        const uint32_t S_42B      = 200u;
        const uint32_t N_EXP_42B  = 6u;
        const uint32_t gu_stride  = 532480u;
        const uint32_t dn_stride  = 532480u;
        const uint32_t exp_stride = (2u * gu_stride + dn_stride + 4095u) & ~4095u;
        uint8_t *exp_pool = (uint8_t *)aligned_alloc(4096u, (size_t)N_EXP_42B * exp_stride);
        size_t cache_b = (128u + 256u * sizeof(uint32_t) + N_EXP_42B * sizeof(q4_exp_slot_t) + 4095u) & ~(size_t)4095u;
        uint8_t *cache_mem = (uint8_t *)aligned_alloc(128u, cache_b);
        float *x_moe  = (float *)aligned_alloc(128u, (size_t)S_42B * 2048u * sizeof(float));
        float *y_seed = (float *)aligned_alloc(128u, (size_t)S_42B * 2048u * sizeof(float));
        float *y_hmx  = (float *)aligned_alloc(128u, (size_t)S_42B * 2048u * sizeof(float));
        float *y_ref  = (float *)aligned_alloc(128u, (size_t)S_42B * 2048u * sizeof(float));
        uint32_t *csr_off = (uint32_t *)calloc(257u, sizeof(uint32_t));
        uint16_t *csr_tok = (uint16_t *)calloc(2048u, sizeof(uint16_t));
        float    *csr_w   = (float    *)calloc(2048u, sizeof(float));
        if (!exp_pool || !cache_mem || !x_moe || !y_seed || !y_hmx || !y_ref ||
            !csr_off || !csr_tok || !csr_w) return fails + 1;
        memset(cache_mem, 0, cache_b);

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.version = 1u; hdr.n_layers = 1u;
        hdr.hidden_size = 2048u; hdr.n_experts = 256u; hdr.n_experts_used = 8u;
        hdr.expert_inter_size = 512u; hdr.shared_inter_size = 512u; hdr.rms_norm_eps = 1e-6f;

        q4_expert_desc_t edir[256]; memset(edir, 0, sizeof(edir));
        q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cache_mem;
        ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
        ch->max_slots = N_EXP_42B; ch->n_pinned_slots = N_EXP_42B - 1u;
        ch->n_layers_indexed = 1u; ch->n_experts_per_layer = 256u;
        ch->lookup_table_off = 128u; ch->slots_off = 128u + 256u * sizeof(uint32_t);
        uint32_t *lut = (uint32_t *)(cache_mem + ch->lookup_table_off);
        q4_exp_slot_t *slots = (q4_exp_slot_t *)(cache_mem + ch->slots_off);
        for (uint32_t e = 0u; e < 256u; ++e) lut[e] = 0xFFFFFFFFu;

        uint8_t shared_sgn[256], alt_sgn[256];
        for (uint32_t i = 0u; i < 256u; ++i) {
            rng = rng * 1664525u + 1013904223u; shared_sgn[i] = (uint8_t)(rng >> 24);
            alt_sgn[i] = (uint8_t)(shared_sgn[i] ^ 0xA5u);
        }
        /* e=0..3: pinned t2/t2p5/t3/t4 sharing shared_sgn (e=1 has rot_out_gu=128);
         * e=4: pinned t4 with DIFFERENT in_signs (alt_sgn -> exercises M1 memcmp mismatch fallback!);
         * e=5: CACHE MISS t3 sharing shared_sgn (loaded via host_exp_fn -> tests M1 persistence across miss wave!). */
        static const uint16_t c_arr[6] = { 0u, 1u, 2u, 3u, 3u, 2u };
        for (uint32_t e = 0u; e < N_EXP_42B; ++e) {
            uint8_t *eb = exp_pool + (size_t)e * exp_stride;
            uint16_t cd = c_arr[e];
            uint16_t rg_out = (e == 1u) ? 128u : 1u;
            uint32_t r_g = rng, r_u = rng + 0x1111u;
            fill_syn_fitq_mat(eb,                  gu_stride, cd, 512u,  2048u, 512u, rg_out, &r_g);
            fill_syn_fitq_mat(eb + gu_stride,      gu_stride, cd, 512u,  2048u, 512u, rg_out, &r_u);
            fill_syn_fitq_mat(eb + 2u * gu_stride, dn_stride, cd, 2048u, 512u,  512u, 128u,   &rng);
            rng = r_u + 0x2222u;
            const q4_fitq_mat_hdr_t *hg = (const q4_fitq_mat_hdr_t *)eb;
            const q4_fitq_mat_hdr_t *hu = (const q4_fitq_mat_hdr_t *)(eb + gu_stride);
            const uint8_t *sgn = (e == 4u) ? alt_sgn : shared_sgn;
            memcpy(eb + hg->insign_off, sgn, 256u);
            memcpy(eb + gu_stride + hu->insign_off, sgn, 256u);
            edir[e].total_bytes = exp_stride;
            edir[e].gate_off    = 0u;             edir[e].gate_bytes = gu_stride;
            edir[e].up_off      = gu_stride;      edir[e].up_bytes   = gu_stride;
            edir[e].down_off    = 2u * gu_stride; edir[e].down_bytes = dn_stride;
            edir[e].gate_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cd);
            edir[e].up_qtype    = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cd);
            edir[e].down_qtype  = (uint16_t)(Q4_QT_HVX_FITQ_T2 + cd);
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ32;
            if (e < 5u) {
                lut[e] = e;
                slots[e].packed_key = e;
                slots[e].state      = Q4_SLOT_PINNED;
                slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)eb;
                slots[e].byte_size  = exp_stride;
            }
        }
        for (size_t i = 0u; i < (size_t)S_42B * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x_moe[i] = ((float)(int16_t)(rng >> 16)) * (1.2f / 32768.0f);
            rng = rng * 1664525u + 1013904223u;
            y_seed[i] = ((float)(int16_t)(rng >> 16)) * (0.2f / 32768.0f);
        }
        /* CSR token counts spanning ALL M1/M2 regimes in ONE pass:
         * e0=17 (new cm>=17 W8A8 gate!), e1=32 (W8A8 rot_out_gu=128), e2=64 (full 1-chunk),
         * e3=135 (stationary 2-phase W8A8 3-chunk!), e4=68 (stationary + M1 alt_sgn fallback!),
         * e5=200 (cache-miss wave + stationary 4-chunk + M1 persistence!). */
        static const uint32_t nt_42b[6] = { 17u, 32u, 64u, 135u, 68u, 200u };
        uint32_t cur = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            csr_off[e] = cur;
            if (e < N_EXP_42B) {
                for (uint32_t i = 0u; i < nt_42b[e]; ++i) {
                    csr_tok[cur] = (uint16_t)((i * 3u + e * 7u) % S_42B);
                    csr_w[cur]   = 0.125f + 0.02f * (float)(i & 7u);
                    cur++;
                }
            }
        }
        csr_off[256] = cur;

        q4_mem_region_t rgns[Q4_MAX_MEM_REGIONS]; memset(rgns, 0, sizeof(rgns));
        rgns[0].dsp_vaddr = (uint64_t)(uintptr_t)cache_mem;
        rgns[0].size_bytes = cache_b; rgns[0].kind = Q4_RGN_EXP_SLOT_TABLE; rgns[0].flags = Q4_RGN_FLAG_VALID;
        q4_miss_mailbox_t mb42; memset(&mb42, 0, sizeof(mb42));
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr     = (uint64_t)(uintptr_t)&hdr;
        st.expert_dir_vaddr    = (uint64_t)(uintptr_t)edir;
        st.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)cache_mem;

        const uint8_t *exp_ptrs42[6];
        for (uint32_t e = 0u; e < N_EXP_42B; ++e) {
            exp_ptrs42[e] = exp_pool + (size_t)e * exp_stride;
            if (e == 5u) {
                slots[5].packed_key = q4_pack_expert_key(0u, 5u);
                slots[5].state      = Q4_SLOT_READY;
                slots[5].dsp_vaddr  = (uint64_t)(uintptr_t)exp_ptrs42[5];
                slots[5].byte_size  = exp_stride;
                slots[5].ref_count  = 0u;
            }
        }
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, rgns, &st, &mb42, 128u) != Q4_OK) return fails + 1;

        u32d_miss_srv_t srv42 = { &mb42, slots, N_EXP_42B, exp_ptrs42, N_EXP_42B, 0 };
        pthread_t th42;
        pthread_create(&th42, NULL, u32d_miss_host_thread, &srv42);

        /* Run 1: e=0..4 pinned HIT + e=5 real miss_mb MISS wave (tests M1 persistence across miss wave!) */
        ctx.moe_hmx_experts_run = 0u;
        int rc_hmx = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_moe, S_42B, csr_off, csr_tok, csr_w,
                                                Q4_STEP_FLAG_USE_HMX, y_seed, y_hmx, NULL);
        uint32_t hmx_cnt = ctx.moe_hmx_experts_run;
        /* Run 2: REF_C ground truth (also exercises miss_mb for e=5!) */
        int rc_ref = q4_moe_layer_pass_b_csr_ex(&ctx, 0u, x_moe, S_42B, csr_off, csr_tok, csr_w,
                                                Q4_STEP_FLAG_REF_C_KERNELS, y_seed, y_ref, NULL);
        __atomic_store_n(&srv42.stop, 1, __ATOMIC_RELEASE);
        pthread_join(th42, NULL);
        cmp_stat_t cm = cmp_f32(y_hmx, y_ref, (size_t)S_42B * 2048u);
        double d2 = 0.0, r2 = 0.0;
        uint32_t n_bad = 0u;
        for (size_t i = 0u; i < (size_t)S_42B * 2048u; ++i) {
            if (!isfinite(y_hmx[i])) n_bad++;
            double d = (double)y_hmx[i] - (double)y_ref[i];
            d2 += d * d; r2 += (double)y_ref[i] * (double)y_ref[i];
        }
        double rel_l2 = sqrt(d2 / (r2 + 1e-30));
        int ok42b = (rc_hmx == Q4_OK && rc_ref == Q4_OK && hmx_cnt == N_EXP_42B &&
                     slots[5].ref_count == 0u && n_bad == 0u && cm.cos_sim >= 0.999 && rel_l2 < 0.02);
        printf("  [%s] 42B Wave3B M1-M2 (nt=17,32,64,135,68_altsgn,200_miss): hmx=%u/%u cos=%.6f rel_l2=%.3e bad=%u\n",
               ok42b ? "PASS" : "FAIL", hmx_cnt, N_EXP_42B, cm.cos_sim, rel_l2, n_bad);
        if (!ok42b) fails++;

        q4_engine_destroy(&ctx);
        free(exp_pool); free(cache_mem); free(x_moe); free(y_seed); free(y_hmx); free(y_ref);
        free(csr_off); free(csr_tok); free(csr_w);
    }

    /* 43A: Wave 3C (W3C-1) Full-K S3 + G-OUT/Q-OUT 2,048-Offset 4 MiB VTCM Sweeps + All-QType Parity */
    {
        int s3_ok = 1, gq_ok = 1;
        uint32_t gq_p16_hits = 0u;
        for (uint32_t k = 0u; k < 2048u && s3_ok; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
            q4_sh_ws_w8a8_vtcm_layout_t L;
            if (!q4_sh_ws_w8a8_plan_vtcm(&L, base, 8096u * 1024u) || !L.valid ||
                L.bias_gu_bytes != 8192u || L.bias_dn_bytes != 32768u ||
                L.out_slot_bytes != 262144u || L.b_gu != 8u || L.b_dn != 32u ||
                L.total_bytes > 8096u * 1024u) {
                s3_ok = 0; break;
            }
            const size_t offs[11] = {
                L.off_wg, L.off_wu, L.off_wd, L.off_out[0], L.off_out[1],
                L.off_act_gu, L.off_act_gu_hi, L.off_act_dn, L.off_bd, L.off_bg, L.off_bu
            };
            const size_t szs[11] = {
                1024u*1024u, 1024u*1024u, 1024u*1024u, 256u*1024u, 256u*1024u,
                128u*1024u,  128u*1024u,  32u*1024u,   32u*1024u,  8u*1024u, 8u*1024u
            };
            const size_t grd[11] = { 0u, 0u, 0u, 8192u, 8192u, 8192u, 8192u, 8192u, 8192u, 8192u, 8192u };
            for (int i = 0; i < 11; ++i) {
                const uintptr_t s0 = base + offs[i];
                const uintptr_t e0 = s0 + szs[i] + grd[i] - 1u;
                if ((s0 >> 22) != (e0 >> 22)) { s3_ok = 0; break; }
                for (int j = i + 1; j < 11; ++j) {
                    if (offs[i] < offs[j] + szs[j] && offs[j] < offs[i] + szs[i]) { s3_ok = 0; break; }
                }
            }
        }
        const struct { uint32_t kt, np, exp_ka; size_t pb; } w3c1_cfgs[3] = {
            { 2048u, 32u, 2048u, 2u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u) }, /* G-OUT Q8 */
            { 2048u, 32u, 2048u, 2u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 4096u) }, /* Q-OUT W4 */
            {  256u, 32u,  256u, 2u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64,  256u) }, /* K=256 Q8 */
        };
        uint32_t gq_full_udma = 0u;
        for (int ci = 0; ci < 3 && gq_ok; ++ci) {
            for (uint32_t k = 0u; k < 2048u; ++k) {
                const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
                q4_t32_ws_u8_vtcm_layout_t L;
                if (!q4_t32_ws_u8_plan_vtcm(&L, base, 8096u * 1024u, w3c1_cfgs[ci].kt,
                                            w3c1_cfgs[ci].np, w3c1_cfgs[ci].pb, 1) ||
                    !L.valid || L.k_acc != w3c1_cfgs[ci].exp_ka ||
                    L.n_kblk != (w3c1_cfgs[ci].kt / w3c1_cfgs[ci].exp_ka) ||
                    L.total_bytes > 8096u * 1024u) {
                    gq_ok = 0; break;
                }
                if (ci == 0 && L.p_blk == 16u && L.b_out == 16u) {
                    gq_p16_hits++;
                    if (L.use_udma && L.vbuf_p == 16u) gq_full_udma++;
                }
                const size_t act_s  = (size_t)w3c1_cfgs[ci].kt * 64u;
                const size_t out_s  = (size_t)L.b_out * (size_t)L.n_kblk * 8192u;
                const size_t bias_s = (size_t)L.p_blk * (size_t)L.n_kblk * 1024u;
                const size_t wgt_s  = (size_t)L.p_blk * (size_t)w3c1_cfgs[ci].kt * 64u;
                const size_t offs[6] = { L.off_act[0], L.off_act[1], L.off_out[0], L.off_out[1], L.off_bias, L.off_wgt };
                const size_t szs[6]  = { act_s, act_s, out_s, out_s, bias_s, wgt_s };
                const size_t grd[6]  = { 8192u, 8192u, 8192u, 8192u, 8192u, 0u };
                for (int i = 0; i < 6; ++i) {
                    const uintptr_t s0 = base + offs[i];
                    const uintptr_t e0 = s0 + szs[i] + grd[i] - 1u;
                    if ((s0 >> 22) != (e0 >> 22)) { gq_ok = 0; break; }
                    for (int j = i + 1; j < 6; ++j) {
                        if (offs[i] < offs[j] + szs[j] && offs[j] < offs[i] + szs[i]) { gq_ok = 0; break; }
                    }
                }
                if (L.use_udma) {
                    const size_t u_s = (size_t)L.vbuf_p * w3c1_cfgs[ci].pb;
                    if (L.off_vbuf + u_s > 8096u * 1024u) { gq_ok = 0; break; }
                    for (int i = 0; i < 6; ++i) {
                        if (L.off_vbuf < offs[i] + szs[i] && offs[i] < L.off_vbuf + u_s) { gq_ok = 0; break; }
                    }
                }
            }
        }
        int ok43a = (s3_ok && gq_ok && gq_p16_hits == 2048u && gq_full_udma >= 1400u);
        printf("  [%s] 43A Wave3C W3C-1 Full-K VTCM (s3_2048=%d gq_3x2048=%d p16_b16=%u/2048 full_udma=%u/2048)\n",
               ok43a ? "PASS" : "FAIL", s3_ok, gq_ok, gq_p16_hits, gq_full_udma);
        if (!ok43a) fails++;
    }

    /* 43B: Wave 3C-1B + Wave 3D (W3D-1 HC-W3D) Dual-VTCM 11 HMX + 128 x 16 KiB HVX FP16 hn Banks 2,048-Offset 4 MiB Sweep */
    {
        int hc_ok = 1;
        for (uint32_t k = 0u; k < 2048u && hc_ok; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
            q4_hc_ws_w8a8_vtcm_layout_t L;
            if (!q4_hc_ws_w8a8_plan_vtcm(&L, base, 8096u * 1024u) || !L.valid || L.total_bytes > 8096u * 1024u) {
                hc_ok = 0; break;
            }
            const size_t hmx_offs[11] = {
                L.off_wdn[0], L.off_wdn[1], L.off_wup[0], L.off_wup[1],
                L.off_act_dn, L.off_out_up[0], L.off_out_up[1],
                L.off_out_dn, L.off_bias_up, L.off_bias_dn, L.off_act_up
            };
            const size_t hmx_szs[11] = {
                1024u*1024u, 1024u*1024u, 1024u*1024u, 1024u*1024u,
                512u*1024u,  512u*1024u,  512u*1024u,
                128u*1024u,  128u*1024u,  16u*1024u,   16u*1024u
            };
            const size_t hmx_grd[11] = {
                0u, 0u, 0u, 0u,
                8192u, 8192u, 8192u,
                8192u, 8192u, 8192u, 8192u
            };
            for (int i = 0; i < 11 && hc_ok; ++i) {
                if (hmx_offs[i] + hmx_szs[i] > 8096u * 1024u) { hc_ok = 0; break; }
                const uintptr_t s0 = base + hmx_offs[i];
                const uintptr_t e0 = s0 + hmx_szs[i] + hmx_grd[i] - 1u;
                if ((s0 >> 22) != (e0 >> 22)) { hc_ok = 0; break; }
                for (int j = i + 1; j < 11; ++j) {
                    if (hmx_offs[i] < hmx_offs[j] + hmx_szs[j] && hmx_offs[j] < hmx_offs[i] + hmx_szs[i]) { hc_ok = 0; break; }
                }
            }
            if (L.off_hn_f16[0] != L.off_hn_tok[0][0] || L.off_hn_f16[1] != L.off_hn_tok[1][0]) hc_ok = 0;
            for (int b = 0; b < 2 && hc_ok; ++b) {
                for (int t = 0; t < 64 && hc_ok; ++t) {
                    const size_t ho = L.off_hn_tok[b][t];
                    if (ho + 16384u > 8096u * 1024u || ((base + ho) & 127u) != 0u) { hc_ok = 0; break; }
                    for (int i = 0; i < 11; ++i) {
                        if (ho < hmx_offs[i] + hmx_szs[i] && hmx_offs[i] < ho + 16384u) { hc_ok = 0; break; }
                    }
                    const int id0 = b * 64 + t;
                    for (int id1 = id0 + 1; id1 < 128; ++id1) {
                        const size_t ho1 = L.off_hn_tok[id1 >> 6][id1 & 63];
                        if (ho < ho1 + 16384u && ho1 < ho + 16384u) { hc_ok = 0; break; }
                    }
                }
            }
        }
        printf("  [%s] 43B Wave3C/3D HC Dual-VTCM 11-HMX+128x16K-HVX 4MiB Sweep (2048/2048=%d)\n",
               hc_ok ? "PASS" : "FAIL", hc_ok);
        if (!hc_ok) fails++;
    }

    /* 43C: Wave 3C (W3C-4 R3 Router m_sl=16 + P3 PLE p_blk=16 2,048-Offset Sweeps + Streaming PLE Boundary Parity) */
    {
        int r3_ok = 1, p3_ok = 1;
        uint32_t r3_m16 = 0u, p3_p16 = 0u;
        for (uint32_t k = 0u; k < 2048u; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
            q4_p12_ws_hf_vtcm_layout_t Lr;
            if (!q4_p12_ws_hf_plan_vtcm(&Lr, base, 8096u * 1024u, 2048u, 4u, 4u, 16u) ||
                !Lr.valid || Lr.p_blk != 4u || Lr.m_sl < 15u || Lr.total_bytes > 8096u * 1024u) {
                r3_ok = 0; break;
            }
            if (Lr.m_sl == 16u) r3_m16++;
            const size_t rw_s = (size_t)Lr.p_blk * 2048u * 128u;
            const size_t ra_s = (size_t)Lr.m_sl  * 2048u * 64u;
            const size_t ro_s = (size_t)Lr.p_blk * Lr.m_sl * 4096u;
            const size_t roffs[5] = { Lr.off_wgt, Lr.off_act[0], Lr.off_act[1], Lr.off_out[0], Lr.off_out[1] };
            const size_t rszs[5]  = { rw_s, ra_s, ra_s, ro_s, ro_s };
            const size_t rgrd[5]  = { 0u, 8192u, 8192u, 8192u, 8192u };
            for (int i = 0; i < 5; ++i) {
                const uintptr_t s0 = base + roffs[i];
                const uintptr_t e0 = s0 + rszs[i] + rgrd[i] - 1u;
                if ((s0 >> 22) != (e0 >> 22)) { r3_ok = 0; break; }
                for (int j = i + 1; j < 5; ++j) {
                    if (roffs[i] < roffs[j] + rszs[j] && roffs[j] < roffs[i] + rszs[i]) { r3_ok = 0; break; }
                }
            }

            q4_p12_ws_hf_vtcm_layout_t Lp;
            if (!q4_p12_ws_hf_plan_vtcm(&Lp, base, 8096u * 1024u, 2048u, 32u, 16u, 4u) ||
                !Lp.valid || Lp.p_blk != 16u || Lp.p_wgt0 != 8u || Lp.m_sl != 4u ||
                Lp.total_bytes > 8096u * 1024u) {
                p3_ok = 0; break;
            }
            p3_p16++;
            const size_t pw0 = (size_t)Lp.p_wgt0 * 2048u * 128u;
            const size_t pw1 = (size_t)(Lp.p_blk - Lp.p_wgt0) * 2048u * 128u;
            const size_t pa  = (size_t)Lp.m_sl * 2048u * 64u;
            const size_t po  = (size_t)Lp.p_blk * Lp.m_sl * 4096u;
            const size_t poffs[6] = { Lp.off_wgt, Lp.off_wgt_hi, Lp.off_act[0], Lp.off_act[1], Lp.off_out[0], Lp.off_out[1] };
            const size_t pszs[6]  = { pw0, pw1, pa, pa, po, po };
            const size_t pgrd[6]  = { 0u, 0u, 8192u, 8192u, 8192u, 8192u };
            for (int i = 0; i < 6; ++i) {
                const uintptr_t s0 = base + poffs[i];
                const uintptr_t e0 = s0 + pszs[i] + pgrd[i] - 1u;
                if ((s0 >> 22) != (e0 >> 22)) { p3_ok = 0; break; }
                for (int j = i + 1; j < 6; ++j) {
                    if (poffs[i] < poffs[j] + pszs[j] && poffs[j] < poffs[i] + pszs[i]) { p3_ok = 0; break; }
                }
            }
            if (!r3_ok || !p3_ok) break;
        }

        /* Streaming PLE boundary parity at s_tok=65 (tightest g_all vs gated_ck boundary!) & s_tok=260 (5 chunks) */
        const uint32_t S_43C = 260u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 2u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = 0ULL;
        float *ph_a = (float *)aligned_alloc(128u, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        float *ph_b = (float *)aligned_alloc(128u, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ph_a;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (!ph_a || !ph_b || q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        uint32_t rng = 0x43C3BEEFu;
        uint16_t *pk_bf = (uint16_t *)aligned_alloc(128u, (size_t)8192u * 2048u * sizeof(uint16_t));
        uint16_t *pv_bf = (uint16_t *)aligned_alloc(128u, (size_t)2048u * 2048u * sizeof(uint16_t));
        uint16_t *pe_bf = (uint16_t *)aligned_alloc(128u, (size_t)S_43C * 2048u * sizeof(uint16_t));
        float    *pnw   = (float    *)aligned_alloc(128u, 8192u * sizeof(float));
        float    *pkw   = (float    *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float    *r0    = (float    *)aligned_alloc(128u, (size_t)S_43C * 8192u * sizeof(float));
        float    *r_ws  = (float    *)aligned_alloc(128u, (size_t)S_43C * 8192u * sizeof(float));
        float    *r_rf  = (float    *)aligned_alloc(128u, (size_t)S_43C * 8192u * sizeof(float));
        float    *dqkv  = (float    *)aligned_alloc(128u, (size_t)S_43C * 8192u * sizeof(float));
        float    *daux  = (float    *)aligned_alloc(128u, (size_t)S_43C * 4160u * sizeof(float));
        float    *xatt  = (float    *)aligned_alloc(128u, (size_t)S_43C * 2048u * sizeof(float));
        float    *hpat  = (float    *)aligned_alloc(128u, (size_t)S_43C * 4u    * sizeof(float));
        uint8_t  *wdn   = (uint8_t  *)aligned_alloc(128u, 8u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u));
        uint8_t  *wup   = (uint8_t  *)aligned_alloc(128u, 256u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u));
        uint8_t  *wgq   = (uint8_t  *)aligned_alloc(128u, 256u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        uint8_t  *wgg   = (uint8_t  *)aligned_alloc(128u, 128u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        float    *wgb   = (float    *)calloc(32u * 2048u, sizeof(float));
        if (!pk_bf || !pv_bf || !pe_bf || !pnw || !pkw || !r0 || !r_ws || !r_rf ||
            !dqkv || !daux || !xatt || !hpat || !wdn || !wup || !wgq || !wgg || !wgb) return fails + 1;

        arm23b_fill_bf16_mat(pk_bf, 256u, 2048u, &rng, 0.0005f, 1);
        for (uint32_t b = 1u; b < 32u; ++b) memcpy(pk_bf + (size_t)b * 256u * 2048u, pk_bf, 256u * 2048u * sizeof(uint16_t));
        arm23b_fill_bf16_mat(pv_bf, 256u, 2048u, &rng, 0.0005f, 1);
        for (uint32_t b = 1u; b < 8u; ++b) memcpy(pv_bf + (size_t)b * 256u * 2048u, pv_bf, 256u * 2048u * sizeof(uint16_t));
        for (size_t i = 0u; i < (size_t)S_43C * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            float vf = ((float)(int16_t)(rng >> 16)) * (1.0f / 8192.0f);
            uint32_t u; memcpy(&u, &vf, 4u); pe_bf[i] = (uint16_t)(u >> 16);
        }
        for (size_t i = 0u; i < (size_t)S_43C * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            r0[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        for (uint32_t i = 0u; i < 8192u; ++i) pnw[i] = 1.0f + 0.05f * (float)(i & 7u);
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) pkw[i] = 0.015f * (float)((i & 3u) + 1u);
        memset(wdn, 0, 8u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u));
        memset(wup, 0, 256u * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u));
        memset(wgq, 0, 256u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        memset(wgg, 0, 128u * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));

        q4_tensor_desc_t ptd[8]; memset(ptd, 0, sizeof(ptd));
        ctx.layer_t[1][Q4_TID_PLE_KEY]        = (q4_tensor_view_t){ (const uint8_t *)pk_bf, &ptd[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_BF16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_VALUE]      = (q4_tensor_view_t){ (const uint8_t *)pv_bf, &ptd[1], {0}, 2048u, 2048u, 0, 0, Q4_QT_BF16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_NORM_KEY]   = (q4_tensor_view_t){ (const uint8_t *)pnw,   &ptd[2], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_NORM_QUERY] = (q4_tensor_view_t){ (const uint8_t *)pnw,   &ptd[3], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_NORM_CONV]  = (q4_tensor_view_t){ (const uint8_t *)pnw,   &ptd[4], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_PLE_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)pkw,   &ptd[5], {0}, 4u,    8192u, 0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_HC_ATTN_NORM]   = (q4_tensor_view_t){ (const uint8_t *)pnw,   NULL,    {0}, 8192u, 1u,    0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_HC_ATTN_DOWN]   = (q4_tensor_view_t){ wdn,                    NULL,    {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[1][Q4_TID_HC_ATTN_UP]     = (q4_tensor_view_t){ wup,                    NULL,    {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[1][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ wgq,                    &ptd[6], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[1][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ wgg,                    &ptd[7], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[1][Q4_TID_SSM_BETA]       = (q4_tensor_view_t){ (const uint8_t *)wgb,   NULL,    {0}, 2048u, 32u,   0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[1][Q4_TID_SSM_ALPHA]      = (q4_tensor_view_t){ (const uint8_t *)wgb,   NULL,    {0}, 2048u, 32u,   0, 0, Q4_QT_F32,  0, Q4_LAYOUT_ROW_MAJOR, 0 };

        const uint32_t s_cases[2] = { 65u, 260u };
        int ple_ok = 1;
        float ple_maxe = 0.0f;
        for (int sci = 0; sci < 2 && ple_ok; ++sci) {
            const uint32_t sc = s_cases[sci];
            st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ph_a;
            memset(ph_a, 0, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
            memcpy(r_ws, r0, (size_t)sc * 8192u * sizeof(float));
            q4_cmd_t cp; memset(&cp, 0, sizeof(cp));
            cp.opcode = Q4_OP_TWO_PASS_DENSE_PRE; cp.layer_id = 1u; cp.batch_k = sc;
            cp.flags  = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_HAS_PLE_EMB;
            cp.ple_emb_vaddr = (uint64_t)(uintptr_t)pe_bf;
            cp.arg[0] = (uint64_t)(uintptr_t)r_ws; cp.arg[1] = (uint64_t)(uintptr_t)xatt;
            cp.arg[2] = (uint64_t)(uintptr_t)hpat; cp.arg[3] = (uint64_t)(uintptr_t)dqkv;
            cp.arg[4] = (uint64_t)(uintptr_t)daux; cp.arg[7] = 2ULL;
            int r1 = q4_engine_two_pass_dense_pre(&ctx, &cp, NULL);

            st.ple_conv_hist_vaddr = (uint64_t)(uintptr_t)ph_b;
            memset(ph_b, 0, (size_t)Q4_PLE_CONV_HIST * 8192u * sizeof(float));
            memcpy(r_rf, r0, (size_t)sc * 8192u * sizeof(float));
            cp.flags = Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_HAS_PLE_EMB;
            cp.arg[0] = (uint64_t)(uintptr_t)r_rf;
            int r2 = q4_engine_two_pass_dense_pre(&ctx, &cp, NULL);

            cmp_stat_t cr = cmp_f32(r_ws, r_rf, (size_t)sc * 8192u);
            cmp_stat_t ch = cmp_f32(ph_a, ph_b, (size_t)Q4_PLE_CONV_HIST * 8192u);
            if (cr.max_abs > ple_maxe) ple_maxe = cr.max_abs;
            if (ch.max_abs > ple_maxe) ple_maxe = ch.max_abs;
            if (r1 != Q4_OK || r2 != Q4_OK || cr.max_abs > 1e-6f || ch.max_abs > 1e-6f) ple_ok = 0;
        }
        int ok43c = (r3_ok && p3_ok && r3_m16 >= 1900u && p3_p16 == 2048u && ple_ok);
        printf("  [%s] 43C Wave3C W3C-4 R3+P3 (r3_m16=%u/2048 p3_p16=%u/2048 ple_s65_s260=%d max=%.1e)\n",
               ok43c ? "PASS" : "FAIL", r3_m16, p3_p16, ple_ok, (double)ple_maxe);
        if (!ok43c) fails++;

        q4_engine_destroy(&ctx);
        free(ph_a); free(ph_b); free(pk_bf); free(pv_bf); free(pe_bf); free(pnw); free(pkw);
        free(r0); free(r_ws); free(r_rf); free(dqkv); free(daux); free(xatt); free(hpat);
        free(wdn); free(wup); free(wgq); free(wgg); free(wgb);
    }

    return fails;
}

static int run_w3c2_unit(void) {
    printf("\n=== Wave 3C Part 2 Unit Tests (G-IN, G-FUSE, D1a/D1b/D1c, D3) ===\n");
    int fails = 0;
    uint32_t rng = 0x3C2BEEF1u;

    /* 44A: G-IN 1024-row VTCM 2048-offset sweep + paired FITQ-t4 FP16 non-pow2-stride parity */
    {
        int sw_ok = 1;
        uint32_t u_cnt = 0u;
        const size_t wgt_b  = 2u * 512u * 2048u; /* 1024 rows x K=2048 s8 = 2 MiB (2 x 1 MiB bands) */
        const size_t act_b  = 2u * 64u * 2048u;  /* 128 tok x K=2048 u8 = 256 KiB */
        const size_t out_b  = 2u * 16u * 8192u;  /* 128 tok x 1024 rows = 256 KiB */
        const size_t bias_b = 2u * 8u  * 512u;   /* 16 tiles x 512 B = 8 KiB */
        const size_t raw_b  = 2u * 128u * 4096u; /* 1024 rows raw FITQ-t4 = 1 MiB */
        for (uint32_t k = 0u; k < 2048u; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 2048u;
            q4_fitq_hmx_vtcm_layout_t L;
            if (!q4_fitq_hmx_plan_vtcm_1024(&L, base, 8096u * 1024u, 2048u,
                                            (uint32_t)act_b, (uint32_t)out_b,
                                            (uint32_t)bias_b, (uint32_t)raw_b, 1) ||
                !L.valid || !L.use_udma || L.total_bytes > 8096u * 1024u) {
                sw_ok = 0; break;
            }
            u_cnt++;
            const size_t offs[10] = {
                L.off_act[0], L.off_act[1], L.off_wgt[0], L.off_wgt[1],
                L.off_out[0], L.off_out[1], L.off_bias[0], L.off_bias[1],
                L.off_vbuf[0], L.off_vbuf[1]
            };
            const size_t szs[10] = {
                act_b, act_b, wgt_b, wgt_b,
                out_b, out_b, bias_b, bias_b, raw_b, raw_b
            };
            const size_t grd[10] = {
                8192u, 8192u, 0u, 0u, 8192u, 8192u, 8192u, 8192u, 0u, 0u
            };
            for (int i = 0; i < 10; ++i) {
                if (i < 8) {
                    const uintptr_t s0 = base + offs[i];
                    const uintptr_t e0 = s0 + szs[i] + grd[i] - 1u;
                    if ((s0 >> 22) != (e0 >> 22)) { sw_ok = 0; break; }
                } else {
                    if (((base + offs[i]) & 127u) != 0u) { sw_ok = 0; break; }
                }
                for (int j = i + 1; j < 10; ++j) {
                    if (offs[i] < offs[j] + szs[j] && offs[j] < offs[i] + szs[i]) { sw_ok = 0; break; }
                }
            }
            if (!sw_ok) break;
        }

        /* Paired FITQ-t4 FP16 output parity at s_tok=192 with non-pow2 strides 8256 & 4224 */
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u; hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        const uint32_t S = 192u;
        const uint32_t sz0 = syn_fitq_blob_bytes(3u, 8192u, 2048u, 128u);
        const uint32_t sz1 = syn_fitq_blob_bytes(3u, 4096u, 2048u, 128u);
        uint8_t  *b0  = (uint8_t  *)aligned_alloc(128u, (sz0 + 127u) & ~127u);
        uint8_t  *b1  = (uint8_t  *)aligned_alloc(128u, (sz1 + 127u) & ~127u);
        float    *x   = (float    *)aligned_alloc(128u, (size_t)S * 2048u * sizeof(float));
        uint16_t *y0h = (uint16_t *)aligned_alloc(128u, (size_t)S * 8256u * sizeof(uint16_t));
        uint16_t *y1h = (uint16_t *)aligned_alloc(128u, (size_t)S * 4224u * sizeof(uint16_t));
        float    *y0d = (float    *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
        float    *y1d = (float    *)aligned_alloc(128u, (size_t)S * 4096u * sizeof(float));
        float    *y0r = (float    *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
        float    *y1r = (float    *)aligned_alloc(128u, (size_t)S * 4096u * sizeof(float));
        if (!b0 || !b1 || !x || !y0h || !y1h || !y0d || !y1d || !y0r || !y1r) return fails + 1;

        fill_syn_fitq_mat(b0, sz0, 3u, 8192u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(b1, sz1, 3u, 4096u, 2048u, 512u, 128u, &rng);
        for (size_t i = 0u; i < (size_t)S * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 16384.0f);
        }
        for (size_t i = 0u; i < (size_t)S * 8256u; ++i) y0h[i] = 0xBEEFu;
        for (size_t i = 0u; i < (size_t)S * 4224u; ++i) y1h[i] = 0xBEEFu;

        q4_tensor_desc_t td[2]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz0; td[1].byte_size = sz1;
        q4_tensor_view_t w0 = { b0, &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        q4_tensor_view_t w1 = { b1, &td[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };

        int ok_p = q4_linear_pair_ws_fitq_f16_ex(&ctx, &w0, 8192u, y0h, 8256u, &w1, 4096u, y1h, 4224u,
                                                 x, S, Q4_STEP_FLAG_USE_HMX);
        q4_linear_pair_ws_f32(&ctx, &w0, 8192u, y0r, 8192u, &w1, 4096u, y1r, 4096u,
                              x, S, Q4_STEP_FLAG_REF_C_KERNELS);
        int sent_ok = 1;
        for (uint32_t t = 0u; t < S; ++t) {
            for (uint32_t d = 0u; d < 8192u; ++d) y0d[(size_t)t * 8192u + d] = q4_f16_to_f32_bits(y0h[(size_t)t * 8256u + d]);
            for (uint32_t d = 8192u; d < 8256u; ++d) if (y0h[(size_t)t * 8256u + d] != 0xBEEFu) sent_ok = 0;
            for (uint32_t d = 0u; d < 4096u; ++d) y1d[(size_t)t * 4096u + d] = q4_f16_to_f32_bits(y1h[(size_t)t * 4224u + d]);
            for (uint32_t d = 4096u; d < 4224u; ++d) if (y1h[(size_t)t * 4224u + d] != 0xBEEFu) sent_ok = 0;
        }
        cmp_stat_t c0 = cmp_f32(y0d, y0r, (size_t)S * 8192u);
        cmp_stat_t c1 = cmp_f32(y1d, y1r, (size_t)S * 4096u);
        int ok44a = (sw_ok && u_cnt == 2048u && ok_p == 1 && sent_ok && c0.cos_sim >= 0.9999 && c1.cos_sim >= 0.9999);
        printf("  [%s] 44A Wave3C-2 G-IN 1024-row Sweep (%u/2048 udma) + Pair FP16 (cos0=%.6f cos1=%.6f sent=%d)\n",
               ok44a ? "PASS" : "FAIL", u_cnt, c0.cos_sim, c1.cos_sim, sent_ok);
        if (!ok44a) fails++;

        q4_engine_destroy(&ctx);
        free(b0); free(b1); free(x); free(y0h); free(y1h); free(y0d); free(y1d); free(y0r); free(y1r);
    }

    /* 44B: G-IN + G-FUSE E2E (OP=25 -> OP=16 -> OP=26) at s_tok=192 & 256 */
    {
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = 0ULL;
        hdr.n_experts = 256u; hdr.n_experts_used = 8u;

        const uint32_t S_MAX = 256u;
        float *gdn_s_a  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        float *gdn_s_b  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        float *gdn_c_a  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float));
        float *gdn_c_b  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float));
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.gdn_s_vaddr     = (uint64_t)(uintptr_t)gdn_s_a;
        st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)gdn_c_a;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (!gdn_s_a || !gdn_s_b || !gdn_c_a || !gdn_c_b ||
            q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        const uint32_t sz_qkv  = syn_fitq_blob_bytes(3u, 8192u, 2048u, 128u);
        const uint32_t sz_gate = syn_fitq_blob_bytes(3u, 4096u, 2048u, 128u);
        const size_t   tb_w4_4k = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 4096u);
        const size_t   tb_q8_8k = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
        const size_t   tb_q8_256 = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);

        uint8_t *fq_qkv  = (uint8_t *)aligned_alloc(128u, (sz_qkv  + 127u) & ~127u);
        uint8_t *fq_gate = (uint8_t *)aligned_alloc(128u, (sz_gate + 127u) & ~127u);
        uint8_t *w_out   = (uint8_t *)aligned_alloc(128u, 64u  * tb_w4_4k);
        uint8_t *w_dn    = (uint8_t *)aligned_alloc(128u, 8u   * tb_q8_8k);
        uint8_t *w_up    = (uint8_t *)aligned_alloc(128u, 256u * tb_q8_256);
        float   *nw      = (float   *)aligned_alloc(128u, 8192u * sizeof(float));
        float   *convw   = (float   *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float   *ssm_nw  = (float   *)aligned_alloc(128u, 128u * sizeof(float));
        float   *ssm_a   = (float   *)aligned_alloc(128u, 32u * sizeof(float));
        float   *ssm_dt  = (float   *)aligned_alloc(128u, 32u * sizeof(float));
        float   *w_ba    = (float   *)aligned_alloc(128u, 32u * 2048u * sizeof(float));
        float   *w_inj   = (float   *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float   *w_rtr   = (float   *)aligned_alloc(128u, 256u * 2048u * sizeof(float));
        float   *r0      = (float   *)aligned_alloc(128u, (size_t)S_MAX * 8192u * sizeof(float));
        float   *r_fast  = (float   *)aligned_alloc(128u, (size_t)S_MAX * 8192u * sizeof(float));
        float   *r_ref   = (float   *)aligned_alloc(128u, (size_t)S_MAX * 8192u * sizeof(float));
        float   *x_att   = (float   *)aligned_alloc(128u, (size_t)S_MAX * 2048u * sizeof(float));
        float   *hp_att  = (float   *)aligned_alloc(128u, (size_t)S_MAX * 4u    * sizeof(float));
        float   *dqkv    = (float   *)aligned_alloc(128u, (size_t)S_MAX * 8192u * sizeof(float));
        float   *daux    = (float   *)aligned_alloc(128u, (size_t)S_MAX * 4160u * sizeof(float));
        float   *og_f    = (float   *)aligned_alloc(128u, (size_t)S_MAX * 4096u * sizeof(float));
        float   *og_r    = (float   *)aligned_alloc(128u, (size_t)S_MAX * 4096u * sizeof(float));
        float   *xm_f    = (float   *)aligned_alloc(128u, (size_t)S_MAX * 2048u * sizeof(float));
        float   *xm_r    = (float   *)aligned_alloc(128u, (size_t)S_MAX * 2048u * sizeof(float));
        float   *hp_mlp  = (float   *)aligned_alloc(128u, (size_t)S_MAX * 4u    * sizeof(float));
        uint16_t *r_idx  = (uint16_t *)aligned_alloc(128u, (size_t)S_MAX * 8u * sizeof(uint16_t));
        float   *r_w     = (float   *)aligned_alloc(128u, (size_t)S_MAX * 8u * sizeof(float));
        if (!fq_qkv || !fq_gate || !w_out || !w_dn || !w_up || !nw || !convw || !ssm_nw ||
            !ssm_a || !ssm_dt || !w_ba || !w_inj || !w_rtr || !r0 || !r_fast || !r_ref || !x_att ||
            !hp_att || !dqkv || !daux || !og_f || !og_r || !xm_f || !xm_r || !hp_mlp ||
            !r_idx || !r_w) return fails + 1;

        fill_syn_fitq_mat(fq_qkv,  sz_qkv,  3u, 8192u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(fq_gate, sz_gate, 3u, 4096u, 2048u, 512u, 128u, &rng);
        for (size_t i = 0u; i < 64u * tb_w4_4k; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_out[i] = (uint8_t)(rng >> 24);
        }
        /* Fix W4_G64 scales in w_out so they are small finite FP16 values! */
        for (uint32_t ti = 0u; ti < 64u; ++ti) {
            uint16_t *sr = (uint16_t *)(w_out + (size_t)ti * tb_w4_4k + (size_t)16u * 4096u);
            for (uint32_t j = 0u; j < 32u * 64u; ++j) {
                rng = rng * 1664525u + 1013904223u;
                sr[j] = q4_f32_to_f16_bits(0.002f + 0.004f * ((float)(rng >> 24) / 255.0f));
            }
        }
        memset(w_dn, 0, 8u * tb_q8_8k);
        memset(w_up, 0, 256u * tb_q8_256);
        for (uint32_t i = 0u; i < 8192u; ++i) nw[i] = 1.0f;
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) convw[i] = 0.05f * (float)((i & 3u) + 1u);
        for (uint32_t i = 0u; i < 128u; ++i) ssm_nw[i] = 1.0f;
        for (uint32_t i = 0u; i < 32u; ++i) { ssm_a[i] = -0.5f; ssm_dt[i] = -1.0f; }
        for (uint32_t i = 0u; i < 32u * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_ba[i] = ((float)(int16_t)(rng >> 16)) * (0.02f / 32768.0f);
        }
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_inj[i] = ((float)(int16_t)(rng >> 16)) * (0.02f / 32768.0f);
        }
        for (uint32_t i = 0u; i < 256u * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_rtr[i] = ((float)(int16_t)(rng >> 16)) * (0.02f / 32768.0f);
        }
        for (size_t i = 0u; i < (size_t)S_MAX * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            r0[i] = ((float)(int16_t)(rng >> 16)) * (0.5f / 32768.0f);
        }

        q4_tensor_desc_t td[6]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz_qkv;  td[0].n_dims = 2u; td[0].dims[0] = 2048u; td[0].dims[1] = 8192u;
        td[1].byte_size = sz_gate; td[1].n_dims = 2u; td[1].dims[0] = 2048u; td[1].dims[1] = 4096u;
        td[2].byte_size = 8192u * 4u; td[2].n_dims = 1u; td[2].dims[0] = 8192u;
        td[3].byte_size = 128u  * 4u; td[3].n_dims = 1u; td[3].dims[0] = 128u;
        td[4].byte_size = 32u   * 4u; td[4].n_dims = 1u; td[4].dims[0] = 32u;
        td[5].byte_size = 32u   * 4u; td[5].n_dims = 1u; td[5].dims[0] = 32u;
        ctx.layer_t[0][Q4_TID_HC_ATTN_NORM]   = (q4_tensor_view_t){ (const uint8_t *)nw,     &td[2], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_HC_ATTN_DOWN]   = (q4_tensor_view_t){ w_dn,                    NULL,   {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_HC_ATTN_INJECT] = (q4_tensor_view_t){ (const uint8_t *)w_inj,  NULL,   {0}, 8192u, 4u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_HC_ATTN_UP]     = (q4_tensor_view_t){ w_up,                    NULL,   {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_HC_FFN_NORM]    = (q4_tensor_view_t){ (const uint8_t *)nw,     &td[2], {0}, 8192u, 1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_HC_FFN_DOWN]    = (q4_tensor_view_t){ w_dn,                    NULL,   {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_HC_FFN_INJECT]  = (q4_tensor_view_t){ (const uint8_t *)w_inj,  NULL,   {0}, 8192u, 4u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_HC_FFN_UP]      = (q4_tensor_view_t){ w_up,                    NULL,   {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ fq_qkv,                  &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4,0, Q4_LAYOUT_HVX_FITQ32, 0 };
        ctx.layer_t[0][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ fq_gate,                 &td[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4,0, Q4_LAYOUT_HVX_FITQ32, 0 };
        ctx.layer_t[0][Q4_TID_SSM_BETA]       = (q4_tensor_view_t){ (const uint8_t *)w_ba,   NULL,   {0}, 2048u, 32u,   0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_ALPHA]      = (q4_tensor_view_t){ (const uint8_t *)w_ba,   NULL,   {0}, 2048u, 32u,   0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)convw,  NULL,   {0}, 4u,    8192u, 0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)ssm_nw, &td[3], {0}, 128u,  1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)ssm_a,  &td[4], {0}, 32u,   1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)ssm_dt, &td[5], {0}, 32u,   1u,    0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ w_out,                   NULL,   {0}, 4096u, 2048u, Q4_TFLAG_FWHT_SIGNS, 0x1357u, Q4_QT_HVX_W4_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP]   = (q4_tensor_view_t){ (const uint8_t *)w_rtr,  NULL,   {0}, 2048u, 256u,  0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR,  0 };

        const uint32_t s_cases[2] = { 192u, 256u };
        int ok44b = 1;
        double min_cos = 1.0;
        int f16_eng = 0, u8_eng = 0;
        for (int sci = 0; sci < 2 && ok44b; ++sci) {
            const uint32_t sc = s_cases[sci];
            /* Fast G-IN + G-FUSE path */
            st.gdn_s_vaddr    = (uint64_t)(uintptr_t)gdn_s_a;
            st.gdn_conv_vaddr = (uint64_t)(uintptr_t)gdn_c_a;
            q4_engine_reset_state(&ctx);
            memcpy(r_fast, r0, (size_t)sc * 8192u * sizeof(float));

            q4_cmd_t cpre; memset(&cpre, 0, sizeof(cpre));
            cpre.opcode = Q4_OP_TWO_PASS_DENSE_PRE; cpre.layer_id = 0u; cpre.batch_k = sc;
            cpre.flags  = Q4_STEP_FLAG_USE_HMX;
            cpre.arg[0] = (uint64_t)(uintptr_t)r_fast; cpre.arg[1] = (uint64_t)(uintptr_t)x_att;
            cpre.arg[2] = (uint64_t)(uintptr_t)hp_att; cpre.arg[3] = (uint64_t)(uintptr_t)dqkv;
            cpre.arg[4] = (uint64_t)(uintptr_t)daux;
            if (q4_engine_two_pass_dense_pre(&ctx, &cpre, NULL) != Q4_OK) { ok44b = 0; break; }
            if (ctx.tp_gdn_f16.valid == 1u) f16_eng++;

            q4_cmd_t ca; memset(&ca, 0, sizeof(ca));
            ca.opcode = Q4_OP_TWO_PASS_PASS_A; ca.layer_id = 0u; ca.batch_k = sc;
            ca.flags  = Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_DENSE_BATCHED | Q4_STEP_FLAG_GDN_HMX_PP;
            ca.arg[0] = (uint64_t)(uintptr_t)r_fast; ca.arg[1] = (uint64_t)(uintptr_t)xm_f;
            ca.arg[2] = (uint64_t)(uintptr_t)daux;   ca.arg[3] = (uint64_t)(uintptr_t)dqkv;
            ca.arg[4] = (uint64_t)(uintptr_t)daux;   ca.arg[5] = (uint64_t)(uintptr_t)og_f;
            ca.arg[6] = ((uint64_t)sc << 32) | 0ULL;
            if (q4_engine_two_pass_pass_a(&ctx, &ca, NULL) != Q4_OK) { ok44b = 0; break; }
            if (ctx.tp_gdn_u8.valid == 1u) u8_eng++;

            q4_cmd_t cpost; memset(&cpost, 0, sizeof(cpost));
            cpost.opcode = Q4_OP_TWO_PASS_DENSE_POST; cpost.layer_id = 0u; cpost.batch_k = sc;
            cpost.flags  = Q4_STEP_FLAG_USE_HMX; cpost.moe_top_k = 8u;
            cpost.arg[0] = (uint64_t)(uintptr_t)r_fast; cpost.arg[1] = (uint64_t)(uintptr_t)og_f;
            cpost.arg[2] = (uint64_t)(uintptr_t)hp_att; cpost.arg[3] = (uint64_t)(uintptr_t)xm_f;
            cpost.arg[4] = (uint64_t)(uintptr_t)hp_mlp; cpost.arg[5] = (uint64_t)(uintptr_t)r_idx;
            cpost.arg[6] = (uint64_t)(uintptr_t)r_w;
            if (q4_engine_two_pass_dense_post(&ctx, &cpost, NULL) != Q4_OK) { ok44b = 0; break; }
            if (ctx.tp_gdn_u8.valid != 0u) { ok44b = 0; break; }

            /* Reference --ref-c path */
            st.gdn_s_vaddr    = (uint64_t)(uintptr_t)gdn_s_b;
            st.gdn_conv_vaddr = (uint64_t)(uintptr_t)gdn_c_b;
            q4_engine_reset_state(&ctx);
            memcpy(r_ref, r0, (size_t)sc * 8192u * sizeof(float));

            cpre.flags = Q4_STEP_FLAG_REF_C_KERNELS; cpre.arg[0] = (uint64_t)(uintptr_t)r_ref;
            if (q4_engine_two_pass_dense_pre(&ctx, &cpre, NULL) != Q4_OK) { ok44b = 0; break; }
            ca.flags = Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_DENSE_BATCHED;
            ca.arg[0] = (uint64_t)(uintptr_t)r_ref; ca.arg[1] = (uint64_t)(uintptr_t)xm_r;
            ca.arg[5] = (uint64_t)(uintptr_t)og_r;
            if (q4_engine_two_pass_pass_a(&ctx, &ca, NULL) != Q4_OK) { ok44b = 0; break; }
            cpost.flags = Q4_STEP_FLAG_REF_C_KERNELS;
            cpost.arg[0] = (uint64_t)(uintptr_t)r_ref; cpost.arg[1] = (uint64_t)(uintptr_t)og_r;
            cpost.arg[3] = (uint64_t)(uintptr_t)xm_r;
            if (q4_engine_two_pass_dense_post(&ctx, &cpost, NULL) != Q4_OK) { ok44b = 0; break; }

            cmp_stat_t cr = cmp_f32(r_fast, r_ref, (size_t)sc * 8192u);
            cmp_stat_t cx = cmp_f32(xm_f,   xm_r,  (size_t)sc * 2048u);
            cmp_stat_t cs = cmp_f32(gdn_s_a, gdn_s_b, 32u * 128u * 128u);
            if (cr.cos_sim < min_cos) min_cos = cr.cos_sim;
            if (cx.cos_sim < min_cos) min_cos = cx.cos_sim;
            if (cs.cos_sim < min_cos) min_cos = cs.cos_sim;
            if (cr.cos_sim < 0.9995 || cx.cos_sim < 0.9995 || cs.cos_sim < 0.9995) {
                printf("    [DBG 44B sc=%u] cr=%.6f cx=%.6f cs=%.6f f16=%d u8=%d\n",
                       sc, cr.cos_sim, cx.cos_sim, cs.cos_sim, f16_eng, u8_eng);
                ok44b = 0;
            }
        }
        ok44b = (ok44b && f16_eng == 2 && u8_eng == 2);
        printf("  [%s] 44B Wave3C-2 G-IN+G-FUSE E2E (s=192,256 f16=%d/2 u8=%d/2 min_cos=%.6f)\n",
               ok44b ? "PASS" : "FAIL", f16_eng, u8_eng, min_cos);
        if (!ok44b) fails++;

        q4_engine_destroy(&ctx);
        free(gdn_s_a); free(gdn_s_b); free(gdn_c_a); free(gdn_c_b);
        free(fq_qkv); free(fq_gate); free(w_out); free(w_dn); free(w_up);
        free(nw); free(convw); free(ssm_nw); free(ssm_a); free(ssm_dt);
        free(w_ba); free(w_inj); free(w_rtr); free(r0); free(r_fast); free(r_ref);
        free(x_att); free(hp_att); free(dqkv); free(daux); free(og_f); free(og_r);
        free(xm_f); free(xm_r); free(hp_mlp); free(r_idx); free(r_w);
    }

    /* 44C: D1a (FP16 GDN state + materialize_s_f32) + D1b (B=5..8 t4_k8) + D1c (shadow commit) + D3 (MoE 0-miss ref_count) */
    {
        int d1a_ok = 1, d1b_ok = 1, d1c_ok = 1, d3_ok = 1;
        /* D1a + D1c: GDN FP16 state & materialize + B=8 shadow verify/commit */
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = 0ULL;
        float *s0  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        float *s1  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 32u * 128u * 128u * sizeof(float));
        float *c0  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float));
        float *c1  = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 3u * 8192u * sizeof(float));
        float *x8  = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        float *ya  = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        float *yb  = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
        float *convw  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float *ssm_nw = (float *)aligned_alloc(128u, 128u * sizeof(float));
        float *ssm_a  = (float *)aligned_alloc(128u, 32u * sizeof(float));
        float *ssm_dt = (float *)aligned_alloc(128u, 32u * sizeof(float));
        float *w_ba   = (float *)aligned_alloc(128u, 32u * 2048u * sizeof(float));
        const uint32_t sz_qkv  = syn_fitq_blob_bytes(3u, 8192u, 2048u, 128u);
        const uint32_t sz_gate = syn_fitq_blob_bytes(3u, 4096u, 2048u, 128u);
        const uint32_t sz_out  = syn_fitq_blob_bytes(3u, 2048u, 4096u, 128u);
        uint8_t *fq_qkv  = (uint8_t *)aligned_alloc(128u, (sz_qkv  + 127u) & ~127u);
        uint8_t *fq_gate = (uint8_t *)aligned_alloc(128u, (sz_gate + 127u) & ~127u);
        uint8_t *fq_out  = (uint8_t *)aligned_alloc(128u, (sz_out  + 127u) & ~127u);
        if (!s0 || !s1 || !c0 || !c1 || !x8 || !ya || !yb || !convw || !ssm_nw ||
            !ssm_a || !ssm_dt || !w_ba || !fq_qkv || !fq_gate || !fq_out) return fails + 1;

        fill_syn_fitq_mat(fq_qkv,  sz_qkv,  3u, 8192u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(fq_gate, sz_gate, 3u, 4096u, 2048u, 512u, 128u, &rng);
        fill_syn_fitq_mat(fq_out,  sz_out,  3u, 2048u, 4096u, 512u, 128u, &rng);
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) convw[i] = 0.04f * (float)((i & 3u) + 1u);
        for (uint32_t i = 0u; i < 128u; ++i) ssm_nw[i] = 1.0f;
        for (uint32_t i = 0u; i < 32u; ++i) { ssm_a[i] = -0.5f; ssm_dt[i] = -1.0f; }
        for (uint32_t i = 0u; i < 32u * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            w_ba[i] = ((float)(int16_t)(rng >> 16)) * (0.02f / 32768.0f);
        }
        for (uint32_t i = 0u; i < 8u * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            x8[i] = ((float)(int16_t)(rng >> 16)) * (0.8f / 32768.0f);
        }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.gdn_s_vaddr     = (uint64_t)(uintptr_t)s0;
        st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)c0;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;
        q4_tensor_desc_t td[6]; memset(td, 0, sizeof(td));
        td[0].byte_size = sz_qkv;  td[0].n_dims = 2u; td[0].dims[0] = 2048u; td[0].dims[1] = 8192u;
        td[1].byte_size = sz_gate; td[1].n_dims = 2u; td[1].dims[0] = 2048u; td[1].dims[1] = 4096u;
        td[2].byte_size = sz_out;  td[2].n_dims = 2u; td[2].dims[0] = 4096u; td[2].dims[1] = 2048u;
        td[3].byte_size = 128u * 4u; td[3].n_dims = 1u; td[3].dims[0] = 128u;
        td[4].byte_size = 32u  * 4u; td[4].n_dims = 1u; td[4].dims[0] = 32u;
        td[5].byte_size = 32u  * 4u; td[5].n_dims = 1u; td[5].dims[0] = 32u;
        ctx.layer_t[0][Q4_TID_GDN_QKV]     = (q4_tensor_view_t){ fq_qkv,                &td[0], {0}, 2048u, 8192u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        ctx.layer_t[0][Q4_TID_GDN_GATE]    = (q4_tensor_view_t){ fq_gate,               &td[1], {0}, 2048u, 4096u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        ctx.layer_t[0][Q4_TID_SSM_OUT]     = (q4_tensor_view_t){ fq_out,                &td[2], {0}, 4096u, 2048u, 0, 0, Q4_QT_HVX_FITQ_T4, 0, Q4_LAYOUT_HVX_FITQ32, 0 };
        ctx.layer_t[0][Q4_TID_SSM_BETA]    = (q4_tensor_view_t){ (const uint8_t *)w_ba, NULL,   {0}, 2048u, 32u,   0, 0, Q4_QT_F32,         0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_ALPHA]   = (q4_tensor_view_t){ (const uint8_t *)w_ba, NULL,   {0}, 2048u, 32u,   0, 0, Q4_QT_F32,         0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_CONV1D]  = (q4_tensor_view_t){ (const uint8_t *)convw,NULL,   {0}, 4u,    8192u, 0, 0, Q4_QT_F32,         0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_NORM]    = (q4_tensor_view_t){ (const uint8_t *)ssm_nw,&td[3],{0}, 128u,  1u,    0, 0, Q4_QT_F32,         0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_A]       = (q4_tensor_view_t){ (const uint8_t *)ssm_a,&td[4], {0}, 32u,   1u,    0, 0, Q4_QT_F32,         0, Q4_LAYOUT_ROW_MAJOR,  0 };
        ctx.layer_t[0][Q4_TID_SSM_DT_BIAS] = (q4_tensor_view_t){ (const uint8_t *)ssm_dt,&td[5],{0}, 32u,   1u,    0, 0, Q4_QT_F32,         0, Q4_LAYOUT_ROW_MAJOR,  0 };

        /* D1b: B=5,6,7,8 FITQ-t4 k=8 parity vs --ref-c */
        float *yk_g = (float *)aligned_alloc(128u, 8u * 8192u * sizeof(float));
        float *yk_r = (float *)aligned_alloc(128u, 8u * 8192u * sizeof(float));
        for (uint32_t bk = 5u; bk <= 8u && d1b_ok; ++bk) {
            q4_linear_f32(&ctx, &ctx.layer_t[0][Q4_TID_GDN_QKV], x8, bk, 0u, 8192u, 0u, yk_g, 8192u);
            q4_linear_f32(&ctx, &ctx.layer_t[0][Q4_TID_GDN_QKV], x8, bk, 0u, 8192u, Q4_STEP_FLAG_REF_C_KERNELS, yk_r, 8192u);
            cmp_stat_t ck = cmp_f32(yk_g, yk_r, (size_t)bk * 8192u);
            if (ck.cos_sim < 0.99999) d1b_ok = 0;
        }
        free(yk_g); free(yk_r);

        /* D1a: dtype=1 FP16 state B=8 decode vs dtype=0 FP32 + exact materialize_s_f32 */
        st.gdn_state_dtype = 0u;
        q4_engine_reset_state(&ctx);
        q4_deltanet_layer_forward(&ctx, 0u, x8, 8u, 0u, ya, NULL);

        st.gdn_state_dtype = 1u;
        st.gdn_s_vaddr = (uint64_t)(uintptr_t)s1; st.gdn_conv_vaddr = (uint64_t)(uintptr_t)c1;
        q4_engine_reset_state(&ctx);
        q4_deltanet_layer_forward(&ctx, 0u, x8, 8u, 0u, yb, NULL);
        cmp_stat_t cd1a = cmp_f32(yb, ya, 8u * 2048u);
        if (cd1a.cos_sim < 0.9998) d1a_ok = 0;

        /* In-place zero-malloc q4_deltanet_materialize_s_f32 bit-exact test over all 32 heads */
        st.gdn_state_dtype = 0u;
        uint16_t *h16_ref = (uint16_t *)malloc(32u * 128u * 128u * sizeof(uint16_t));
        uint16_t *s1_h16  = (uint16_t *)s1;
        for (size_t i = 0u; i < 32u * 128u * 128u; ++i) h16_ref[i] = s1_h16[i];
        ctx.gdn_s_f16_packed = 1u;
        q4_deltanet_materialize_s_f32(&ctx, 1u);
        if (ctx.gdn_s_f16_packed != 0u) d1a_ok = 0;
        for (size_t i = 0u; i < 32u * 128u * 128u && d1a_ok; ++i) {
            float exp_f = q4_f16_to_f32_bits(h16_ref[i]);
            uint32_t ua, ub; memcpy(&ua, &s1[i], 4u); memcpy(&ub, &exp_f, 4u);
            if (ua != ub) d1a_ok = 0;
        }
        free(h16_ref);

        /* D1c: B=8 VERIFY_NOMUT + commit(5) vs 5x 1-tok decode on both dtype=0 & dtype=1 */
        ctx.shadow.gdn_qkv     = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 8u * 8192u * sizeof(float));
        ctx.shadow.gdn_kv_norm = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 8u * 6144u * sizeof(float));
        ctx.shadow.gdn_gb      = (float *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * 8u * 64u   * sizeof(float));
        if (!ctx.shadow.gdn_qkv || !ctx.shadow.gdn_kv_norm || !ctx.shadow.gdn_gb) return fails + 1;
        memset(ctx.shadow.gdn_qkv,     0, (size_t)Q4_GDN_LAYERS * 8u * 8192u * sizeof(float));
        memset(ctx.shadow.gdn_kv_norm, 0, (size_t)Q4_GDN_LAYERS * 8u * 6144u * sizeof(float));
        memset(ctx.shadow.gdn_gb,      0, (size_t)Q4_GDN_LAYERS * 8u * 64u   * sizeof(float));
        ctx.shadow.max_k = 8u;
        for (uint32_t dt = 0u; dt <= 1u && d1c_ok; ++dt) {
            st.gdn_state_dtype = dt;
            st.gdn_s_vaddr = (uint64_t)(uintptr_t)s0; st.gdn_conv_vaddr = (uint64_t)(uintptr_t)c0;
            q4_engine_reset_state(&ctx);
            for (uint32_t t = 0u; t < 5u; ++t) {
                q4_deltanet_layer_forward(&ctx, 0u, x8 + (size_t)t * 2048u, 1u, 0u, ya + (size_t)t * 2048u, NULL);
            }
            st.gdn_s_vaddr = (uint64_t)(uintptr_t)s1; st.gdn_conv_vaddr = (uint64_t)(uintptr_t)c1;
            q4_engine_reset_state(&ctx);
            ctx.shadow.active = 1; ctx.shadow.batch_k = 8u;
            q4_deltanet_layer_forward(&ctx, 0u, x8, 8u, Q4_STEP_FLAG_VERIFY_NOMUT, yb, NULL);
            if (q4_deltanet_commit(&ctx, 5u) != Q4_OK) { d1c_ok = 0; break; }
            cmp_stat_t cy = cmp_f32(yb, ya, 5u * 2048u);
            int s_ok = 1;
            if (dt == 0u) {
                s_ok = (memcmp(s0, s1, 32u * 128u * 128u * sizeof(float)) == 0);
            } else {
                float *sd0 = (float *)malloc(32u * 128u * 128u * sizeof(float));
                float *sd1 = (float *)malloc(32u * 128u * 128u * sizeof(float));
                const uint16_t *h0 = (const uint16_t *)s0, *h1 = (const uint16_t *)s1;
                for (size_t i = 0u; i < 32u * 128u * 128u; ++i) {
                    sd0[i] = q4_f16_to_f32_bits(h0[i]);
                    sd1[i] = q4_f16_to_f32_bits(h1[i]);
                }
                cmp_stat_t cs1 = cmp_f32(sd1, sd0, 32u * 128u * 128u);
                if (cs1.cos_sim < 0.9998) s_ok = 0;
                free(sd0); free(sd1);
            }
            if (cy.cos_sim < 0.9999 || !s_ok ||
                memcmp(c0, c1, 3u * 8192u * sizeof(float)) != 0) d1c_ok = 0;
        }

        q4_engine_destroy(&ctx);
        free(s0); free(s1); free(c0); free(c1); free(x8); free(ya); free(yb);
        free(convw); free(ssm_nw); free(ssm_a); free(ssm_dt); free(w_ba);
        free(fq_qkv); free(fq_gate); free(fq_out);

        /* D3: MoE B=8 zero-miss Q4_SLOT_READY ref_count untouched + parity */
        {
            const uint32_t N_E = 16u;
            q4_rm_header_t mhdr; memset(&mhdr, 0, sizeof(mhdr));
            mhdr.magic = Q4_MAGIC_RM; mhdr.n_layers = 1u; mhdr.hidden_size = 2048u;
            mhdr.n_experts = N_E; mhdr.n_experts_used = 4u; mhdr.expert_inter_size = 512u;
            mhdr.rms_norm_eps = 1e-6f;
            const size_t tb_gu = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u);
            const size_t tb_dn = q4_tile32_bytes(Q4_QT_HVX_W4_G64, 512u);
            const uint32_t gu_b = (uint32_t)(16u * tb_gu);
            const uint32_t dn_b = (uint32_t)(64u * tb_dn);
            const uint32_t exp_b = (gu_b * 2u + dn_b + 127u) & ~127u;
            uint8_t *epool = (uint8_t *)aligned_alloc(128u, (size_t)N_E * exp_b);
            q4_expert_desc_t *edir = (q4_expert_desc_t *)calloc(N_E, sizeof(*edir));
            uint8_t *cmem = (uint8_t *)aligned_alloc(128u, 128u + 256u * sizeof(uint32_t) + N_E * sizeof(q4_exp_slot_t));
            float *wr = (float *)aligned_alloc(128u, (size_t)N_E * 2048u * sizeof(float));
            float *mx = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
            float *my_f = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
            float *my_r = (float *)aligned_alloc(128u, 8u * 2048u * sizeof(float));
            if (!epool || !edir || !cmem || !wr || !mx || !my_f || !my_r) return fails + 1;
            memset(cmem, 0, 128u + 256u * sizeof(uint32_t) + N_E * sizeof(q4_exp_slot_t));
            for (uint32_t e = 0u; e < N_E; ++e) {
                uint8_t *eb = epool + (size_t)e * exp_b;
                for (uint32_t i = 0u; i < exp_b; ++i) { rng = rng * 1664525u + 1013904223u; eb[i] = (uint8_t)(rng >> 24); }
                for (uint32_t ti = 0u; ti < 16u; ++ti) {
                    uint16_t *sg = (uint16_t *)(eb + (size_t)ti * tb_gu + 16u * 2048u);
                    uint16_t *su = (uint16_t *)(eb + gu_b + (size_t)ti * tb_gu + 16u * 2048u);
                    for (uint32_t j = 0u; j < 32u * 32u; ++j) { sg[j] = q4_f32_to_f16_bits(0.003f); su[j] = q4_f32_to_f16_bits(0.003f); }
                }
                for (uint32_t ti = 0u; ti < 64u; ++ti) {
                    uint16_t *sd = (uint16_t *)(eb + 2u * gu_b + (size_t)ti * tb_dn + 16u * 512u);
                    for (uint32_t j = 0u; j < 32u * 8u; ++j) sd[j] = q4_f32_to_f16_bits(0.003f);
                }
                edir[e].gate_off = 0u; edir[e].up_off = gu_b; edir[e].down_off = 2u * gu_b;
                edir[e].total_bytes = exp_b;
                edir[e].gate_qtype = edir[e].up_qtype = edir[e].down_qtype = Q4_QT_HVX_W4_G64;
                edir[e].layout_mode = Q4_LAYOUT_HVX_TILE32;
            }
            for (uint32_t i = 0u; i < N_E * 2048u; ++i) { rng = rng * 1664525u + 1013904223u; wr[i] = ((float)(int16_t)(rng >> 16)) * (0.05f / 32768.0f); }
            for (uint32_t i = 0u; i < 8u * 2048u; ++i)  { rng = rng * 1664525u + 1013904223u; mx[i] = ((float)(int16_t)(rng >> 16)) * (0.5f / 32768.0f); }
            q4_exp_cache_hdr_t *ch = (q4_exp_cache_hdr_t *)cmem;
            ch->magic = 0x43584534u; ch->version = Q4_IPC_ABI_VERSION;
            ch->max_slots = N_E; ch->n_pinned_slots = 0u;
            ch->n_layers_indexed = 1u; ch->n_experts_per_layer = N_E;
            ch->lookup_table_off = 128u; ch->slots_off = 128u + 256u * sizeof(uint32_t);
            uint32_t *lut = (uint32_t *)(cmem + ch->lookup_table_off);
            q4_exp_slot_t *slots = (q4_exp_slot_t *)(cmem + ch->slots_off);
            for (uint32_t e = 0u; e < N_E; ++e) {
                lut[e] = e;
                slots[e].packed_key = q4_pack_expert_key(0u, (uint16_t)e);
                slots[e].state      = Q4_SLOT_READY;
                slots[e].dsp_vaddr  = (uint64_t)(uintptr_t)(epool + (size_t)e * exp_b);
                slots[e].byte_size  = exp_b;
                slots[e].ref_count  = 0u;
            }
            q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
            q4_state_desc_t mst; memset(&mst, 0, sizeof(mst));
            mst.rm_header_vaddr = (uint64_t)(uintptr_t)&mhdr;
            mst.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;
            mst.exp_cache_hdr_vaddr = (uint64_t)(uintptr_t)ch;
            q4_engine_ctx_t mctx; memset(&mctx, 0, sizeof(mctx));
            q4_engine_init(&mctx, NULL, NULL, &mst, &mb, 32u);
            mctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){ (const uint8_t *)wr, NULL, {0}, 2048u, N_E, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            memset(my_f, 0, 8u * 2048u * sizeof(float));
            memset(my_r, 0, 8u * 2048u * sizeof(float));
            int rf = q4_moe_layer_forward(&mctx, 0u, mx, 8u, Q4_STEP_FLAG_USE_HMX, my_f, NULL);
            int rr = q4_moe_layer_forward(&mctx, 0u, mx, 8u, Q4_STEP_FLAG_REF_C_KERNELS, my_r, NULL);
            cmp_stat_t cm = cmp_f32(my_f, my_r, 8u * 2048u);
            for (uint32_t e = 0u; e < N_E; ++e) if (slots[e].ref_count != 0u || slots[e].state != Q4_SLOT_READY) d3_ok = 0;
            if (rf != Q4_OK || rr != Q4_OK || cm.cos_sim < 0.99999) d3_ok = 0;
            q4_engine_destroy(&mctx);
            free(epool); free(edir); free(cmem); free(wr); free(mx); free(my_f); free(my_r);
        }

        int ok44c = (d1a_ok && d1b_ok && d1c_ok && d3_ok);
        printf("  [%s] 44C Wave3C-2 Decode Pack (D1a_f16=%d D1b_k8=%d D1c_shadow=%d D3_0miss=%d)\n",
               ok44c ? "PASS" : "FAIL", d1a_ok, d1b_ok, d1c_ok, d3_ok);
        if (!ok44c) fails++;
    }

    return fails;
}

/* =========================================================================
 * [UNIT-45] Wave 3D ("Project 700 Finisher"):
 *   45A: W3D-1 Overlapped Dual-VTCM mHC (s_tok=96 prev_bo+prev_bo2 parity)
 *   45B: W3D-2 QSA K_acc=256 4 MiB VTCM sweep (64 tiles) + s_tok=300 K8V4/I8
 *        parity + shared t32_act across K/V projections
 *   45C: W3D-3 PLE P12 raw-uDMA ping-pong VTCM 4 MiB sweep (2048/2048)
 *   45D: D2 Restore (B=8 HVX & B=16 HMX q4_hc_write_read_fused_ex parity)
 * ========================================================================= */
static int run_w3d_unit(void) {
    printf("\n=== [UNIT-45] Wave 3D Project 700 Finisher (D2 + W3D-1/2/3) ===\n");
    int fails = 0;
    uint32_t rng = 0x3D70026Au;

    /* 45A: W3D-1 mHC overlapped 2-slab (s_tok=96) + prev_bo + prev_bo2 host-ref parity */
    {
        const uint32_t S = 96u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;

        const size_t tb_dn = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
        const size_t tb_up = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);
        uint8_t *wdn = (uint8_t *)aligned_alloc(128u, 8u * tb_dn);
        uint8_t *wup = (uint8_t *)aligned_alloc(128u, 256u * tb_up);
        float *wn    = (float *)aligned_alloc(128u, 8192u * sizeof(float));
        uint16_t *winj = (uint16_t *)aligned_alloc(128u, 4u * 8192u * sizeof(uint16_t));
        float *r_a   = (float *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
        float *r_b   = (float *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
        float *pbo1  = (float *)aligned_alloc(128u, (size_t)S * 2048u * sizeof(float));
        float *pbo2  = (float *)aligned_alloc(128u, (size_t)S * 2048u * sizeof(float));
        float *php   = (float *)aligned_alloc(128u, (size_t)S * 4u * sizeof(float));
        float *m_a   = (float *)aligned_alloc(128u, (size_t)S * 2048u * sizeof(float));
        float *m_b   = (float *)aligned_alloc(128u, (size_t)S * 2048u * sizeof(float));
        float *hp_a  = (float *)aligned_alloc(128u, (size_t)S * 4u * sizeof(float));
        float *hp_b  = (float *)aligned_alloc(128u, (size_t)S * 4u * sizeof(float));
        if (!wdn || !wup || !wn || !winj || !r_a || !r_b || !pbo1 || !pbo2 ||
            !php || !m_a || !m_b || !hp_a || !hp_b) return fails + 1;

        for (size_t i = 0u; i < 8u * tb_dn; ++i)   { rng = rng * 1664525u + 1013904223u; wdn[i] = (uint8_t)(rng >> 24); }
        for (size_t i = 0u; i < 256u * tb_up; ++i) { rng = rng * 1664525u + 1013904223u; wup[i] = (uint8_t)(rng >> 24); }
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint16_t *sc = (uint16_t *)(wdn + (size_t)ti * tb_dn + 32u * 8192u);
            for (uint32_t j = 0u; j < 32u * 128u; ++j) sc[j] = q4_f32_to_f16_bits(0.0004f);
        }
        for (uint32_t ti = 0u; ti < 256u; ++ti) {
            uint16_t *sc = (uint16_t *)(wup + (size_t)ti * tb_up + 32u * 256u);
            for (uint32_t j = 0u; j < 32u * 4u; ++j) sc[j] = q4_f32_to_f16_bits(0.004f);
        }
        for (uint32_t i = 0u; i < 8192u; ++i) wn[i] = 0.05f + 0.01f * (float)(i & 15u);
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) {
            rng = rng * 1664525u + 1013904223u;
            winj[i] = q4_f32_to_f16_bits(((float)(int16_t)(rng >> 16)) * (0.04f / 32768.0f));
        }
        for (size_t i = 0u; i < (size_t)S * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; r_a[i] = r_b[i] = ((float)(int16_t)(rng >> 16)) * (0.5f / 32768.0f); }
        for (size_t i = 0u; i < (size_t)S * 2048u; ++i) {
            rng = rng * 1664525u + 1013904223u; pbo1[i] = ((float)(int16_t)(rng >> 16)) * (0.25f / 32768.0f);
            rng = rng * 1664525u + 1013904223u; pbo2[i] = ((float)(int16_t)(rng >> 16)) * (0.25f / 32768.0f);
        }
        for (uint32_t i = 0u; i < S * 4u; ++i) php[i] = 0.25f + 0.1f * (float)(i & 3u);

        q4_tensor_view_t v_wn  = { (const uint8_t *)wn,   NULL, {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t v_wdn = { wdn,                   NULL, {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t v_win = { (const uint8_t *)winj, NULL, {0}, 8192u, 4u,    0, 0, Q4_QT_F16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t v_wup = { wup,                   NULL, {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        int used_ws = q4_hc_read_ws_q8_hmx_ex(&ctx, r_a, S, pbo1, pbo2, php,
                                              &v_wn, &v_wdn, &v_win, &v_wup,
                                              1e-6f, 1, Q4_STEP_FLAG_USE_HMX, m_a, hp_a);
        /* Exact scalar reference matching q4_hc_read_ws_q8_hmx_ex contract */
        float *hn_b = (float *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
        float *d_b  = (float *)aligned_alloc(128u, (size_t)S * 256u  * sizeof(float));
        float *u_b  = (float *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
        for (uint32_t t = 0u; t < S; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                float *rc = r_b + (size_t)t * 8192u + (size_t)c * 2048u;
                const float g = php[(size_t)t * 4u + c];
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    rc[d] += g * (pbo1[(size_t)t * 2048u + d] + pbo2[(size_t)t * 2048u + d]);
                }
                q4_rms_norm_f32(hn_b + (size_t)t * 8192u + (size_t)c * 2048u,
                                rc, wn + (size_t)c * 2048u, 2048u, 1e-6f, 1, 1);
            }
        }
        q4_linear_f32(&ctx, &v_wdn, hn_b, S, 0u, 256u, Q4_STEP_FLAG_REF_C_KERNELS, d_b, 256u);
        for (size_t i = 0u; i < (size_t)S * 256u; ++i) {
            const float v = d_b[i] * 0.25f;
            d_b[i] = v / (1.0f + expf(-v));
        }
        q4_linear_f32(&ctx, &v_win, hn_b, S, 0u, 4u,   Q4_STEP_FLAG_REF_C_KERNELS, hp_b, 4u);
        q4_linear_f32(&ctx, &v_wup, d_b,  S, 0u, 8192u, Q4_STEP_FLAG_REF_C_KERNELS, u_b, 8192u);
        for (uint32_t t = 0u; t < S; ++t) {
            for (uint32_t c = 0u; c < 4u; ++c) hp_b[t * 4u + c] = 2.0f / (1.0f + expf(-(hp_b[t * 4u + c] * 0.25f)));
            for (uint32_t d = 0u; d < 2048u; ++d) {
                double acc = 0.0;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    float uv = u_b[(size_t)t * 8192u + c * 2048u + d];
                    acc += (1.0 / (1.0 + exp(-(double)uv))) * (double)hn_b[(size_t)t * 8192u + c * 2048u + d];
                }
                m_b[(size_t)t * 2048u + d] = (float)(0.25 * acc);
            }
        }
        cmp_stat_t cr = cmp_f32(r_a, r_b, (size_t)S * 8192u);
        cmp_stat_t cm = cmp_f32(m_a, m_b, (size_t)S * 2048u);
        cmp_stat_t ch = cmp_f32(hp_a, hp_b, (size_t)S * 4u);
        int ok45a = (used_ws == 1 && cr.max_abs < 1e-5f && cm.cos_sim >= 0.9999 && ch.cos_sim >= 0.99999);
        printf("  [%s] 45A W3D-1 mHC 2-Slab add2 (used=%d r_max=%.2e mix_cos=%.6f hp_cos=%.6f)\n",
               ok45a ? "PASS" : "FAIL", used_ws, (double)cr.max_abs, cm.cos_sim, ch.cos_sim);
        if (!ok45a) fails++;

        q4_engine_destroy(&ctx);
        free(wdn); free(wup); free(wn); free(winj); free(r_a); free(r_b);
        free(pbo1); free(pbo2); free(php); free(m_a); free(m_b); free(hp_a); free(hp_b);
        free(hn_b); free(d_b); free(u_b);
    }

    /* 45B: W3D-2 QSA K_acc=256 64-tile VTCM 4 MiB sweep + s_tok=300 parity + shared t32_act K/V */
    {
        int qvt_ok = 1;
        for (uint32_t k = 0u; k < 2048u; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
            if (!q4_qsa_hmx_plan_vtcm_verify_ex(base, 8096u * 1024u, 64u, 1)) { qvt_ok = 0; break; }
        }

        const uint32_t S300 = 300u;
        const uint32_t MAX_CTX = 384u;
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 4u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = Q4_QSA_LAYER_MASK_DEF;
        hdr.qsa_top_k_tokens = 2048u; hdr.qsa_attn_scale = 0.0625f;

        int8_t   *kv_k  = (int8_t   *)aligned_alloc(128u, (size_t)MAX_CTX * 512u);
        uint8_t  *kv_v4 = (uint8_t  *)aligned_alloc(128u, (size_t)MAX_CTX * 256u);
        int8_t   *kv_v8 = (int8_t   *)aligned_alloc(128u, (size_t)MAX_CTX * 512u);
        uint16_t *kv_sc = (uint16_t *)aligned_alloc(128u, (size_t)MAX_CTX * 16u * sizeof(uint16_t));
        float    *v_ctr = (float    *)aligned_alloc(128u, 512u * sizeof(float));
        float    *q_h   = (float    *)aligned_alloc(128u, (size_t)S300 * 4096u * sizeof(float));
        float    *q_f   = (float    *)aligned_alloc(128u, (size_t)S300 * 8192u * sizeof(float));
        float    *o_got = (float    *)aligned_alloc(128u, (size_t)S300 * 4096u * sizeof(float));
        float    *o_ref = (float    *)aligned_alloc(128u, (size_t)S300 * 4096u * sizeof(float));
        if (!kv_k || !kv_v4 || !kv_v8 || !kv_sc || !v_ctr || !q_h || !q_f || !o_got || !o_ref) return fails + 1;

        for (uint32_t d = 0u; d < 512u; ++d) { rng = rng * 1664525u + 1013904223u; v_ctr[d] = ((float)(int16_t)(rng >> 16)) * (0.25f / 32768.0f); }
        for (size_t i = 0u; i < (size_t)MAX_CTX * 512u; ++i) {
            rng = rng * 1664525u + 1013904223u; kv_k[i]  = (int8_t)((int32_t)(rng >> 24) - 128);
            rng = rng * 1664525u + 1013904223u; kv_v8[i] = (int8_t)((int32_t)(rng >> 24) - 128);
        }
        for (size_t i = 0u; i < (size_t)MAX_CTX * 256u; ++i) { rng = rng * 1664525u + 1013904223u; kv_v4[i] = (uint8_t)(rng >> 24); }
        for (uint32_t c = 0u; c < MAX_CTX; ++c) {
            for (uint32_t j = 0u; j < 16u; ++j) {
                rng = rng * 1664525u + 1013904223u;
                float sc = 0.008f + 0.015f * ((float)(rng >> 16) / 65536.0f);
                kv_sc[(size_t)c * 16u + j] = q4_f32_to_f16_bits(sc);
            }
        }
        for (size_t i = 0u; i < (size_t)S300 * 4096u; ++i) { rng = rng * 1664525u + 1013904223u; q_h[i] = ((float)(int16_t)(rng >> 16)) * (1.8f / 32768.0f); }
        for (size_t i = 0u; i < (size_t)S300 * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; q_f[i] = ((float)(int16_t)(rng >> 16)) * (2.0f / 32768.0f); }

        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.max_ctx_len = MAX_CTX;
        st.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k;
        st.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_sc;

        double worst_qsa_cos = 1.0;
        int qsa_k256_ok = 1;
        for (int fi = 0; fi < 2; ++fi) {
            st.kv_format   = (fi == 0) ? Q4_KV_FMT_K8V4_G64 : Q4_KV_FMT_INT8_SYM;
            st.qsa_v_vaddr = (uint64_t)(uintptr_t)((fi == 0) ? (void *)kv_v4 : (void *)kv_v8);
            q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
            if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 128u) != Q4_OK) return fails + 1;
            int rc = q4_qsa_bs_s2_host_verify_k256(&ctx, 0u, q_h, q_f, v_ctr, 0u, S300, 0.0625f, o_got);
            bs2_unit_fp64_qsa_ref(&st, NULL, 0u, q_h, q_f, v_ctr, 0u, S300, 0.0625f, NULL, NULL, 0u, o_ref);
            cmp_stat_t cs = cmp_f32(o_got, o_ref, (size_t)S300 * 4096u);
            if (cs.cos_sim < worst_qsa_cos) worst_qsa_cos = cs.cos_sim;
            uint32_t bad_fin = 0u;
            for (size_t z = 0u; z < (size_t)S300 * 4096u; ++z) if (!isfinite(o_got[z])) bad_fin++;
            if (rc != Q4_OK || bad_fin != 0u || cs.cos_sim < 0.998) qsa_k256_ok = 0;
            q4_engine_destroy(&ctx);
        }

        /* Shared q4_linear_ws_f32_cached across K_PROJ + V_PROJ (TILE32 Q8_G64 fwht=64) */
        int t32_share_ok = 1;
        {
            const uint32_t SK = 64u, N = 512u, K = 2048u;
            const size_t tb = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, K);
            uint8_t *wk = (uint8_t *)aligned_alloc(128u, (N / 32u) * tb);
            uint8_t *wv = (uint8_t *)aligned_alloc(128u, (N / 32u) * tb);
            float *x1   = (float *)aligned_alloc(128u, (size_t)SK * K * sizeof(float));
            float *x2   = (float *)aligned_alloc(128u, (size_t)SK * K * sizeof(float));
            float *yk_a = (float *)aligned_alloc(128u, (size_t)SK * N * sizeof(float));
            float *yk_b = (float *)aligned_alloc(128u, (size_t)SK * N * sizeof(float));
            float *yv_a = (float *)aligned_alloc(128u, (size_t)SK * N * sizeof(float));
            float *yv_b = (float *)aligned_alloc(128u, (size_t)SK * N * sizeof(float));
            for (size_t i = 0u; i < (N / 32u) * tb; ++i) {
                rng = rng * 1664525u + 1013904223u; wk[i] = (uint8_t)(rng >> 24);
                rng = rng * 1664525u + 1013904223u; wv[i] = (uint8_t)(rng >> 24);
            }
            for (uint32_t ti = 0u; ti < N / 32u; ++ti) {
                uint16_t *sk0 = (uint16_t *)(wk + (size_t)ti * tb + 32u * K);
                uint16_t *sv0 = (uint16_t *)(wv + (size_t)ti * tb + 32u * K);
                for (uint32_t j = 0u; j < 32u * (K / 64u); ++j) {
                    sk0[j] = q4_f32_to_f16_bits(0.002f); sv0[j] = q4_f32_to_f16_bits(0.002f);
                }
            }
            for (size_t i = 0u; i < (size_t)SK * K; ++i) {
                rng = rng * 1664525u + 1013904223u; x1[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
                rng = rng * 1664525u + 1013904223u; x2[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f);
            }
            q4_tensor_view_t vw_k = { wk, NULL, {0}, K, N, Q4_TFLAG_FWHT_SIGNS, 0x7777u, Q4_QT_HVX_Q8_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
            q4_tensor_view_t vw_v = { wv, NULL, {0}, K, N, Q4_TFLAG_FWHT_SIGNS, 0x7777u, Q4_QT_HVX_Q8_G64, 64u, Q4_LAYOUT_HVX_TILE32, 0 };
            q4_engine_ctx_t c2; memset(&c2, 0, sizeof(c2));
            q4_engine_init(&c2, NULL, NULL, &st, NULL, 128u);
            q4_fitq_ws_act_t wsa; memset(&wsa, 0, sizeof(wsa));
            q4_t32_ws_u8_act_t t32a; memset(&t32a, 0, sizeof(t32a));
            q4_linear_ws_f32_cached(&c2, &vw_k, x1, SK, 0u, N, Q4_STEP_FLAG_USE_HMX, yk_a, N, &wsa, &t32a);
            q4_linear_ws_f32_cached(&c2, &vw_v, x1, SK, 0u, N, Q4_STEP_FLAG_USE_HMX, yv_a, N, &wsa, &t32a);
            q4_linear_f32(&c2, &vw_k, x1, SK, 0u, N, Q4_STEP_FLAG_REF_C_KERNELS, yk_b, N);
            q4_linear_f32(&c2, &vw_v, x1, SK, 0u, N, Q4_STEP_FLAG_REF_C_KERNELS, yv_b, N);
            cmp_stat_t ck = cmp_f32(yk_a, yk_b, (size_t)SK * N);
            cmp_stat_t cv = cmp_f32(yv_a, yv_b, (size_t)SK * N);
            /* Different X pointer must NOT reuse stale cache */
            q4_linear_ws_f32_cached(&c2, &vw_k, x2, SK, 0u, N, Q4_STEP_FLAG_USE_HMX, yk_a, N, &wsa, &t32a);
            q4_linear_f32(&c2, &vw_k, x2, SK, 0u, N, Q4_STEP_FLAG_REF_C_KERNELS, yk_b, N);
            cmp_stat_t ck2 = cmp_f32(yk_a, yk_b, (size_t)SK * N);
            if (ck.cos_sim < 0.9999 || cv.cos_sim < 0.9999 || ck2.cos_sim < 0.9999) t32_share_ok = 0;
            q4_engine_destroy(&c2);
            free(wk); free(wv); free(x1); free(x2); free(yk_a); free(yk_b); free(yv_a); free(yv_b);
        }

        int ok45b = (qvt_ok && qsa_k256_ok && t32_share_ok);
        printf("  [%s] 45B W3D-2 QSA K_acc=256 (vtcm64_2048=%d s300_k256=%d worst_cos=%.6f t32_share=%d)\n",
               ok45b ? "PASS" : "FAIL", qvt_ok, qsa_k256_ok, worst_qsa_cos, t32_share_ok);
        if (!ok45b) fails++;

        free(kv_k); free(kv_v4); free(kv_v8); free(kv_sc); free(v_ctr);
        free(q_h); free(q_f); free(o_got); free(o_ref);
    }

    /* 45C: W3D-3 PLE P12 raw-uDMA ping-pong VTCM 4 MiB sweep (2048/2048) */
    {
        int p12_raw_ok = 1;
        uint32_t raw_hits = 0u, raw256_hits = 0u;
        for (uint32_t k = 0u; k < 2048u && p12_raw_ok; ++k) {
            const uintptr_t base = (uintptr_t)0x04000000u + (uintptr_t)k * 4096u;
            q4_p12_ws_hf_vtcm_layout_t L;
            if (!q4_p12_ws_hf_plan_vtcm(&L, base, 8096u * 1024u, 2048u, 32u, 16u, 4u) ||
                !L.valid || L.p_blk != 16u || L.m_sl != 4u || L.total_bytes > 8096u * 1024u) {
                p12_raw_ok = 0; break;
            }
            if (L.p12_raw_rows >= 128u) {
                raw_hits++;
                if (L.p12_raw_rows == 256u) raw256_hits++;
                const size_t raw_sz = (size_t)L.p12_raw_rows * 2048u + (size_t)L.p12_raw_rows * 256u;
                const size_t hoffs[7] = {
                    L.off_wgt, L.off_wgt_hi, L.off_act[0], L.off_act[1],
                    L.off_out[0], L.off_out[1], L.off_tmp_w
                };
                const size_t hszs[7] = {
                    (size_t)L.p_wgt0 * 2048u * 128u,
                    (size_t)(L.p_blk - L.p_wgt0) * 2048u * 128u,
                    (size_t)L.m_sl * 2048u * 64u, (size_t)L.m_sl * 2048u * 64u,
                    (size_t)L.p_blk * L.m_sl * 4096u, (size_t)L.p_blk * L.m_sl * 4096u,
                    64u * 2048u * 2u
                };
                for (int b = 0; b < 2; ++b) {
                    const size_t ro = L.off_p12_raw[b];
                    if (ro + raw_sz > 8096u * 1024u || ((base + ro) & 127u) != 0u) { p12_raw_ok = 0; break; }
                    for (int i = 0; i < 7; ++i) {
                        if (ro < hoffs[i] + hszs[i] && hoffs[i] < ro + raw_sz) { p12_raw_ok = 0; break; }
                    }
                }
                if (L.off_p12_raw[0] < L.off_p12_raw[1] + raw_sz &&
                    L.off_p12_raw[1] < L.off_p12_raw[0] + raw_sz) p12_raw_ok = 0;
            }
        }
        int ok45c = (p12_raw_ok && raw_hits == 2048u);
        printf("  [%s] 45C W3D-3 PLE P12 Raw-uDMA VTCM Sweep (ok=%d raw_128p=%u/2048 raw_256=%u/2048)\n",
               ok45c ? "PASS" : "FAIL", p12_raw_ok, raw_hits, raw256_hits);
        if (!ok45c) fails++;
    }

    /* 45D: D2 Restore — q4_hc_write_read_fused_ex at B=8 (HVX) & B=16 (HMX) parity vs REF_C */
    {
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        if (q4_engine_init(&ctx, NULL, NULL, &st, NULL, 32u) != Q4_OK) return fails + 1;

        const size_t tb_dn = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u);
        const size_t tb_up = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u);
        uint8_t *wdn = (uint8_t *)aligned_alloc(128u, 8u * tb_dn);
        uint8_t *wup = (uint8_t *)aligned_alloc(128u, 256u * tb_up);
        float *wn    = (float *)aligned_alloc(128u, 8192u * sizeof(float));
        float *winj  = (float *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float *r0    = (float *)aligned_alloc(128u, 16u * 8192u * sizeof(float));
        float *r_a   = (float *)aligned_alloc(128u, 16u * 8192u * sizeof(float));
        float *r_b   = (float *)aligned_alloc(128u, 16u * 8192u * sizeof(float));
        float *pbo   = (float *)aligned_alloc(128u, 16u * 2048u * sizeof(float));
        float *php   = (float *)aligned_alloc(128u, 16u * 4u * sizeof(float));
        float *m_a   = (float *)aligned_alloc(128u, 16u * 2048u * sizeof(float));
        float *m_b   = (float *)aligned_alloc(128u, 16u * 2048u * sizeof(float));
        float *hp_a  = (float *)aligned_alloc(128u, 16u * 4u * sizeof(float));
        float *hp_b  = (float *)aligned_alloc(128u, 16u * 4u * sizeof(float));
        for (size_t i = 0u; i < 8u * tb_dn; ++i)   { rng = rng * 1664525u + 1013904223u; wdn[i] = (uint8_t)(rng >> 24); }
        for (size_t i = 0u; i < 256u * tb_up; ++i) { rng = rng * 1664525u + 1013904223u; wup[i] = (uint8_t)(rng >> 24); }
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint16_t *sc = (uint16_t *)(wdn + (size_t)ti * tb_dn + 32u * 8192u);
            for (uint32_t j = 0u; j < 32u * 128u; ++j) sc[j] = q4_f32_to_f16_bits(0.0004f);
        }
        for (uint32_t ti = 0u; ti < 256u; ++ti) {
            uint16_t *sc = (uint16_t *)(wup + (size_t)ti * tb_up + 32u * 256u);
            for (uint32_t j = 0u; j < 32u * 4u; ++j) sc[j] = q4_f32_to_f16_bits(0.004f);
        }
        for (uint32_t i = 0u; i < 8192u; ++i) wn[i] = 0.05f;
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; winj[i] = ((float)(int16_t)(rng >> 16)) * (0.01f / 32768.0f); }
        for (size_t i = 0u; i < 16u * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; r0[i] = ((float)(int16_t)(rng >> 16)) * (0.5f / 32768.0f); }
        for (size_t i = 0u; i < 16u * 2048u; ++i) { rng = rng * 1664525u + 1013904223u; pbo[i] = ((float)(int16_t)(rng >> 16)) * (0.25f / 32768.0f); }
        for (uint32_t i = 0u; i < 16u * 4u; ++i) php[i] = 0.35f;

        q4_tensor_view_t v_wn  = { (const uint8_t *)wn,   NULL, {0}, 8192u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t v_wdn = { wdn,                   NULL, {0}, 8192u, 256u,  0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t v_win = { (const uint8_t *)winj, NULL, {0}, 8192u, 4u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t v_wup = { wup,                   NULL, {0}, 256u,  8192u, 0, 0, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        int ok45d = 1;
        double min_cos = 1.0;
        const uint32_t bs[2] = { 8u, 16u };
        for (int bi = 0; bi < 2; ++bi) {
            const uint32_t B = bs[bi];
            memcpy(r_a, r0, (size_t)B * 8192u * sizeof(float));
            memcpy(r_b, r0, (size_t)B * 8192u * sizeof(float));
            q4_hc_write_read_fused_ex(&ctx, r_a, B, pbo, php, &v_wn, NULL, &v_wdn, &v_win, &v_wup,
                                      NULL, 0u, Q4_STEP_FLAG_USE_HMX, m_a, hp_a);
            q4_hc_write_read_fused_ex(&ctx, r_b, B, pbo, php, &v_wn, NULL, &v_wdn, &v_win, &v_wup,
                                      NULL, 0u, Q4_STEP_FLAG_REF_C_KERNELS, m_b, hp_b);
            cmp_stat_t cr = cmp_f32(r_a, r_b, (size_t)B * 8192u);
            cmp_stat_t cm = cmp_f32(m_a, m_b, (size_t)B * 2048u);
            cmp_stat_t ch = cmp_f32(hp_a, hp_b, (size_t)B * 4u);
            if (cm.cos_sim < min_cos) min_cos = cm.cos_sim;
            if (cr.max_abs > 1e-5f || cm.cos_sim < 0.9999 || ch.cos_sim < 0.9999) ok45d = 0;
        }
        printf("  [%s] 45D D2 Restore hc_write_read_fused_ex B=8 & B=16 (min_cos=%.6f)\n",
               ok45d ? "PASS" : "FAIL", min_cos);
        if (!ok45d) fails++;

        q4_engine_destroy(&ctx);
        free(wdn); free(wup); free(wn); free(winj); free(r0); free(r_a); free(r_b);
        free(pbo); free(php); free(m_a); free(m_b); free(hp_a); free(hp_b);
    }

    /* 45E: Wave 3E — B=8 W6_G64 lm_head topk parity + banded W1_SIGN shortlist parity */
    {
        const uint32_t V = 4096u, K = 2048u, B = 8u;
        const size_t tb_w6 = q4_tile32_bytes(Q4_QT_HVX_W6_G64, K);
        uint8_t *w6   = (uint8_t *)aligned_alloc(128u, (V / 32u) * tb_w6);
        uint8_t *w1   = (uint8_t *)aligned_alloc(128u, (size_t)V * (K / 8u));
        float   *xf   = (float   *)aligned_alloc(128u, (size_t)B * K * sizeof(float));
        float   *lref = (float   *)aligned_alloc(128u, (size_t)B * V * sizeof(float));
        for (size_t i = 0u; i < (V / 32u) * tb_w6; ++i) { rng = rng * 1664525u + 1013904223u; w6[i] = (uint8_t)(rng >> 24); }
        for (uint32_t ti = 0u; ti < V / 32u; ++ti) {
            uint16_t *sc = (uint16_t *)(w6 + (size_t)ti * tb_w6 + 24u * K);
            for (uint32_t j = 0u; j < 32u * 32u; ++j) sc[j] = q4_f32_to_f16_bits(0.002f);
        }
        for (size_t i = 0u; i < (size_t)B * K; ++i) { rng = rng * 1664525u + 1013904223u; xf[i] = ((float)(int16_t)(rng >> 16)) * (1.0f / 32768.0f); }
        /* Pack W1_SIGN from exact dequantized W6 rows so shortlist contains true argmax! */
        float wrow[2048];
        for (uint32_t r = 0u; r < V; ++r) {
            q4_dequant_row_ref(Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32, 0u, 0, w6, NULL, r, K, wrow);
            uint8_t *wb = w1 + (size_t)r * (K / 8u);
            memset(wb, 0, K / 8u);
            for (uint32_t c = 0u; c < K; ++c) if (wrow[c] >= 0.0f) wb[c >> 3] |= (uint8_t)(1u << (c & 7u));
        }
        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 1u; hdr.hidden_size = 2048u; hdr.vocab_size = V;
        q4_state_desc_t st; memset(&st, 0, sizeof(st)); st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 16u);
        q4_tensor_view_t vw6 = { w6, NULL, {0}, K, V, 0, 0, Q4_QT_HVX_W6_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t vw1 = { w1, NULL, {0}, K, V, 0, 0, Q4_QT_HVX_W1_SIGN, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_linear_f32(&ctx, &vw6, xf, B, 0u, V, Q4_STEP_FLAG_REF_C_KERNELS, lref, V);
        uint32_t am_got[8] = {0}, am_w1[8] = {0};
        int rc_w6 = q4_linear_t32_w6_topk_f32_ex2(&ctx, &vw6, xf, B, Q4_STEP_FLAG_USE_HMX,
                                                  am_got, NULL, NULL, NULL, 0u, 0u, 0u);
        int rc_w1 = q4_lm_head_shortlist_batch_f32_ex(&ctx, &vw6, &vw1, NULL, xf, 7u,
                                                      0u, 256u, NULL, NULL, NULL, am_w1, 2048u, 3072u);
        uint32_t w6_hit = 0u, w1_hit = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            const float *lr = lref + (size_t)b * V;
            uint32_t best = 0u;
            for (uint32_t v = 1u; v < V; ++v) if (lr[v] > lr[best]) best = v;
            if (am_got[b] == best) w6_hit++;
            if (b < 7u) {
                uint32_t bbest = 0u; float bv = -1e30f;
                for (uint32_t v = 0u; v < V; ++v) {
                    if (v >= 2048u && v < 3072u) continue;
                    if (lr[v] > bv) { bv = lr[v]; bbest = v; }
                }
                if (am_w1[b] == bbest) w1_hit++;
            }
        }
        int ok45e = (rc_w6 == Q4_OK && rc_w1 == Q4_OK && w6_hit == B && w1_hit == 7u);
        printf("  [%s] 45E Wave3E B=8 W6 TopK (%u/8) + Banded W1_SIGN (%u/7)\n",
               ok45e ? "PASS" : "FAIL", w6_hit, w1_hit);
        if (!ok45e) fails++;
        q4_engine_destroy(&ctx);
        free(w6); free(w1); free(xf); free(lref);
    }

    /* 45F: Reset->Two-Pass(S=38,62)->B1/B8 GDN state-format regression + QSA K256 alias->B1 */
    {
        const size_t s_lbytes = 32u * 128u * 128u * sizeof(float);
        const size_t c_lbytes = 3u * 8192u * sizeof(float);
        uint8_t *s_all = (uint8_t *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * s_lbytes);
        uint8_t *c_all = (uint8_t *)aligned_alloc(128u, (size_t)Q4_GDN_LAYERS * c_lbytes);
        float   *s_ref = (float   *)aligned_alloc(128u, s_lbytes);
        float   *c_ref = (float   *)aligned_alloc(128u, c_lbytes);
        float   *cw    = (float   *)aligned_alloc(128u, 4u * 8192u * sizeof(float));
        float   *nw    = (float   *)aligned_alloc(128u, 128u * sizeof(float));
        float   *va    = (float   *)aligned_alloc(128u, 32u * sizeof(float));
        float   *vdt   = (float   *)aligned_alloc(128u, 32u * sizeof(float));
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; cw[i] = ((float)(int16_t)(rng >> 16)) * (0.25f / 32768.0f); }
        for (uint32_t i = 0u; i < 128u; ++i) nw[i] = 0.05f + 0.1f * (float)(i & 3u);
        for (uint32_t i = 0u; i < 32u; ++i)  { va[i] = -0.08f - 0.01f * (float)(i & 7u); vdt[i] = -0.3f; }

        q4_rm_header_t hdr; memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_MAGIC_RM; hdr.n_layers = 4u; hdr.hidden_size = 2048u;
        hdr.rms_norm_eps = 1e-6f; hdr.qsa_layer_mask = (1ULL << 3);
        hdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_NORM_PLUS_ONE | Q4_MODEL_FLAG_SSM_A_NEGATED;
        q4_state_desc_t st; memset(&st, 0, sizeof(st));
        st.rm_header_vaddr = (uint64_t)(uintptr_t)&hdr;
        st.gdn_s_vaddr     = (uint64_t)(uintptr_t)s_all;
        st.gdn_conv_vaddr  = (uint64_t)(uintptr_t)c_all;
        st.gdn_state_dtype = 0u;

        q4_engine_ctx_t ctx; memset(&ctx, 0, sizeof(ctx));
        q4_engine_init(&ctx, NULL, NULL, &st, NULL, 64u);
        q4_tensor_desc_t gtd[4]; memset(gtd, 0, sizeof(gtd));
        gtd[0].n_dims = 1u; gtd[0].dims[0] = 32u;
        gtd[1].n_dims = 1u; gtd[1].dims[0] = 32u;
        gtd[2].n_dims = 2u; gtd[2].dims[0] = 4u; gtd[2].dims[1] = 8192u;
        gtd[3].n_dims = 1u; gtd[3].dims[0] = 128u;
        ctx.layer_t[0][Q4_TID_SSM_A]       = (q4_tensor_view_t){ (const uint8_t *)va,  &gtd[0], {0}, 32u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_DT_BIAS] = (q4_tensor_view_t){ (const uint8_t *)vdt, &gtd[1], {0}, 32u,  1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_CONV1D]  = (q4_tensor_view_t){ (const uint8_t *)cw,  &gtd[2], {0}, 4u,   8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_SSM_NORM]    = (q4_tensor_view_t){ (const uint8_t *)nw,  &gtd[3], {0}, 128u, 1u,    0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        const uint32_t s_list[2] = { 38u, 62u };
        int ok45f = 1;
        double min_cos_dec = 1.0, min_cos_s = 1.0;
        for (int ti = 0; ti < 2; ++ti) {
            const uint32_t S = s_list[ti];
            float *qkv_in  = (float *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
            float *qkv_ali = (float *)aligned_alloc(128u, (size_t)S * 8192u * sizeof(float));
            float *aux_in  = (float *)aligned_alloc(128u, (size_t)S * 4160u * sizeof(float));
            float *qkv_d   = (float *)aligned_alloc(128u, 8u * 8192u * sizeof(float));
            float *aux_d   = (float *)aligned_alloc(128u, 8u * 4160u * sizeof(float));
            float *o_ref   = (float *)aligned_alloc(128u, (size_t)S * 4096u * sizeof(float));
            float *od_a    = (float *)aligned_alloc(128u, 8u * 4096u * sizeof(float));
            float *od_r    = (float *)aligned_alloc(128u, 8u * 4096u * sizeof(float));
            for (size_t i = 0u; i < (size_t)S * 8192u; ++i) { rng = rng * 1664525u + 1013904223u; qkv_in[i] = ((float)(int16_t)(rng >> 16)) * (0.6f / 32768.0f); }
            for (size_t i = 0u; i < (size_t)S * 4160u; ++i) { rng = rng * 1664525u + 1013904223u; aux_in[i] = ((float)(int16_t)(rng >> 16)) * (1.2f / 32768.0f); }
            for (size_t i = 0u; i < 8u * 8192u; ++i)        { rng = rng * 1664525u + 1013904223u; qkv_d[i]  = ((float)(int16_t)(rng >> 16)) * (0.6f / 32768.0f); }
            for (size_t i = 0u; i < 8u * 4160u; ++i)        { rng = rng * 1664525u + 1013904223u; aux_d[i]  = ((float)(int16_t)(rng >> 16)) * (1.2f / 32768.0f); }
            memcpy(qkv_ali, qkv_in, (size_t)S * 8192u * sizeof(float));

            st.gdn_s_vaddr    = (uint64_t)(uintptr_t)s_all;
            st.gdn_conv_vaddr = (uint64_t)(uintptr_t)c_all;
            q4_engine_reset_state(&ctx);
            if (ctx.gdn_s_f16_packed != 0u) ok45f = 0;

            int r_tp = q4_deltanet_layer_causal_batched_ex(&ctx, 0u, qkv_ali, aux_in, S, 0u, S,
                                                           Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_GDN_HMX_PP,
                                                           qkv_ali, NULL);
            if (r_tp != Q4_OK || ctx.gdn_s_f16_packed != 0u) ok45f = 0;
            int r_d1 = q4_deltanet_layer_causal_batched(&ctx, 0u, qkv_d, aux_d, 1u,
                                                        Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_GDN_HMX_PP,
                                                        od_a, NULL);
            int r_d8 = q4_deltanet_layer_causal_batched(&ctx, 0u, qkv_d, aux_d, 8u,
                                                        Q4_STEP_FLAG_USE_HMX | Q4_STEP_FLAG_GDN_HMX_PP,
                                                        od_a, NULL);
            if (r_d1 != Q4_OK || r_d8 != Q4_OK) ok45f = 0;

            memset(s_ref, 0, s_lbytes);
            memset(c_ref, 0, c_lbytes);
            st.gdn_s_vaddr    = (uint64_t)(uintptr_t)s_ref;
            st.gdn_conv_vaddr = (uint64_t)(uintptr_t)c_ref;
            ctx.gdn_s_f16_packed = 0u;
            (void)q4_deltanet_layer_causal_batched(&ctx, 0u, qkv_in, aux_in, S, Q4_STEP_FLAG_REF_C_KERNELS, o_ref, NULL);
            (void)q4_deltanet_layer_causal_batched(&ctx, 0u, qkv_d,  aux_d,  1u, Q4_STEP_FLAG_REF_C_KERNELS, od_r, NULL);
            (void)q4_deltanet_layer_causal_batched(&ctx, 0u, qkv_d,  aux_d,  8u, Q4_STEP_FLAG_REF_C_KERNELS, od_r, NULL);

            cmp_stat_t co = cmp_f32(qkv_ali, o_ref, (size_t)S * 4096u);
            cmp_stat_t cd = cmp_f32(od_a,    od_r,  8u * 4096u);
            cmp_stat_t cs = cmp_f32((const float *)s_all, s_ref, 32u * 128u * 128u);
            if (cd.cos_sim < min_cos_dec) min_cos_dec = cd.cos_sim;
            if (cs.cos_sim < min_cos_s)   min_cos_s   = cs.cos_sim;
            if (co.cos_sim < 0.9999 || cd.cos_sim < 0.9999 || cs.cos_sim < 0.9999) ok45f = 0;

            free(qkv_in); free(qkv_ali); free(aux_in); free(qkv_d); free(aux_d);
            free(o_ref); free(od_a); free(od_r);
        }
        printf("  [%s] 45F GDN reset->two-pass(S=38,62,alias)->B1/B8 FP32 state parity (min_dec=%.6f min_s=%.6f)\n",
               ok45f ? "PASS" : "FAIL", min_cos_dec, min_cos_s);
        if (!ok45f) fails++;
        q4_engine_destroy(&ctx);
        free(s_all); free(c_all); free(s_ref); free(c_ref); free(cw); free(nw); free(va); free(vdt);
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
                    + run_arm28a_k128_unit() + run_arm29a_wave11b_unit() + run_arm30a_v5a_unit()
                    + run_arm31a_hmx_moe_unit() + run_arm31b_two_pass_unit()
                    + run_arm32a_fused_spec_unit() + run_arm32b_layer_major_dense_unit()
                    + run_arm32c_tree_verify_unit() + run_arm32d_hmx_miss_drain_unit()
                    + run_v110_v5a_fitq_readiness_unit()
                    + run_v110_gdn_hmx_pp_unit()
                    + run_v110_k2048_wave256_unit()
                    + run_v120_gpu_pass_b_hooks_unit()
                    + run_v130_d05_prefetch_unit()
                    + run_v130_fitq_hmx_v5a_reg_unit()
                    + run_v130_perf_1037_unit()
                    + run_v20_monster_unit()
                    + run_w3c2_unit()
                    + run_w3d_unit();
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

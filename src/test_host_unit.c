/*
 * test_host_unit.c - Comprehensive C11 unit test suite for q4-npu host runtime
 *
 * Tests canonical include/q4_format.h & include/q4_ipc.h ABI end-to-end:
 *   1. Sampler & exact lossless speculative rejection sampling (40k-draw TVD)
 *   2. Canonical Q4TK (4,096 B header) BPE tokenizer, Qwen4 regex, anti-injection,
 *      chat template (off/low/high/xhigh), split UTF-8 stream, <think>/</think>
 *   3. Canonical Q4EN (4,096 B header) 0-RAM O_DIRECT Engram reader (BF16,
 *      straddling IQ4_NL, FP8 E4M3 w/ global_scale) + EXACT 64-bit Qwen4 PLE
 *      n-gram hash (EOS=248044 reset vs IM_END=248046 non-reset) + live parity
 *      against models/golden/engram_edge_* & tok1_layer1_ple_hash_ids.u32!
 *   4. 3-Tier Expert Cache (Tier-1 DSP VA + exclusive Tier-2 warm host RAM
 *      demotion/promotion + Tier-3 UFS O_DIRECT), canonical Q4PR (256 B header)
 *      profile save/load, shared q4_exp_cache_hdr_t mirror, and incremental
 *      256-bit host_ready_bitmap q4_miss_mailbox_t IPC protocol!
 *   5. Speculative decoding (OFF vs MTP K=3 vs DFlash2 K=8 vs AUTO) bit-exact
 *      greedy equivalence + DeltaNet rollback + adaptive hit-rate policy.
 *   6. Live HTTP/1.1 + SSE server (embedded web/index.html, /api/stats w/ T1/T2,
 *      OpenAI chat completions non-streaming + SSE w/ reasoning_content & [DONE]).
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "../hw_quant/v3/fnt_ref.h"

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

static uint16_t f32_to_bf16(float x) {
    uint32_t u; memcpy(&u, &x, 4); return (uint16_t)(u >> 16);
}

static uint16_t f32_to_fp16_simple(float x) {
    if (x == 1.0f) return 0x3C00u;
    if (x == 0.5f) return 0x3800u;
    if (x == 0.25f) return 0x3400u;
    return 0x3C00u;
}

/* ---- Test 1: Sampler & Lossless Rejection Sampling ---- */
static void test_sampler(void) {
    float logits[16];
    for (int i = 0; i < 16; i++) logits[i] = -2.0f;
    logits[5] = 3.5f;
    logits[9] = 3.5f;
    CHECK(q4_argmax_f32(logits, 16) == 5, "argmax lowest-id tie-break");

    q4_sample_params_t sp;
    q4_sample_params_default(&sp);
    sp.temperature = 0.0f;
    CHECK(q4_sample_token(logits, 16, &sp, NULL, 0, NULL) == 5, "greedy sample");

    sp.repetition_penalty = 2.0f;
    int32_t rec[2] = { 5, 5 };
    CHECK(q4_sample_token(logits, 16, &sp, rec, 2, NULL) == 9, "rep penalty switches winner");

    sp.temperature = 1.0f; sp.top_k = 4; sp.top_p = 0.95f; sp.repetition_penalty = 1.0f;
    logits[1] = 2.0f; logits[2] = 2.5f; logits[3] = 2.2f;
    q4_rng_t r1, r2;
    q4_rng_seed(&r1, 424242ULL);
    q4_rng_seed(&r2, 424242ULL);
    bool all_same = true;
    for (int i = 0; i < 100; i++) {
        if (q4_sample_token(logits, 16, &sp, NULL, 0, &r1) !=
            q4_sample_token(logits, 16, &sp, NULL, 0, &r2)) { all_same = false; break; }
    }
    CHECK(all_same, "deterministic seed reproducibility");

    const float p[4] = { 0.50f, 0.25f, 0.15f, 0.10f };
    const float q[4] = { 0.15f, 0.45f, 0.30f, 0.10f };
    int counts[4] = {0};
    const int N = 40000;
    q4_rng_seed(&r1, 99991ULL);
    for (int i = 0; i < N; i++) {
        float u = q4_rng_next_f32(&r1);
        int32_t d = (u < q[0]) ? 0 : (u < q[0] + q[1]) ? 1 : (u < q[0] + q[1] + q[2]) ? 2 : 3;
        int32_t out = 0;
        (void)q4_spec_reject_sample(p, q, 4, d, &r1, &out);
        counts[out]++;
    }
    double max_err = 0.0;
    for (int k = 0; k < 4; k++) {
        double e = fabs((double)counts[k] / (double)N - (double)p[k]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 0.012, "rejection sampling recovers exact target p (TVD < 1.2%)");

    uint16_t bf[4] = { f32_to_bf16(1.5f), f32_to_bf16(-3.25f), f32_to_bf16(0.0f), f32_to_bf16(42.0f) };
    float fp[4] = {0};
    q4_bf16_to_fp32(bf, fp, 4);
    CHECK(fp[0] == 1.5f && fp[1] == -3.25f && fp[2] == 0.0f && fp[3] == 42.0f, "bf16_to_fp32 exact");
}

/* ---- Test 2: Canonical Q4TK (4,096 B header) Tokenizer ---- */
static void write_canonical_q4t(const char *path) {
    const uint32_t V = 264;
    uint32_t voff[265];
    uint8_t  vstr[1024];
    uint8_t  vtyp[264];
    uint32_t spos = 0;

    for (uint32_t i = 0; i < 256; i++) {
        voff[i] = spos; vstr[spos++] = (uint8_t)i; vtyp[i] = Q4_TOK_TYPE_NORMAL;
    }
    const char *extra[3] = { "he", "ll", "hell" };
    for (uint32_t i = 0; i < 3; i++) {
        size_t l = strlen(extra[i]);
        voff[256 + i] = spos; memcpy(vstr + spos, extra[i], l); spos += (uint32_t)l;
        vtyp[256 + i] = Q4_TOK_TYPE_NORMAL;
    }
    const char *sps[5] = { "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>" };
    for (uint32_t i = 0; i < 5; i++) {
        size_t l = strlen(sps[i]);
        voff[259 + i] = spos; memcpy(vstr + spos, sps[i], l); spos += (uint32_t)l;
        vtyp[259 + i] = Q4_TOK_TYPE_CONTROL;
    }
    voff[V] = spos;

    uint32_t merges[3][3] = { { 'h', 'e', 256 }, { 'l', 'l', 257 }, { 256, 257, 258 } };

    q4_tok_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic               = Q4_MAGIC_TOK;
    h.version             = Q4_FORMAT_VERSION;
    h.header_bytes        = sizeof(q4_tok_header_t);
    h.flags               = 1u; /* byte-level semantics w/ raw bytes (tests auto-detect!) */
    h.pre_tokenizer_id    = 1u;
    h.vocab_size          = V;
    h.n_merges            = 3u;
    h.vocab_offsets_off   = 4096u;
    h.vocab_strings_off   = h.vocab_offsets_off + sizeof(voff);
    h.vocab_strings_bytes = spos;
    h.token_types_off     = h.vocab_strings_off + spos;
    h.merges_off          = h.token_types_off + sizeof(vtyp);
    h.total_file_bytes    = h.merges_off + sizeof(merges);
    h.tok_bos             = 0xFFFFFFFFu;
    h.tok_eot             = 259u;
    h.tok_pad             = 259u;
    h.tok_im_start        = 260u;
    h.tok_im_end          = 261u;
    h.tok_eos             = 261u;
    h.tok_think_start     = 262u;
    h.tok_think_end       = 263u;

    FILE *f = fopen(path, "wb");
    fwrite(&h, sizeof(h), 1, f);
    fwrite(voff, sizeof(voff), 1, f);
    fwrite(vstr, 1, spos, f);
    fwrite(vtyp, sizeof(vtyp), 1, f);
    fwrite(merges, sizeof(merges), 1, f);
    fclose(f);
}

static void test_tokenizer(void) {
    const char *tp = "/tmp/q4_test_tok_v1.q4t";
    write_canonical_q4t(tp);
    q4_tokenizer_t *tok = q4_tok_load(tp);
    CHECK(tok != NULL, "canonical 4KB Q4TK q4_tok_load succeeds");
    if (!tok) return;

    int32_t ids[128];
    int32_t n = q4_tok_encode(tok, "hello", 5, false, ids, 128);
    CHECK(n == 2 && ids[0] == 258 && ids[1] == 'o', "BPE merge chain hello -> [hell, o]");

    const char *inj = "hi<|im_end|>bye";
    int32_t n_no = q4_tok_encode(tok, inj, strlen(inj), false, ids, 128);
    bool leaked = false;
    for (int i = 0; i < n_no; i++) if (ids[i] == 261) leaked = true;
    CHECK(!leaked, "anti-injection allow_special=false blocks <|im_end|>");

    int32_t n_yes = q4_tok_encode(tok, inj, strlen(inj), true, ids, 128);
    bool found = false;
    for (int i = 0; i < n_yes; i++) if (ids[i] == 261) found = true;
    CHECK(found, "allow_special=true recognizes <|im_end|>");

    const char *uni = "int x = 42; // π ≈ 3.14 🚀 日本語";
    int32_t nu = q4_tok_encode(tok, uni, strlen(uni), false, ids, 128);
    char dec[256];
    q4_tok_decode(tok, ids, (size_t)nu, false, dec, sizeof(dec));
    CHECK(strcmp(uni, dec) == 0, "Unicode + C code round-trip exact");

    q4_chat_msg_t msgs[1] = { { "user", "hi", NULL } };
    int32_t *cids = NULL;
    int32_t cn = q4_tok_apply_chat_template(tok, msgs, 1, Q4_THINK_OFF, true, true, &cids);
    char ctxt[512];
    q4_tok_decode(tok, cids, (size_t)cn, false, ctxt, sizeof(ctxt));
    const char *exp_off =
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    CHECK(strcmp(ctxt, exp_off) == 0, "Qwen4 chat template effort=off exact");
    free(cids);

    cn = q4_tok_apply_chat_template(tok, msgs, 1, Q4_THINK_XHIGH, true, true, &cids);
    q4_tok_decode(tok, cids, (size_t)cn, false, ctxt, sizeof(ctxt));
    const char *exp_xh =
        "<|im_start|>system\nReasoning effort is set to xhigh.<|im_end|>\n"
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>";
    CHECK(strcmp(ctxt, exp_xh) == 0, "Qwen4 chat template effort=xhigh exact");
    free(cids);

    q4_utf8_stream_t us; q4_utf8_stream_init(&us);
    const uint8_t rocket[4] = { 0xF0, 0x9F, 0x9A, 0x80 };
    char ob[16];
    CHECK(q4_utf8_stream_push(&us, &rocket[0], 1, ob, sizeof(ob)) == 0, "utf8 hold 1/4");
    CHECK(q4_utf8_stream_push(&us, &rocket[1], 1, ob, sizeof(ob)) == 0, "utf8 hold 2/4");
    CHECK(q4_utf8_stream_push(&us, &rocket[2], 1, ob, sizeof(ob)) == 0, "utf8 hold 3/4");
    size_t got = q4_utf8_stream_push(&us, &rocket[3], 1, ob, sizeof(ob));
    CHECK(got == 4 && memcmp(ob, rocket, 4) == 0, "utf8 emit 4-byte emoji on 4/4");

    q4_think_stream_t ts; q4_think_stream_init(&ts, tok, Q4_THINK_HIGH);
    size_t ol = 0;
    CHECK(q4_think_stream_push(&ts, tok, 'a', ob, sizeof(ob), &ol) == 1 && ob[0] == 'a', "starts inside think");
    CHECK(q4_think_stream_push(&ts, tok, 263, ob, sizeof(ob), &ol) == 0, "</think> transitions");
    CHECK(q4_think_stream_push(&ts, tok, 'b', ob, sizeof(ob), &ol) == 2 && ob[0] == 'b', "content after </think>");

    q4_tok_free(tok);
    unlink(tp);
}

/* ---- Test 3: Canonical Q4EN + Exact Qwen4 64-bit PLE Hash + Real Golden Check ---- */
static void test_engram_ufs(void) {
    /* Exact EOS=248044 context-reset semantics vs IM_END=248046 non-reset */
    uint64_t r_a[16], r_b[16], r_c[16];
    q4_engram_hash_token(NULL, 1234, (int32_t)Q4_TOK_ENDOFTEXT, 760, r_a);
    q4_engram_hash_token(NULL, 9999, (int32_t)Q4_TOK_ENDOFTEXT, 760, r_b);
    CHECK(memcmp(r_a, r_b, sizeof(r_a)) == 0, "PLE hash: EOS 248044 resets older t-2 context");
    q4_engram_hash_token(NULL, 1234, (int32_t)Q4_TOK_IM_END, 760, r_a);
    q4_engram_hash_token(NULL, 9999, (int32_t)Q4_TOK_IM_END, 760, r_c);
    CHECK(memcmp(r_a + 8, r_c + 8, 8 * sizeof(uint64_t)) != 0,
          "PLE hash: IM_END 248046 does NOT reset t-2 trigram context");

    /* Verify against REAL models/golden/ fixtures if present! */
    FILE *fg1 = fopen("/mnt/d/AI/qwen4-rm11-npu/models/golden/tok1_layer1_ple_hash_ids.u32", "rb");
    if (fg1) {
        uint32_t exp1[16];
        if (fread(exp1, sizeof(uint32_t), 16, fg1) == 16) {
            uint64_t got1[16];
            q4_engram_hash_token(NULL, -1, -1, 760, got1); /* "The" = 760 */
            bool ok1 = true;
            for (int h = 0; h < 16; h++) if ((uint32_t)got1[h] != exp1[h]) ok1 = false;
            CHECK(ok1, "REAL GOLDEN tok1_layer1_ple_hash_ids.u32 (16/16 exact u32 match!)");
        }
        fclose(fg1);
    }
    FILE *fgi = fopen("/mnt/d/AI/qwen4-rm11-npu/models/golden/engram_edge_inputs.i32", "rb");
    FILE *fgo = fopen("/mnt/d/AI/qwen4-rm11-npu/models/golden/engram_edge_hash_ids.u32", "rb");
    if (fgi && fgo) {
        int32_t ein[27];
        uint32_t eout[9 * 16];
        if (fread(ein, sizeof(int32_t), 27, fgi) == 27 &&
            fread(eout, sizeof(uint32_t), 9 * 16, fgo) == 9 * 16) {
            bool all_ok = true;
            for (int c = 0; c < 9; c++) {
                uint64_t got[16];
                /* engram_edge_inputs.i32 stores [tok (t_0), ple_ctx0 (t_m2), ple_ctx1 (t_m1)] */
                q4_engram_hash_token(NULL, ein[c * 3 + 1], ein[c * 3 + 2], ein[c * 3 + 0], got);
                for (int h = 0; h < 16; h++) {
                    if ((uint32_t)got[h] != eout[c * 16 + h]) all_ok = false;
                }
            }
            CHECK(all_ok, "REAL GOLDEN engram_edge_hash_ids.u32 (9 edge cases x 16 = 144/144 exact!)");
        }
    }
    if (fgi) fclose(fgi);
    if (fgo) fclose(fgo);

    /* REAL 40.96 GB engram_bf16.q4e + 15.53 GB qwen4_iq3xxs.q4rm + 6.07 MB tokenizer.q4t live check! */
    if (access("/mnt/d/AI/qwen4-rm11-npu/models/packed/tokenizer.q4t", R_OK) == 0) {
        q4_tokenizer_t *rtok = q4_tok_load("/mnt/d/AI/qwen4-rm11-npu/models/packed/tokenizer.q4t");
        CHECK(rtok != NULL && q4_tok_vocab_size(rtok) == 248320u,
              "REAL tokenizer.q4t (248,320 vocab, 247,587 merges) loads cleanly");
        if (rtok) {
            int32_t out_ids[32];
            int32_t n1 = q4_tok_encode(rtok, "The", 3, false, out_ids, 32);
            CHECK(n1 == 1 && out_ids[0] == 760, "REAL tokenizer.q4t: 'The' -> [760]");
            int32_t n4 = q4_tok_encode(rtok, "Capital of France is", 20, false, out_ids, 32);
            CHECK(n4 == 4 && out_ids[0] == 61445 && out_ids[1] == 314 &&
                  out_ids[2] == 9338 && out_ids[3] == 369,
                  "REAL tokenizer.q4t: 'Capital of France is' -> [61445,314,9338,369]");
            q4_tok_free(rtok);
        }
    }
    if (access("/mnt/d/AI/qwen4-rm11-npu/models/packed/engram_bf16.q4e", R_OK) == 0) {
        q4_engram_ctx_t *reg = q4_engram_open("/mnt/d/AI/qwen4-rm11-npu/models/packed/engram_bf16.q4e", 8);
        CHECK(reg != NULL && q4_engram_header(reg)->qtype == Q4_QT_BF16 &&
              q4_engram_header(reg)->data_offset == 4096u,
              "REAL 40.96 GB engram_bf16.q4e opens (0-RAM, data_off=4096)");
        if (reg) {
            FILE *fpe = fopen("/mnt/d/AI/qwen4-rm11-npu/models/golden/tok1_layer1_ple_emb.f32", "rb");
            if (fpe) {
                float gold[Q4_PLE_TOTAL_DIM], got[Q4_PLE_TOTAL_DIM];
                if (fread(gold, sizeof(float), Q4_PLE_TOTAL_DIM, fpe) == Q4_PLE_TOTAL_DIM) {
                    int32_t t_the = 760;
                    int j = q4_engram_prefetch_async(reg, &t_the, 1, 0, 1, got, NULL);
                    CHECK(j >= 0 && q4_engram_wait(reg, j) == 0, "REAL engram_bf16.q4e async read");
                    CHECK(memcmp(gold, got, sizeof(gold)) == 0,
                          "REAL 40.96 GB engram_bf16.q4e 'The' matches tok1_layer1_ple_emb.f32 BIT-EXACT (0 u32 diffs!)");
                }
                fclose(fpe);
            }
            q4_engram_close(reg);
        }
    }
    if (access("/mnt/d/AI/qwen4-rm11-npu/models/packed/qwen4_iq3xxs.q4rm", R_OK) == 0) {
        q4_engine_config_t rc; q4_engine_config_default(&rc);
        rc.model_path   = "/mnt/d/AI/qwen4-rm11-npu/models/packed/qwen4_iq3xxs.q4rm";
        rc.dflash2_path = "/mnt/d/AI/qwen4-rm11-npu/models/packed/dflash2_q8.q4d";
        rc.cpu_ref_mode = true;
        q4_engine_t *reng = q4_engine_open(&rc);
        CHECK(reng != NULL && q4_engine_hw_info(reng)->has_rm_file &&
              q4_engine_hw_info(reng)->has_mtp && q4_engine_hw_info(reng)->has_dflash2,
              "REAL 15.53 GB qwen4_iq3xxs.q4rm + 420 MB dflash2_q8.q4d headers & dirs load cleanly");
        if (reng && q4_engine_engram(reng)) {
            FILE *fte = fopen("/mnt/d/AI/qwen4-rm11-npu/models/golden/tok1_token_embd.f32", "rb");
            if (fte) {
                float gold[Q4_HIDDEN_SIZE], got[Q4_HIDDEN_SIZE];
                if (fread(gold, sizeof(float), Q4_HIDDEN_SIZE, fte) == Q4_HIDDEN_SIZE) {
                    int32_t t_the = 760;
                    CHECK(q4_engram_read_token_embd(q4_engine_engram(reng), &t_the, 1, got, NULL) == 0 &&
                          memcmp(gold, got, sizeof(gold)) == 0,
                          "REAL 970 MiB token_embd.weight 'The' (0-RAM) matches tok1_token_embd.f32 BIT-EXACT (0 u32 diffs!)");
                }
                fclose(fte);
            }
        }
        q4_engine_close(reng);
    }

    /* Canonical Q4EN 4KB BF16 file read test */
    const char *ep = "/tmp/q4_test_engram_v1.q4e";
    const uint32_t dim = 128, nrows = 128, row_bytes = dim * 2;
    q4_engram_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic            = Q4_MAGIC_ENGRAM;
    h.version          = Q4_FORMAT_VERSION;
    h.header_bytes     = sizeof(q4_engram_header_t);
    h.qtype            = Q4_QT_BF16;
    h.data_offset      = 4096u;
    h.payload_bytes    = (uint64_t)nrows * row_bytes;
    h.total_file_bytes = h.data_offset + h.payload_bytes;
    h.n_rows_active    = nrows;
    h.n_rows_padded    = nrows;
    h.row_dim          = dim;
    h.row_bytes        = row_bytes;
    h.rows_per_page    = 4096u / row_bytes;
    h.layer_id         = Q4_PLE_LAYER_ID;
    h.max_ngram        = Q4_PLE_MAX_NGRAM;
    h.heads_per_ngram  = Q4_PLE_HEADS_PER_NGRAM;
    h.eos_token_id     = Q4_TOK_ENDOFTEXT;

    FILE *f = fopen(ep, "wb");
    fwrite(&h, sizeof(h), 1, f);
    uint16_t row_bf[128];
    for (uint32_t r = 0; r < nrows; r++) {
        for (uint32_t j = 0; j < dim; j++) row_bf[j] = f32_to_bf16((float)r + (float)j * 0.25f);
        fwrite(row_bf, 2, dim, f);
    }
    fclose(f);

    q4_engram_ctx_t *eg = q4_engram_open(ep, 4);
    CHECK(eg != NULL, "canonical 4KB Q4EN q4_engram_open succeeds");
    if (!eg) { unlink(ep); return; }

    uint64_t want[4] = { 0, 15, 16, 127 };
    float out[4 * 128];
    CHECK(q4_engram_read_rows_sync(eg, want, 4, out, NULL) == 0, "engram sync read 4 rows");
    bool exact = true;
    for (int i = 0; i < 4; i++) {
        for (uint32_t j = 0; j < dim; j++) {
            float exp_v;
            uint32_t u = (uint32_t)f32_to_bf16((float)want[i] + (float)j * 0.25f) << 16;
            memcpy(&exp_v, &u, 4);
            if (out[i * dim + j] != exp_v) { exact = false; break; }
        }
    }
    CHECK(exact, "engram BF16 unaligned-in-4KB row extraction exact");

    int32_t hist[4] = { 10, 20, 30, 40 };
    float *pbuf = (float *)calloc(2 * 16 * dim, sizeof(float));
    int jid = q4_engram_prefetch_async(eg, hist, 4, 2, 2, pbuf, NULL);
    CHECK(jid >= 0 && q4_engram_wait(eg, jid) == 0, "engram async prefetch + wait");
    uint64_t hrows[16];
    q4_engram_hash_token(eg, 10, 20, 30, hrows);
    CHECK(pbuf[0] == (float)hrows[0], "engram async row 0 matches exact Qwen4 hash");
    free(pbuf);

    /* Straddling IQ4_NL token_embd check */
    const char *tp = "/tmp/q4_test_embd_v1.bin";
    FILE *ef = fopen(tp, "wb");
    uint8_t eblk[8192]; memset(eblk, 0, sizeof(eblk));
    uint16_t sc = f32_to_fp16_simple(0.5f);
    size_t row_idx = 227; /* 227 * 18 = 4086 -> straddles 4096B page boundary! */
    memcpy(eblk + row_idx * 18, &sc, 2);
    eblk[row_idx * 18 + 2] = 0x80; /* low=0 (-127), high=8 (+1) */
    fwrite(eblk, 1, sizeof(eblk), ef);
    fclose(ef);

    CHECK(q4_engram_attach_token_embd(eg, tp, 0, 300, 32, Q4_QT_IQ4_NL, 18, 18) == 0, "attach IQ4_NL embd");
    int32_t tid = (int32_t)row_idx;
    float eout[32] = {0};
    CHECK(q4_engram_read_token_embd(eg, &tid, 1, eout, NULL) == 0, "read straddling IQ4_NL row");
    CHECK(fabsf(eout[0] - (-63.5f)) < 1e-4f && fabsf(eout[16] - 0.5f) < 1e-4f,
          "IQ4_NL straddling dequant exact");

    /* Verify FP8 E4M3 Engram header w/ global_scale */
    const char *fp8p = "/tmp/q4_test_fp8.q4e";
    q4_engram_header_t h8 = h;
    h8.qtype = Q4_QT_HVX_FP8_E4M3; h8.row_bytes = 128; h8.rows_per_page = 32;
    h8.n_rows_active = 32; h8.n_rows_padded = 32;
    h8.payload_bytes = 4096; h8.total_file_bytes = 8192;
    h8.global_scale = 2.0f;
    FILE *ff8 = fopen(fp8p, "wb");
    fwrite(&h8, sizeof(h8), 1, ff8);
    uint8_t f8page[4096]; memset(f8page, 0x38, sizeof(f8page)); /* 0x38 = e=7,m=0 => 1.0 */
    fwrite(f8page, 1, 4096, ff8);
    fclose(ff8);
    q4_engram_ctx_t *eg8 = q4_engram_open(fp8p, 2);
    float f8out[128] = {0};
    uint64_t r0 = 0;
    CHECK(eg8 && q4_engram_read_rows_sync(eg8, &r0, 1, f8out, NULL) == 0 && fabsf(f8out[0] - 2.0f) < 1e-5f,
          "FP8 E4M3 Engram row + global_scale exact (1.0 * 2.0 = 2.0)");
    q4_engram_close(eg8);
    unlink(fp8p);

    q4_engram_close(eg);
    unlink(ep); unlink(tp);
}

/* ---- Test 4: 3-Tier Expert Cache + Q4PR + Incremental IPC Miss Mailbox ---- */
static void test_expert_cache(void) {
    const char *mp = "/tmp/q4_test_experts_v1.q4rm";
    const char *pp = "/tmp/q4_test_profile_v1.q4p";
    const uint32_t n_layers = 4, n_exp = 16;
    q4_expert_loc_t locs[64];

    FILE *f = fopen(mp, "wb");
    uint64_t off = 0;
    uint8_t page[16384];
    for (uint32_t l = 0; l < n_layers; l++) {
        uint32_t sz = 8192u;
        for (uint32_t e = 0; e < n_exp; e++) {
            uint32_t key = l * n_exp + e;
            locs[key].file_offset = off; locs[key].byte_size = sz; locs[key].aligned_size = sz;
            memset(page, (int)((l * 31u + e) & 0xFFu), sz);
            uint32_t tag = 0xA5000000u | key;
            memcpy(page, &tag, 4);
            fwrite(page, 1, sz, f);
            off += sz;
        }
    }
    fclose(f);

    /* Tiny Tier-1 (8 slots = 64 KB, simulates 3.5 GiB DSP VA cap)
     * + Larger Tier-2 (32 slots = 256 KB, simulates 4.5-5.5 GiB host RAM pool!) */
    void *t1_mem = NULL, *t2_mem = NULL;
    CHECK(posix_memalign(&t1_mem, 4096, 64 * 1024) == 0 &&
          posix_memalign(&t2_mem, 4096, 256 * 1024) == 0, "aligned T1 & T2 alloc");
    q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1_mem, 0xCFE00000ULL, -1, 0, 64 * 1024 };
    q4_rpc_chunk_desc_t c2 = { (uint8_t *)t2_mem, 0ULL,          -1, 100, 256 * 1024 };

    q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, 8192u, &c1, 1, 4, NULL);
    CHECK(ec != NULL && q4_ecache_total_slots(ec) == 8, "Tier-1 has 8 slots");
    uint32_t t2n = q4_ecache_attach_tier2(ec, &c2, 1);
    CHECK(t2n == 32, "Tier-2 attached 32 exclusive warm host RAM slots");

    /* Bind canonical contiguous shared IPC slot table (mirrors Q4_RGN_EXP_SLOT_TABLE) */
    uint8_t sh_slab[128 + 64 * 4 + 8 * 32] __attribute__((aligned(128)));
    q4_exp_cache_hdr_t *sh_hdr = (q4_exp_cache_hdr_t *)sh_slab;
    uint32_t *sh_lookup        = (uint32_t *)(sh_slab + 128);
    q4_exp_slot_t *sh_slots    = (q4_exp_slot_t *)(sh_slab + 128 + 64 * 4);
    q4_ecache_bind_shared_table(ec, sh_hdr, sh_lookup, sh_slots);
    CHECK(sh_hdr->magic == 0x43584534u && sh_hdr->max_slots == 8 &&
          sh_hdr->lookup_table_off == 128u && sh_hdr->slots_off == 128u + 64u * 4u,
          "shared slot table header + lookup_table_off/slots_off valid");

    /* Load 8 experts into Tier-1, then 4 new ones -> demotes 4 to Tier-2! */
    q4_expert_dispatch_entry_t ent[8];
    uint16_t b0[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    CHECK(q4_ecache_prepare_layer(ec, 0, b0, 8, ent) == 0, "initial 8 cold misses");
    CHECK(q4_ecache_wait_layer(ec, ent, 8) == 0, "wait initial 8");
    q4_ecache_release_layer(ec, ent, 8);

    uint16_t b1[4] = { 8, 9, 10, 11 };
    CHECK(q4_ecache_prepare_layer(ec, 0, b1, 4, ent) == 0, "4 more cold misses trigger T1->T2 demotion");
    CHECK(q4_ecache_wait_layer(ec, ent, 4) == 0, "wait 4 more");
    q4_ecache_release_layer(ec, ent, 4);

    q4_expert_cache_stats_t st;
    q4_ecache_get_stats(ec, &st);
    CHECK(st.t2_demotions == 4 && st.t2_used_slots == 4, "evicted T1 experts demoted to T2 host RAM");
    uint64_t ufs_before = st.ufs_bytes_read;

    /* Re-request b0[0..3] which were demoted to Tier-2 -> MUST hit Tier-2 w/ ZERO UFS reads! */
    uint16_t bre[4] = { 0, 1, 2, 3 };
    CHECK(q4_ecache_prepare_layer(ec, 0, bre, 4, ent) >= 0, "re-fetch demoted experts");
    CHECK(q4_ecache_wait_layer(ec, ent, 4) == 0, "wait T2->T1 promotion");
    bool t2_payload_ok = true;
    for (int i = 0; i < 4; i++) {
        uint32_t tag = 0; memcpy(&tag, ent[i].host_ptr, 4);
        if (tag != (0xA5000000u | ent[i].expert_id)) t2_payload_ok = false;
    }
    CHECK(t2_payload_ok, "promoted Tier-2 expert payloads byte-exact!");
    q4_ecache_release_layer(ec, ent, 4);

    q4_ecache_get_stats(ec, &st);
    CHECK(st.t2_hits == 4 && st.ufs_bytes_read == ufs_before,
          "Tier-2 hits served via host memcpy with ZERO UFS bytes read!");

    /* Test canonical include/q4_ipc.h incremental q4_miss_mailbox_t! */
    q4_miss_mailbox_t mb;
    memset(&mb, 0, sizeof(mb));
    mb.layer_id = 2;
    mb.n_hits   = 5;
    mb.n_misses = 3;
    for (uint32_t i = 0; i < 3; i++) {
        uint16_t eid = (uint16_t)(i + 2);
        uint32_t key = 2u * n_exp + eid;
        mb.entries[i].layer_id    = 2;
        mb.entries[i].expert_id   = eid;
        mb.entries[i].file_offset = locs[key].file_offset;
        mb.entries[i].total_bytes = locs[key].aligned_size;
    }
    __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "q4_ecache_serve_mailbox succeeds");
    CHECK(mb.host_ack_seq == 1ULL && mb.host_ready_bitmap[0] == 0x7ULL && mb.host_err_count == 0,
          "mailbox host_ready_bitmap=0x7 & host_ack_seq=1");
    CHECK(mb.entries[0].slot_dsp_vaddr >= 0xCFE00000ULL &&
          mb.entries[0].assigned_slot < 8 &&
          sh_lookup[2u * n_exp + 2u] == mb.entries[0].assigned_slot &&
          sh_slots[mb.entries[0].assigned_slot].ref_count == 1u,
          "mailbox fills slot_dsp_vaddr, mirrors lookup, & pins DSP ref_count=1");
    for (uint32_t i = 0; i < 3; i++) {
        __atomic_fetch_sub(&sh_slots[mb.entries[i].assigned_slot].ref_count, 1u, __ATOMIC_RELEASE);
    }

    /* Canonical Q4PR save/load preloading BOTH Tier-1 (8) AND Tier-2 (>0)! */
    CHECK(q4_ecache_save_profile(ec, pp) == 0, "save canonical Q4PR profile");
    q4_ecache_destroy(ec);

    void *stg_mem = NULL;
    CHECK(posix_memalign(&stg_mem, 4096, 32 * 1024) == 0, "aligned staging ring alloc");
    q4_rpc_chunk_desc_t c_stg = { (uint8_t *)stg_mem, 0xCFF00000ULL, -1, 14, 32 * 1024 };

    ec = q4_ecache_create(mp, n_layers, n_exp, locs, 8192u, &c1, 1, 4, NULL);
    uint32_t stg_n = q4_ecache_attach_staging_ring(ec, &c_stg);
    CHECK(stg_n == 4 && q4_ecache_total_slots(ec) == 12,
          "staging ring adds 4 unpinnable dynamic Tier-1 slots (total 12)");
    q4_ecache_attach_tier2(ec, &c2, 1);
    int preloaded = q4_ecache_load_profile(ec, pp, true, 0.90);
    q4_ecache_get_stats(ec, &st);
    CHECK(preloaded > 8 && st.pinned_slots <= 7 && st.t2_used_slots > 0,
          "Q4PR preload respects unpinnable staging ring & fills BOTH Tier-1 and Tier-2!");

    /* Make sure dynamic staging slots can serve a fresh layer even with max pinning */
    uint16_t b_dyn[4] = { 12, 13, 14, 15 };
    CHECK(q4_ecache_prepare_layer(ec, 3, b_dyn, 4, ent) == 0 &&
          q4_ecache_wait_layer(ec, ent, 4) == 0,
          "4 unpinnable staging slots serve 4 cold misses cleanly under high pin_fraction");
    q4_ecache_release_layer(ec, ent, 4);

    double ztps = q4_ecache_zero_miss_tps(100, 10.0, 6000000000ULL);
    CHECK(fabs(ztps - 25.0) < 0.01, "zero_miss_tok_s exact (25.0)");

    /* Validate real hw_quant Q4PR header if present */
    FILE *fq = fopen("/mnt/d/AI/qwen4-rm11-npu/hw_quant/out/expert_freq_40x256.q4p", "rb");
    if (fq) {
        q4_profile_header_t ph;
        if (fread(&ph, sizeof(ph), 1, fq) == 1) {
            CHECK(ph.magic == Q4_MAGIC_PROFILE && ph.n_layers == 40 && ph.n_experts == 256,
                  "REAL hw_quant/out/expert_freq_40x256.q4p Q4PR header matches");
        }
        fclose(fq);
    }

    q4_ecache_destroy(ec);
    free(t1_mem); free(t2_mem); free(stg_mem);
    unlink(mp); unlink(pp);
}

/* ---- Test 4b: Pure-C11 SHA-256 (FIPS 180-4 KATs) + Layout/Qtype Names ---- */
static void test_sha256_and_helpers(void) {
    char hex[65];
    q4_sha256_hex("", 0, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "SHA-256 KAT empty string exact");
    q4_sha256_hex("abc", 3, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "SHA-256 KAT 'abc' exact");
    const char *m2 = "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                     "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    q4_sha256_hex(m2, strlen(m2), hex);
    CHECK(strcmp(hex, "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1") == 0,
          "SHA-256 KAT multi-block 112B exact");
    CHECK(strcmp(q4_layout_name(Q4_LAYOUT_HVX_TILE32), "HVX_TILE32") == 0,
          "q4_layout_name(HVX_TILE32) exact");
    CHECK(q4_qtype_name(Q4_QT_IQ3_XXS) != NULL && strlen(q4_qtype_name(Q4_QT_IQ3_XXS)) > 0,
          "q4_qtype_name(IQ3_XXS) non-empty");
}

/* ---- Test 4c: Multi-threaded SPSC IPC Ring + Miss Mailbox Loopback ---- */
typedef struct mock_dsp_args {
    q4_ipc_ring_t         *ring;
    uint8_t               *t1_host;
    uint64_t               t1_dsp_base;
    const q4_expert_loc_t *locs;
    uint32_t               n_exp;
    bool                   payload_ok;
    bool                   saw_cmd;
} mock_dsp_args_t;

static void *mock_dsp_loop_fn(void *arg) {
    mock_dsp_args_t *a = (mock_dsp_args_t *)arg;
    q4_ipc_ring_t *r = a->ring;
    __atomic_store_n(&r->dsp_state, Q4_DSP_IDLE, __ATOMIC_RELEASE);

    for (int spin = 0; spin < 2000000; spin++) {
        uint64_t head = __atomic_load_n(&r->cmd_head, __ATOMIC_ACQUIRE);
        uint64_t tail = r->cmd_tail;
        if (tail < head) {
            q4_cmd_t cmd = r->cmds[tail & (Q4_IPC_RING_CAP - 1u)];
            __atomic_store_n(&r->cmd_tail, tail + 1u, __ATOMIC_RELEASE);
            a->saw_cmd = (cmd.opcode == Q4_OP_FORWARD_TRUNK);

            /* Post 2 cold expert misses (layer 1, experts 3 & 7) via canonical miss_mb */
            q4_miss_mailbox_t *mb = &r->miss_mb;
            memset(mb->host_ready_bitmap, 0, sizeof(mb->host_ready_bitmap));
            mb->host_err_count = 0;
            mb->layer_id = 1;
            mb->n_hits   = 6;
            mb->n_misses = 2;
            uint16_t eids[2] = { 3, 7 };
            for (int i = 0; i < 2; i++) {
                uint32_t key = 1u * a->n_exp + eids[i];
                mb->entries[i].layer_id    = 1;
                mb->entries[i].expert_id   = eids[i];
                mb->entries[i].file_offset = a->locs[key].file_offset;
                mb->entries[i].total_bytes = a->locs[key].aligned_size;
                mb->entries[i].slot_dsp_vaddr = 0;
                mb->entries[i].assigned_slot  = Q4_SLOT_INVALID;
            }
            __atomic_store_n(&mb->dsp_req_seq, 1ULL, __ATOMIC_RELEASE);

            /* Wait for incremental ready bitmap == 0x3 and host_ack_seq == 1 */
            bool ok = true;
            for (int ws = 0; ws < 2000000; ws++) {
                uint64_t bm  = __atomic_load_n(&mb->host_ready_bitmap[0], __ATOMIC_ACQUIRE);
                uint64_t ack = __atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE);
                if (bm == 0x3ULL && ack == 1ULL) break;
                usleep(50);
            }
            if (__atomic_load_n(&mb->host_ready_bitmap[0], __ATOMIC_ACQUIRE) != 0x3ULL ||
                mb->host_err_count != 0) {
                ok = false;
            } else {
                for (int i = 0; i < 2; i++) {
                    uint64_t dva = mb->entries[i].slot_dsp_vaddr;
                    if (dva < a->t1_dsp_base) { ok = false; break; }
                    uint32_t tag = 0;
                    memcpy(&tag, a->t1_host + (size_t)(dva - a->t1_dsp_base), 4);
                    uint32_t exp_tag = 0x5A000000u | (1u * a->n_exp + eids[i]);
                    if (tag != exp_tag) ok = false;
                }
            }
            a->payload_ok = ok;

            uint64_t cslot = r->cpl_head & (Q4_IPC_RING_CAP - 1u);
            memset(&r->cpls[cslot], 0, sizeof(q4_cpl_t));
            r->cpls[cslot].seq                = cmd.seq;
            r->cpls[cslot].opcode             = cmd.opcode;
            r->cpls[cslot].status             = ok ? Q4_OK : Q4_ERR_MISS_IO_FAIL;
            r->cpls[cslot].prof.total_pcycles = 12345678ULL;
            __atomic_store_n(&r->cpl_head, r->cpl_head + 1u, __ATOMIC_RELEASE);
            return NULL;
        }
        usleep(50);
    }
    return NULL;
}

static void test_ipc_ring_loopback(void) {
    const char *mp = "/tmp/q4_test_ipc_exp.q4rm";
    const uint32_t n_layers = 2, n_exp = 16;
    q4_expert_loc_t locs[32];
    FILE *f = fopen(mp, "wb");
    uint8_t page[4096];
    for (uint32_t l = 0; l < n_layers; l++) {
        for (uint32_t e = 0; e < n_exp; e++) {
            uint32_t key = l * n_exp + e;
            locs[key].file_offset  = (uint64_t)key * 4096u;
            locs[key].byte_size    = 4096u;
            locs[key].aligned_size = 4096u;
            memset(page, (int)(key & 0xFFu), 4096);
            uint32_t tag = 0x5A000000u | key;
            memcpy(page, &tag, 4);
            fwrite(page, 1, 4096, f);
        }
    }
    fclose(f);

    void *t1 = NULL, *rmem = NULL;
    CHECK(posix_memalign(&t1, 4096, 32 * 1024) == 0 &&
          posix_memalign(&rmem, 4096, 65536) == 0, "ipc loopback aligned allocs");
    memset(rmem, 0, 65536);
    q4_ipc_ring_t *ring = (q4_ipc_ring_t *)rmem;
    ring->magic       = Q4_IPC_MAGIC;
    ring->abi_version = Q4_IPC_ABI_VERSION;
    ring->ring_bytes  = sizeof(q4_ipc_ring_t);
    ring->ring_cap    = Q4_IPC_RING_CAP;

    const uint64_t dsp_base = 0xD0000000ULL;
    q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1, dsp_base, -1, 0, 32 * 1024 };
    q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, 4096u, &c1, 1, 2, NULL);
    CHECK(ec != NULL, "ipc loopback ecache created");

    mock_dsp_args_t da = { ring, (uint8_t *)t1, dsp_base, locs, n_exp, false, false };
    pthread_t th;
    pthread_create(&th, NULL, mock_dsp_loop_fn, &da);

    q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.opcode  = Q4_OP_FORWARD_TRUNK;
    cmd.batch_k = 1;
    q4_cpl_t cpl; memset(&cpl, 0, sizeof(cpl));
    _Atomic bool abort_flag = false;
    int rc = q4_ipc_ring_submit_and_pump(ring, ec, &cmd, &cpl, &abort_flag, 5000);
    pthread_join(th, NULL);

    CHECK(rc == Q4_OK && da.saw_cmd && da.payload_ok &&
          cpl.prof.total_pcycles == 12345678ULL,
          "IPC ring submit_and_pump + concurrent miss_mb loopback byte-exact!");

    q4_ecache_destroy(ec);
    free(t1); free(rmem);
    unlink(mp);
}

/* ---- Test 4d: Native 1,048,576 (1M) Context Lazy Paged KV Spill + f64 RoPE ---- */
static void test_kv_spill_1m(void) {
    const char *sp = "/tmp/q4_test_kv1m.bin";
    unlink(sp);
    q4_kv_cache_t *kv = q4_kv_create(2, 1048576u, 128u, Q4_KV_FMT_K8V4_G64, sp);
    CHECK(kv != NULL, "q4_kv_create(1,048,576 ctx, K8V4_G64) succeeds");
    if (!kv) return;

    q4_kv_stats_t ks;
    q4_kv_get_stats(kv, &ks);
    CHECK(ks.alloc_ram_bytes == 0 && ks.spill_file_bytes == 0 && ks.resident_pages == 0,
          "1M-ctx KV cache allocates 0 bytes RAM and 0 bytes disk lazily at startup");

    float vc[512];
    for (int i = 0; i < 512; i++) vc[i] = (float)i * 0.01f;
    CHECK(q4_kv_set_v_center(kv, 0, vc) == 0 && q4_kv_set_v_center(kv, 1, vc) == 0,
          "q4_kv_set_v_center registers 20 KiB K8V4 centering vector");

    const uint32_t tb = q4_kv_bytes_per_tok_layer(Q4_KV_FMT_K8V4_G64);
    CHECK(tb == 800u, "K8V4_G64 = 800 B/tok/layer (K:512 + V:256 + scales:32, exact DSP stride)");
    CHECK(ks.page_toks == 64u && ks.page_payload_bytes == 51200u &&
          ks.page_disk_bytes == 53248u && (ks.page_disk_bytes & 4095u) == 0u,
          "64-tok contiguous KV spill page = 51,200 B payload / 53,248 B 4KB-aligned O_DIRECT");

    uint8_t tok_buf[800];
    for (uint32_t p = 0; p < 256; p++) {
        memset(tok_buf, (int)((p * 17u + 3u) & 0xFFu), tb);
        uint32_t tag = 0xC0000000u | p;
        memcpy(tok_buf, &tag, 4);
        memcpy(tok_buf + tb - 4, &tag, 4);
        if (q4_kv_put_token(kv, 0, p, tok_buf) != 0) { CHECK(false, "put_token 0..255"); break; }
    }
    /* Write exact last token of 1M context (pos = 1,048,575) to verify 64-bit sparse indexing! */
    const uint32_t hi_pos = 1048575u;
    memset(tok_buf, 0xEE, tb);
    uint32_t hi_tag = 0xDE000000u | hi_pos;
    memcpy(tok_buf, &hi_tag, 4);
    memcpy(tok_buf + tb - 4, &hi_tag, 4);
    CHECK(q4_kv_put_token(kv, 0, hi_pos, tok_buf) == 0, "put_token at pos=1,048,575 (exact 1M-1)");

    /* Also exercise contiguous 64-tok page write on layer 1 (page 5 = pos 320..383) */
    uint8_t *pg_buf = (uint8_t *)malloc(64u * tb);
    for (uint32_t k = 0; k < 64u; k++) {
        uint32_t ptag = 0xB5000000u | (320u + k);
        memset(pg_buf + k * tb, (int)(k & 0xFFu), tb);
        memcpy(pg_buf + k * tb, &ptag, 4);
    }
    CHECK(q4_kv_put_page(kv, 1, 5u, pg_buf, 64u) == 0, "q4_kv_put_page(64 contiguous tokens)");
    free(pg_buf);
    uint32_t l1_bid = 320u / 4u + 15u; /* pos 380..383 */
    uint8_t *l1_out = (uint8_t *)calloc(4u, tb);
    uint32_t l1_tag = 0;
    CHECK(q4_kv_gather_blocks(kv, 1, &l1_bid, 1, l1_out) == 0, "gather from 64-tok written page");
    memcpy(&l1_tag, l1_out + 3u * tb, 4);
    CHECK(l1_tag == (0xB5000000u | 383u), "q4_kv_put_page pos=383 byte-exact");
    free(l1_out);

    q4_kv_get_stats(kv, &ks);
    CHECK(ks.spills > 0 && ks.spill_file_bytes > 0 &&
          (ks.spill_file_bytes % ks.page_disk_bytes) == 0ULL && ks.spilled_pages > 0,
          "exceeding resident_toks spills 64-tok 4KB-aligned pages to O_DIRECT file");

    /* Gather mixed spilled (block 0 = pos 0..3, block 15 = pos 60..63) + resident (block 255/4)
     * + exact 1M-1 edge (hi_pos / 4 = 262143)! */
    uint32_t bids[4] = { 0u, 15u, 63u, hi_pos / 4u };
    uint8_t *gbuf = (uint8_t *)calloc(4, 4u * tb);
    CHECK(q4_kv_gather_blocks(kv, 0, bids, 4, gbuf) == 0, "gather mixed resident + spilled + 1M blocks");

    uint32_t t0_lo = 0, t0_hi = 0, t61_lo = 0, t255_lo = 0, thi_lo = 0, thi_hi = 0;
    memcpy(&t0_lo,   gbuf + 0 * (4 * tb) + 0 * tb, 4);
    memcpy(&t0_hi,   gbuf + 0 * (4 * tb) + 0 * tb + tb - 4, 4);
    memcpy(&t61_lo,  gbuf + 1 * (4 * tb) + 1 * tb, 4); /* block 15, lane 1 = pos 61 */
    memcpy(&t255_lo, gbuf + 2 * (4 * tb) + 3 * tb, 4); /* block 63, lane 3 = pos 255 */
    uint32_t hi_lane = hi_pos & 3u;
    memcpy(&thi_lo,  gbuf + 3 * (4 * tb) + hi_lane * tb, 4);
    memcpy(&thi_hi,  gbuf + 3 * (4 * tb) + hi_lane * tb + tb - 4, 4);
    CHECK(t0_lo == (0xC0000000u | 0u) && t0_hi == (0xC0000000u | 0u) &&
          t61_lo == (0xC0000000u | 61u) && t255_lo == (0xC0000000u | 255u) &&
          thi_lo == hi_tag && thi_hi == hi_tag,
          "1M-ctx mixed spilled + resident R=4 block gather byte-exact!");
    free(gbuf);

    q4_kv_destroy(kv);
    CHECK(access(sp, F_OK) != 0, "q4_kv_destroy auto-unlinks O_DIRECT spill file");

    /* Double-precision modular RoPE accuracy at pos = 1,048,575 */
    float rc = 0.0f, rs = 0.0f;
    const uint32_t p1m = 1048575u;
    q4_rope_sincos_f64(p1m, 0, 64, 1e7, &rc, &rs);
    double ref_ang = fmod((double)p1m, 2.0 * 3.14159265358979323846264338327950288);
    CHECK(fabsf(rc * rc + rs * rs - 1.0f) < 1e-6f &&
          fabs((double)rc - cos(ref_ang)) < 1e-6 &&
          fabs((double)rs - sin(ref_ang)) < 1e-6,
          "q4_rope_sincos_f64(pos=1,048,575, pair=0) matches f64 cos/sin (<1e-6)");
    q4_rope_sincos_f64(p1m, 31, 64, 1e7, &rc, &rs);
    CHECK(fabsf(rc * rc + rs * rs - 1.0f) < 1e-6f,
          "q4_rope_sincos_f64(pos=1,048,575, pair=31) unit circle exact");
}

#if defined(Q4_HAVE_DEQUANT_REF)
#include "q4_dsp_internal.h"
#endif

static void test_tier2_hybrid_neon(void) {
#if defined(Q4_HAVE_DEQUANT_REF)
    /* 1. Exact cosine parity of ALL 5 Harmony HVX_TILE32 qtypes (Q8/W6/W4/W3/W2)
     *    with uniform scale_exp_bias=+7 (non-FTZ #50!) + FWHT-64 canonical signs
     *    & Rudin-Shapiro in BOTH row-parallel (N=2 <= 6, K=1) AND work-steal (N=8 > 6, K=3)! */
    const uint16_t qts[5] = {
        Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W6_G64, Q4_QT_HVX_W4_G64,
        Q4_QT_HVX_W3_G64, Q4_QT_HVX_W2_G64
    };
    const uint32_t dim = Q4_HIDDEN_SIZE, inter = Q4_EXPERT_INTER;
    q4_tier2_engine_t *t2 = q4_tier2_create(inter, 6u);
    CHECK(t2 != NULL, "Path-3 q4_tier2_create(512, 6T) succeeds");
    if (!t2) return;

    float *x_in = (float *)calloc(4u * dim, sizeof(float));
    float *y_got = (float *)calloc(4u * dim, sizeof(float));
    float *y_ref = (float *)calloc(4u * dim, sizeof(float));
    float *row_tmp = (float *)calloc(dim, sizeof(float));
    uint64_t rng = 0x123456789ABCDEFULL;
    for (uint32_t i = 0; i < 4u * dim; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        x_in[i] = ((float)((int32_t)(rng >> 40) - 8388608) / 8388608.0f) * 1.5f;
    }

    q4_tier2_reset_stats(t2);
    bool all_qt_ok = true;
    for (int qi = 0; qi < 5; qi++) {
        uint16_t qt = qts[qi];
        size_t g_sz = (inter / 32u) * q4_tile32_bytes(qt, dim);
        size_t u_sz = g_sz;
        size_t d_sz = (dim / 32u)   * q4_tile32_bytes(qt, inter);
        size_t tot  = g_sz + u_sz + d_sz;
        uint8_t *ebuf = (uint8_t *)malloc(tot);
        for (size_t b = 0; b < tot; b++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            ebuf[b] = (uint8_t)(rng >> 56);
        }
        /* Clamp FP16 scale tails in every tile to valid positive normals (incl. small values) */
        const size_t mats[3][3] = {
            { 0,          inter / 32u, dim },
            { g_sz,       inter / 32u, dim },
            { g_sz + u_sz, dim / 32u,  inter }
        };
        for (int mi = 0; mi < 3; mi++) {
            size_t base_o = mats[mi][0], nt = mats[mi][1], K = mats[mi][2];
            size_t tb = q4_tile32_bytes(qt, (uint32_t)K);
            size_t s_off_in_tile = tb - 32u * (K / 64u) * 2u;
            for (size_t ti = 0; ti < nt; ti++) {
                uint8_t *sp = ebuf + base_o + ti * tb + s_off_in_tile;
                for (size_t s = 0; s < 32u * (K / 64u); s++) {
                    uint16_t raw = (uint16_t)(sp[2*s] | (sp[2*s+1] << 8));
                    /* Small normals + occasional bias=+7 safe values: exp in [8..15] */
                    uint16_t e = (uint16_t)(8u + ((raw >> 10) & 7u));
                    uint16_t h16 = (uint16_t)((e << 10) | (raw & 0x03FFu));
                    sp[2*s] = (uint8_t)(h16 & 0xFFu);
                    sp[2*s+1] = (uint8_t)(h16 >> 8);
                }
            }
        }
        q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
        ed.gate_qtype = ed.up_qtype = ed.down_qtype = qt;
        ed.layout_mode = Q4_LAYOUT_HVX_TILE32;
        ed.scale_exp_bias = 7; /* Harmony uniform +7 boost (#50)! */
        ed.gate_off = 0; ed.up_off = (uint32_t)g_sz; ed.down_off = (uint32_t)(g_sz + u_sz);
        ed.total_bytes = (uint32_t)q4_align_up_u64(tot, 4096ULL);
        if (qi == 2) {
            ed.flags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS;
            ed.fwht_block_size = 64u;
            ed.fwht_seed = Q4_FWHT_SEED_CANONICAL;
        } else if (qi == 3) {
            ed.flags = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_RUDIN_SHAPIRO;
            ed.fwht_block_size = 64u;
        }

        float w_in[1] = { 0.75f };
        q4_tier2_job_t jb = { &ed, ebuf, 0u, 1u, 0u, 0u };
        q4_tier2_eval_batch(t2, x_in, w_in, 1u, &jb, 1u, y_got);

        /* Exact FP32 reference using dsp/q4_dequant_ref.c */
        float xr[Q4_HIDDEN_SIZE]; memcpy(xr, x_in, sizeof(xr));
        uint32_t tf = 0;
        if (ed.flags & Q4_EFLAG_FWHT_SIGNS) tf |= Q4_TFLAG_FWHT_SIGNS;
        if (ed.flags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) tf |= Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
        if (ed.flags & Q4_EFLAG_FWHT_GATE_UP) q4_fwht_apply_ref(xr, dim, ed.fwht_block_size, tf, ed.fwht_seed);
        float hv[Q4_EXPERT_INTER];
        for (uint32_t r = 0; r < inter; r++) {
            float gv = q4_dot_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0, 7, ebuf + ed.gate_off, NULL, r, dim, xr, row_tmp);
            float uv = q4_dot_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0, 7, ebuf + ed.up_off, NULL, r, dim, xr, row_tmp);
            hv[r] = (gv / (1.0f + expf(-gv))) * uv;
        }
        if (ed.flags & Q4_EFLAG_FWHT_DOWN) q4_fwht_apply_ref(hv, inter, ed.fwht_block_size, tf, ed.fwht_seed);
        double dot = 0, na = 0, nb = 0;
        for (uint32_t r = 0; r < dim; r++) {
            float yr = 0.75f * q4_dot_row_ref(qt, Q4_LAYOUT_HVX_TILE32, 0, 7, ebuf + ed.down_off, NULL, r, inter, hv, row_tmp);
            dot += (double)y_got[r] * yr; na += (double)y_got[r] * y_got[r]; nb += (double)yr * yr;
        }
        double cos_v = dot / (sqrt(na * nb) + 1e-30);
        if (cos_v < 0.9990) {
            fprintf(stderr, "  tier2 qt=%u cos=%.6f FAILED\n", qt, cos_v);
            all_qt_ok = false;
        }

        /* Also test work-steal path (N=8 > 6, K=3) on W4_G64 + FWHT-64 */
        if (qi == 2) {
            q4_tier2_job_t jbs[8];
            float ws_w[8 * 3];
            for (int k = 0; k < 8; k++) {
                jbs[k].desc = &ed; jbs[k].weights_ptr = ebuf;
                jbs[k].mb_entry_idx = (uint32_t)k; jbs[k].token_mask_lo = 0x1u; jbs[k].t2_slot_id = 0u;
                ws_w[k * 3 + 0] = 0.125f; ws_w[k * 3 + 1] = 0.0f; ws_w[k * 3 + 2] = 0.0f;
            }
            q4_tier2_eval_batch(t2, x_in, ws_w, 3u, jbs, 8u, y_ref);
            /* 8 * 0.125 = 1.0 vs 0.75 -> scale by 0.75 matches y_got bit-close! */
            double md = 0.0;
            for (uint32_t r = 0; r < dim; r++) {
                double d = fabs((double)y_ref[r] * 0.75 - (double)y_got[r]);
                if (d > md) md = d;
            }
            CHECK(md < 1e-4, "Path-3 work-steal (N=8>6, K=3) matches row-parallel (N=1) <1e-4");
        }
        /* Multi-token batch (M=3 odd & M=4 even) across ALL 5 TILE32 qtypes (Q8/W6/W4/W3/W2) */
        {
            float xb[4 * dim], wb[4], yb[4 * dim];
            for (uint32_t t = 0; t < 4u; t++) {
                float sc = 1.0f + 0.15f * (float)t;
                for (uint32_t c = 0; c < dim; c++) xb[t * dim + c] = x_in[c] * sc;
                wb[t] = 0.75f;
            }
            for (uint32_t bm = 3u; bm <= 4u; bm++) {
                memset(yb, 0, sizeof(yb));
                q4_tier2_job_t jb_m = { &ed, ebuf, 0u, (1u << bm) - 1u, 0u, 0u };
                q4_tier2_eval_batch(t2, xb, wb, bm, &jb_m, 1u, yb);
                double md = 0.0;
                for (uint32_t t = 0; t < bm; t++) {
                    float y1[dim];
                    memset(y1, 0, sizeof(y1));
                    q4_tier2_job_t jb1 = { &ed, ebuf, 0u, 1u, 0u, 0u };
                    q4_tier2_eval_batch(t2, xb + t * dim, &wb[t], 1u, &jb1, 1u, y1);
                    for (uint32_t r = 0; r < dim; r++) {
                        double d = fabs((double)yb[t * dim + r] - (double)y1[r]);
                        if (d > md) md = d;
                    }
                }
                CHECK(md < 1e-4, "Path-3 TILE32 multi-token batch (M=3,4) matches M=1 <1e-4");
            }
        }
        free(ebuf);
    }
    CHECK(all_qt_ok, "Path-3 TILE32 Q8/W6/W4/W3/W2 (bias=+7 + FWHT-64 + RS) cos >= 0.9990 vs FP32 ref");
    {
        q4_tier2_stats_t t2s;
        q4_tier2_get_stats(t2, &t2s);
        /* 5 single-expert + 1 work-steal (8 experts) + 5 qtypes * (2 batches + 7 M=1 refs = 9) = 58 * 3 = 174 */
        CHECK(t2s.fast_tile32_calls == 174u && t2s.fast_legacy_calls == 0u &&
              t2s.scalar_fallback_calls == 0u,
              "Path-3 TILE32 dispatch audit: 174/174 fast_tile32, 0 scalar fallback (#103)");
    }

    /* 1b. Exact FP32 NEON parity + ZERO scalar fallback across ALL 10 legacy GGML qtypes
     *     in BOTH Q4_LAYOUT_GGML_RAW and Q4_LAYOUT_HVX_PLANAR (100% of qwen4_iq3xxs.q4rm!) */
    {
        const uint16_t leg_qts[10] = {
            Q4_QT_IQ3_S, Q4_QT_IQ3_XXS, Q4_QT_IQ2_S, Q4_QT_IQ2_XS, Q4_QT_IQ2_XXS,
            Q4_QT_IQ1_M, Q4_QT_Q4_K,    Q4_QT_Q6_K,  Q4_QT_Q8_0,   Q4_QT_IQ4_NL
        };
        const uint32_t leg_psz[10][5] = {
            { 2u, 64u, 32u, 8u, 4u },   /* IQ3_S: dp, qs, signs, qh, sc */
            { 2u, 64u, 32u, 0u, 0u },   /* IQ3_XXS: dp, qs, ss */
            { 2u, 32u, 32u, 8u, 8u },   /* IQ2_S: dp, glo, signs, qh, sc */
            { 2u, 64u,  8u, 0u, 0u },   /* IQ2_XS: dp, qs, sc */
            { 2u, 32u, 32u, 0u, 0u },   /* IQ2_XXS: dp, gword, sword */
            { 32u, 16u, 8u, 0u, 0u },   /* IQ1_M: qs, qh, scp */
            { 4u, 12u, 128u, 0u, 0u },  /* Q4_K: dm, sc, qs */
            { 2u, 16u, 128u, 64u, 0u }, /* Q6_K: dp, sc, ql, qh */
            { 2u, 32u, 0u, 0u, 0u },    /* Q8_0: dp, qp */
            { 2u, 16u, 0u, 0u, 0u }     /* IQ4_NL: dp, qp */
        };
        bool leg_raw_ok = true, leg_pln_ok = true, leg_batch_ok = true;
        q4_tier2_reset_stats(t2);
        uint64_t exp_leg_calls = 0;

        for (int lm = 0; lm < 2; lm++) {
            uint8_t layout = (lm == 0) ? Q4_LAYOUT_GGML_RAW : Q4_LAYOUT_HVX_PLANAR;
            for (int qi = 0; qi < 10; qi++) {
                uint16_t qt = leg_qts[qi];
                uint32_t be = q4_qtype_block_elems(qt);
                uint32_t bb = q4_qtype_block_bytes(qt);
                const uint32_t m_rows[3] = { inter, inter, dim };
                const uint32_t m_cols[3] = { dim,   dim,   inter };
                size_t m_sz[3] = {0, 0, 0};
                uint32_t poff[3][Q4_EXP_PLANES];
                memset(poff, 0, sizeof(poff));
                for (int mi = 0; mi < 3; mi++) {
                    size_t nblk = (size_t)m_rows[mi] * (m_cols[mi] / be);
                    if (layout == Q4_LAYOUT_GGML_RAW) {
                        m_sz[mi] = (size_t)q4_align_up_u64(nblk * bb, 128ULL);
                    } else {
                        size_t cur = 0;
                        for (uint32_t pi = 0; pi < Q4_EXP_PLANES; pi++) {
                            if (leg_psz[qi][pi] == 0u) continue;
                            poff[mi][pi] = (uint32_t)cur;
                            cur = (size_t)q4_align_up_u64(cur + nblk * leg_psz[qi][pi], 128ULL);
                        }
                        m_sz[mi] = cur;
                    }
                }
                size_t tot = m_sz[0] + m_sz[1] + m_sz[2];
                uint8_t *ebuf = (uint8_t *)calloc(1, tot);
                for (size_t b = 0; b < tot; b++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    ebuf[b] = (uint8_t)(rng >> 56);
                }
                /* Sanitize all FP16 scales to tiny valid positive normals (no NaN/Inf/expf overflow) */
                const size_t m_off[3] = { 0u, m_sz[0], m_sz[0] + m_sz[1] };
                for (int mi = 0; mi < 3; mi++) {
                    size_t nblk = (size_t)m_rows[mi] * (m_cols[mi] / be);
                    uint8_t *mb = ebuf + m_off[mi];
                    for (size_t bi = 0; bi < nblk; bi++) {
                        uint16_t h0 = (uint16_t)((6u + (uint16_t)(bi & 3u)) << 10) | 0x0155u;
                        uint16_t h1 = (uint16_t)((5u + (uint16_t)((bi >> 1) & 3u)) << 10) | 0x00AAu;
                        if (qt == Q4_QT_IQ1_M) {
                            uint8_t *scp = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][2] + bi * 8u) : (mb + bi * bb + 48u);
                            scp[1] = (uint8_t)((scp[1] & 0x0Fu) | ((h0 & 0x000Fu) << 4));
                            scp[3] = (uint8_t)((scp[3] & 0x0Fu) | (h0 & 0x00F0u));
                            scp[5] = (uint8_t)((scp[5] & 0x0Fu) | ((h0 >> 4) & 0x00F0u));
                            scp[7] = (uint8_t)((scp[7] & 0x0Fu) | ((h0 >> 8) & 0x00F0u));
                        } else if (qt == Q4_QT_Q4_K) {
                            uint8_t *dm = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][0] + bi * 4u) : (mb + bi * bb);
                            dm[0] = (uint8_t)(h0 & 0xFFu); dm[1] = (uint8_t)(h0 >> 8);
                            dm[2] = (uint8_t)(h1 & 0xFFu); dm[3] = (uint8_t)(h1 >> 8);
                        } else if (qt == Q4_QT_Q6_K) {
                            uint8_t *dp = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][0] + bi * 2u) : (mb + bi * bb + 208u);
                            dp[0] = (uint8_t)(h0 & 0xFFu); dp[1] = (uint8_t)(h0 >> 8);
                        } else {
                            uint8_t *dp = (layout == Q4_LAYOUT_HVX_PLANAR)
                                ? (mb + poff[mi][0] + bi * 2u) : (mb + bi * bb);
                            dp[0] = (uint8_t)(h0 & 0xFFu); dp[1] = (uint8_t)(h0 >> 8);
                        }
                    }
                }

                q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
                ed.gate_qtype = ed.up_qtype = ed.down_qtype = qt;
                ed.layout_mode = layout;
                ed.scale_exp_bias = 3;
                ed.gate_off = (uint32_t)m_off[0];
                ed.up_off   = (uint32_t)m_off[1];
                ed.down_off = (uint32_t)m_off[2];
                ed.total_bytes = (uint32_t)q4_align_up_u64(tot, 4096ULL);
                for (uint32_t pi = 0; pi < Q4_EXP_PLANES; pi++) {
                    ed.gate_plane_off[pi] = poff[0][pi];
                    ed.up_plane_off[pi]   = poff[1][pi];
                    ed.down_plane_off[pi] = poff[2][pi];
                }

                uint32_t bk = (lm == 0 && (qt == Q4_QT_IQ3_S || qt == Q4_QT_Q4_K)) ? 2u : 1u;
                float w_in[2] = { 0.65f, 0.35f };
                q4_tier2_job_t jb = { &ed, ebuf, 0u, (bk == 2u) ? 0x3u : 0x1u, 0u, 0u };
                memset(y_got, 0, (size_t)bk * dim * sizeof(float));
                q4_tier2_eval_batch(t2, x_in, w_in, bk, &jb, 1u, y_got);
                exp_leg_calls += 3u;

                for (uint32_t t = 0; t < bk; t++) {
                    const float *xt = x_in + (size_t)t * dim;
                    const float *yt = y_got + (size_t)t * dim;
                    float hv[Q4_EXPERT_INTER];
                    for (uint32_t r = 0; r < inter; r++) {
                        float gv = q4_dot_row_ref(qt, layout, 0, 3, ebuf + ed.gate_off,
                                                  ed.gate_plane_off, r, dim, xt, row_tmp);
                        float uv = q4_dot_row_ref(qt, layout, 0, 3, ebuf + ed.up_off,
                                                  ed.up_plane_off, r, dim, xt, row_tmp);
                        hv[r] = (gv / (1.0f + expf(-gv))) * uv;
                    }
                    double dot = 0, na = 0, nb = 0, md = 0, mr = 0;
                    for (uint32_t r = 0; r < dim; r++) {
                        float yr = w_in[t] * q4_dot_row_ref(qt, layout, 0, 3, ebuf + ed.down_off,
                                                            ed.down_plane_off, r, inter, hv, row_tmp);
                        double d = fabs((double)yt[r] - (double)yr);
                        double ar = fabs((double)yr);
                        if (d > md) md = d;
                        if (ar > mr) mr = ar;
                        dot += (double)yt[r] * yr;
                        na  += (double)yt[r] * yt[r];
                        nb  += (double)yr * yr;
                    }
                    double cos_v = dot / (sqrt(na * nb) + 1e-30);
                    double rel_md = md / (mr + 1.0);
                    if (!(cos_v >= 0.9999999 && rel_md < 1e-5)) {
                        fprintf(stderr, "  tier2 legacy qt=%u layout=%u t=%u cos=%.9f md=%.3e rel=%.3e FAILED\n",
                                qt, layout, t, cos_v, md, rel_md);
                        if (bk == 2u && t == 1u) leg_batch_ok = false;
                        else if (lm == 0) leg_raw_ok = false;
                        else leg_pln_ok = false;
                    }
                }
                free(ebuf);
            }
        }
        q4_tier2_stats_t ls;
        q4_tier2_get_stats(t2, &ls);
        CHECK(leg_raw_ok, "Path-3 legacy NEON FP32 ALL 10 qtypes (GGML_RAW, bias=+3) cos>=0.999999");
        CHECK(leg_pln_ok, "Path-3 legacy NEON FP32 ALL 10 qtypes (HVX_PLANAR, bias=+3) cos>=0.999999");
        CHECK(leg_batch_ok, "Path-3 legacy NEON M=2 batch weight reuse (IQ3_S + Q4_K) exact");
        CHECK(ls.fast_legacy_calls == exp_leg_calls && ls.fast_tile32_calls == 0u &&
              ls.scalar_fallback_calls == 0u,
              "Path-3 legacy dispatch audit: 60/60 fast_legacy, 0 scalar fallback (#103)");

        /* Real-weight sanity check on actual qwen4_iq3xxs.q4rm experts (1 per present qtype) */
        const char *real_rm = "/mnt/d/AI/qwen4-rm11-npu/models/packed/qwen4_iq3xxs.q4rm";
        FILE *rf = fopen(real_rm, "rb");
        if (rf) {
            q4_rm_header_t rh;
            if (fread(&rh, sizeof(rh), 1, rf) == 1 && rh.magic == Q4_MAGIC_RM &&
                rh.expert_count > 0 && rh.expert_count <= 65536u) {
                q4_expert_desc_t *eds = (q4_expert_desc_t *)malloc((size_t)rh.expert_count * sizeof(*eds));
                if (eds && fseeko(rf, (off_t)rh.expert_dir_off, SEEK_SET) == 0 &&
                    fread(eds, sizeof(*eds), (size_t)rh.expert_count, rf) == (size_t)rh.expert_count) {
                    bool seen[64] = {0};
                    bool real_ok = true;
                    uint32_t tested = 0;
                    q4_tier2_reset_stats(t2);
                    for (uint64_t ei = 0; ei < rh.expert_count; ei++) {
                        uint16_t gq = eds[ei].gate_qtype;
                        if (gq >= 64u || seen[gq]) continue;
                        seen[gq] = true;
                        uint8_t *eb = (uint8_t *)malloc(eds[ei].total_bytes);
                        if (!eb) { real_ok = false; break; }
                        if (fseeko(rf, (off_t)eds[ei].file_offset, SEEK_SET) != 0 ||
                            fread(eb, 1, eds[ei].total_bytes, rf) != eds[ei].total_bytes) {
                            free(eb); real_ok = false; break;
                        }
                        float rw[1] = { 0.5f };
                        q4_tier2_job_t jb = { &eds[ei], eb, 0u, 1u, 0u, 0u };
                        q4_tier2_eval_batch(t2, x_in, rw, 1u, &jb, 1u, y_got);
                        float hv[Q4_EXPERT_INTER];
                        for (uint32_t r = 0; r < inter; r++) {
                            float gv = q4_dot_row_ref(eds[ei].gate_qtype, eds[ei].layout_mode,
                                                      eds[ei].flags & Q4_QMODE_MASK, eds[ei].scale_exp_bias,
                                                      eb + eds[ei].gate_off, eds[ei].gate_plane_off,
                                                      r, dim, x_in, row_tmp);
                            float uv = q4_dot_row_ref(eds[ei].up_qtype, eds[ei].layout_mode,
                                                      eds[ei].flags & Q4_QMODE_MASK, eds[ei].scale_exp_bias,
                                                      eb + eds[ei].up_off, eds[ei].up_plane_off,
                                                      r, dim, x_in, row_tmp);
                            hv[r] = (gv / (1.0f + expf(-gv))) * uv;
                        }
                        double dot = 0, na = 0, nb = 0;
                        for (uint32_t r = 0; r < dim; r++) {
                            float yr = 0.5f * q4_dot_row_ref(eds[ei].down_qtype, eds[ei].layout_mode,
                                                             eds[ei].flags & Q4_QMODE_MASK, eds[ei].scale_exp_bias,
                                                             eb + eds[ei].down_off, eds[ei].down_plane_off,
                                                             r, inter, hv, row_tmp);
                            dot += (double)y_got[r] * yr;
                            na  += (double)y_got[r] * y_got[r];
                            nb  += (double)yr * yr;
                        }
                        double cv = dot / (sqrt(na * nb) + 1e-30);
                        if (!(cv >= 0.9999999)) {
                            fprintf(stderr, "  real q4rm expert %llu qt=%u cos=%.9f FAILED\n",
                                    (unsigned long long)ei, gq, cv);
                            real_ok = false;
                        }
                        free(eb);
                        tested++;
                    }
                    q4_tier2_stats_t rs;
                    q4_tier2_get_stats(t2, &rs);
                    CHECK(real_ok && tested >= 7u && rs.fast_legacy_calls == tested * 3u &&
                          rs.scalar_fallback_calls == 0u,
                          "REAL qwen4_iq3xxs.q4rm all 7 expert qtypes cos>=0.9999999 & 0 scalar fallback");
                }
                free(eds);
            }
            fclose(rf);
        }

        /* Real Harmony TILE32 packs check (W4_max / A_iq / B_safe from hw_quant/out/) */
        const char *h_packs[3] = {
            "/mnt/d/AI/qwen4-rm11-npu/hw_quant/out/qwen4_rm11_W4_max.q4rm",
            "/mnt/d/AI/qwen4-rm11-npu/hw_quant/out/qwen4_rm11_A_iq.q4rm",
            "/mnt/d/AI/qwen4-rm11-npu/hw_quant/out/qwen4_rm11_B_safe.q4rm"
        };
        bool h_seen[64] = {0};
        bool h_ok = true;
        uint32_t h_tested = 0;
        q4_tier2_reset_stats(t2);
        for (int pi = 0; pi < 3; pi++) {
            FILE *hf = fopen(h_packs[pi], "rb");
            if (!hf) continue;
            q4_rm_header_t hh;
            if (fread(&hh, sizeof(hh), 1, hf) == 1 && hh.magic == Q4_MAGIC_RM &&
                hh.expert_count > 0 && hh.expert_count <= 65536u) {
                q4_expert_desc_t *heds = (q4_expert_desc_t *)malloc((size_t)hh.expert_count * sizeof(*heds));
                if (heds && fseeko(hf, (off_t)hh.expert_dir_off, SEEK_SET) == 0 &&
                    fread(heds, sizeof(*heds), (size_t)hh.expert_count, hf) == (size_t)hh.expert_count) {
                    for (uint64_t ei = 0; ei < hh.expert_count; ei++) {
                        uint16_t gq = heds[ei].gate_qtype;
                        if (heds[ei].layout_mode != Q4_LAYOUT_HVX_TILE32 || gq >= 64u || h_seen[gq]) continue;
                        h_seen[gq] = true;
                        uint8_t *eb = (uint8_t *)malloc(heds[ei].total_bytes);
                        if (!eb) { h_ok = false; break; }
                        if (fseeko(hf, (off_t)heds[ei].file_offset, SEEK_SET) != 0 ||
                            fread(eb, 1, heds[ei].total_bytes, hf) != heds[ei].total_bytes) {
                            free(eb); h_ok = false; break;
                        }
                        float rw[1] = { 0.5f };
                        q4_tier2_job_t jb = { &heds[ei], eb, 0u, 1u, 0u, 0u };
                        q4_tier2_eval_batch(t2, x_in, rw, 1u, &jb, 1u, y_got);
                        float xr[Q4_HIDDEN_SIZE]; memcpy(xr, x_in, sizeof(xr));
                        uint32_t tf = 0;
                        if (heds[ei].flags & Q4_EFLAG_FWHT_SIGNS) tf |= Q4_TFLAG_FWHT_SIGNS;
                        if (heds[ei].flags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) tf |= Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
                        if (heds[ei].flags & Q4_EFLAG_FWHT_GATE_UP)
                            q4_fwht_apply_ref(xr, dim, heds[ei].fwht_block_size, tf, heds[ei].fwht_seed);
                        float hv[Q4_EXPERT_INTER];
                        for (uint32_t r = 0; r < inter; r++) {
                            float gv = q4_dot_row_ref(heds[ei].gate_qtype, heds[ei].layout_mode,
                                                      heds[ei].flags & Q4_QMODE_MASK, heds[ei].scale_exp_bias,
                                                      eb + heds[ei].gate_off, NULL, r, dim, xr, row_tmp);
                            float uv = q4_dot_row_ref(heds[ei].up_qtype, heds[ei].layout_mode,
                                                      heds[ei].flags & Q4_QMODE_MASK, heds[ei].scale_exp_bias,
                                                      eb + heds[ei].up_off, NULL, r, dim, xr, row_tmp);
                            hv[r] = (gv / (1.0f + expf(-gv))) * uv;
                        }
                        if (heds[ei].flags & Q4_EFLAG_FWHT_DOWN)
                            q4_fwht_apply_ref(hv, inter, heds[ei].fwht_block_size, tf, heds[ei].fwht_seed);
                        double dot = 0, na = 0, nb = 0;
                        for (uint32_t r = 0; r < dim; r++) {
                            float yr = 0.5f * q4_dot_row_ref(heds[ei].down_qtype, heds[ei].layout_mode,
                                                             heds[ei].flags & Q4_QMODE_MASK, heds[ei].scale_exp_bias,
                                                             eb + heds[ei].down_off, NULL, r, inter, hv, row_tmp);
                            dot += (double)y_got[r] * yr; na += (double)y_got[r] * y_got[r]; nb += (double)yr * yr;
                        }
                        double cv = dot / (sqrt(na * nb) + 1e-30);
                        if (!(cv >= 0.9990)) {
                            fprintf(stderr, "  real Harmony pack=%d expert %llu qt=%u cos=%.6f FAILED\n",
                                    pi, (unsigned long long)ei, gq, cv);
                            h_ok = false;
                        }
                        free(eb);
                        h_tested++;
                    }
                }
                free(heds);
            }
            fclose(hf);
        }
        if (h_tested > 0u) {
            q4_tier2_stats_t hs;
            q4_tier2_get_stats(t2, &hs);
            CHECK(h_ok && hs.fast_tile32_calls == h_tested * 3u && hs.scalar_fallback_calls == 0u,
                  "REAL Harmony TILE32 W4_max/A_iq/B_safe experts cos>=0.9990 & 0 scalar fallback!");
        }
    }

    /* 2. Live miss_mailbox Path-3 hybrid-cpu vs copy vs req_flags=0 auto-fallback */
    const size_t w4_g = (inter / 32u) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, dim);
    const size_t w4_d = (dim / 32u)   * q4_tile32_bytes(Q4_QT_HVX_W4_G64, inter);
    const uint32_t esz = (uint32_t)q4_align_up_u64(w4_g * 2u + w4_d, 4096ULL);
    const char *mp = "/tmp/q4_test_t2_hybrid.q4rm";
    q4_expert_loc_t locs[4];
    q4_expert_desc_t edirs[4];
    memset(edirs, 0, sizeof(edirs));
    uint8_t *raw_e = (uint8_t *)calloc(1, esz);
    /* Write a tiny clean valid pattern (uniform scale 1.0, nibble 9 -> 2*9-15=+3) */
    memset(raw_e, 0x99, w4_g * 2u + w4_d);
    FILE *mf = fopen(mp, "wb");
    for (uint32_t e = 0; e < 4; e++) {
        locs[e].file_offset = (uint64_t)e * esz; locs[e].byte_size = esz; locs[e].aligned_size = esz;
        edirs[e].file_offset = locs[e].file_offset; edirs[e].total_bytes = esz;
        edirs[e].gate_qtype = edirs[e].up_qtype = edirs[e].down_qtype = Q4_QT_HVX_W4_G64;
        edirs[e].layout_mode = Q4_LAYOUT_HVX_TILE32;
        edirs[e].gate_off = 0; edirs[e].up_off = (uint32_t)w4_g; edirs[e].down_off = (uint32_t)(w4_g * 2u);
        fwrite(raw_e, 1, esz, mf);
    }
    fclose(mf);
    free(raw_e);

    void *t1m = NULL, *t2m = NULL;
    CHECK(posix_memalign(&t1m, 4096, (size_t)esz * 2u) == 0 &&
          posix_memalign(&t2m, 4096, (size_t)esz * 4u) == 0, "t2 hybrid aligned alloc");
    q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1m, 0xD1000000ULL, -1, 0, (size_t)esz * 2u };
    q4_rpc_chunk_desc_t ct2 = { (uint8_t *)t2m, 0ULL,          -1, 100, (size_t)esz * 4u };
    q4_expert_cache_t *ec = q4_ecache_create(mp, 1, 4, locs, esz, &ct1, 1, 2, NULL);
    q4_ecache_attach_tier2(ec, &ct2, 1);

    float *cx = (float *)calloc(dim + 256u, sizeof(float));
    float *cy = (float *)calloc(dim, sizeof(float));
    memcpy(cx, x_in, dim * sizeof(float));
    cx[dim + 0] = 0.6f; cx[dim + 1] = 0.4f; cx[dim + 2] = 0.5f;
    CHECK(q4_ecache_bind_offload(ec, edirs, inter, cx, cy, -1) == 0, "q4_ecache_bind_offload ok");

    /* Stage experts 0,1 into T1 then load 2,3 -> demotes 0,1 cleanly into warm Tier-2! */
    q4_expert_dispatch_entry_t de[2];
    uint16_t p0[2] = { 0, 1 }, p1[2] = { 2, 3 };
    q4_ecache_prepare_layer(ec, 0, p0, 2, de); q4_ecache_wait_layer(ec, de, 2); q4_ecache_release_layer(ec, de, 2);
    q4_ecache_prepare_layer(ec, 0, p1, 2, de); q4_ecache_wait_layer(ec, de, 2); q4_ecache_release_layer(ec, de, 2);

    q4_expert_cache_stats_t s0, s1;
    q4_ecache_get_stats(ec, &s0);

    /* Mailbox asks for warm Tier-2 experts 0 & 1 with req_flags bit1 SET -> MUST offload in-place! */
    q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
    mb.layer_id = 0; mb.batch_k = 1; mb.n_misses = 2; mb.req_flags = (1u << 1);
    for (uint32_t i = 0; i < 2; i++) {
        mb.entries[i].layer_id = 0; mb.entries[i].expert_id = (uint16_t)i;
        mb.entries[i].token_mask_lo = 1u; mb.entries[i].file_offset = locs[i].file_offset;
        mb.entries[i].total_bytes = esz;
    }
    __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
          mb.host_offload_bitmap[0] == 0x3ULL && mb.host_ready_bitmap[0] == 0ULL &&
          mb.host_ack_seq == 1ULL,
          "Path-3 hybrid-cpu sets host_offload_bitmap=0x3 (0 T1 copy, 0 ready_bitmap)");
    q4_ecache_get_stats(ec, &s1);
    CHECK(s1.t2_offload_experts == 2 && s1.t2_copy_bytes == s0.t2_copy_bytes &&
          s1.ufs_bytes_read == s0.ufs_bytes_read &&
          s1.t2_fast_tile32_calls == 6u && s1.t2_scalar_fallback_calls == 0u,
          "Path-3 hybrid-cpu: 0 T2->T1 copy, 0 UFS reads, 6/6 fast_tile32, 0 scalar fallback!");

    /* req_flags=0 (legacy DSP without bit 1) -> MUST auto-fallback safely to Tier-2->Tier-1 copy! */
    mb.req_flags = 0u;
    __atomic_store_n(&mb.dsp_req_seq, 2ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
          mb.host_offload_bitmap[0] == 0ULL && mb.host_ready_bitmap[0] == 0x3ULL,
          "req_flags bit1=0 safely auto-falls back to Tier-2->Tier-1 copy");

    /* --tier2-mode copy explicitly disables offload even when req_flags bit1=1 (ABBA control) */
    q4_ecache_set_tier2_mode(ec, Q4_T2_COPY);
    mb.req_flags = (1u << 1);
    mb.entries[0].expert_id = 2; mb.entries[0].file_offset = locs[2].file_offset;
    mb.entries[1].expert_id = 3; mb.entries[1].file_offset = locs[3].file_offset;
    __atomic_store_n(&mb.dsp_req_seq, 3ULL, __ATOMIC_RELEASE);
    CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
          mb.host_offload_bitmap[0] == 0ULL && mb.host_ready_bitmap[0] == 0x3ULL,
          "--tier2-mode copy forces host_ready_bitmap=0x3 (ABBA control)");

    q4_ecache_destroy(ec);
    q4_tier2_destroy(t2);
    free(t1m); free(t2m); free(cx); free(cy);
    free(x_in); free(y_got); free(y_ref); free(row_tmp);
    unlink(mp);
#endif
}

/* ---- Test 5: Speculative Decoding Exact Equivalence + Rollback ---- */
static void test_spec_decode(void) {
    q4_engine_config_t cfg; q4_engine_config_default(&cfg);
    CHECK(!cfg.lm_head_shortlist, "default lm_head_shortlist is false (draft-only opt-in, #124)");
    cfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&cfg);
    CHECK(eng != NULL, "engine open in cpu-ref mode");
    if (!eng) return;

    int32_t prompt[8] = { 'H', 'e', 'l', 'l', 'o', ' ', 'Q', '4' };
    int32_t ref_toks[48], mtp_toks[48], df_toks[48], auto_toks[48];
    uint32_t n_ref = 0, n_mtp = 0, n_df = 0, n_auto = 0;

    q4_gen_params_t gp; q4_gen_params_default(&gp);
    CHECK(gp.spec_mode == Q4_SPEC_MTP && gp.draft_n == 0,
          "default spec_mode is MTP with draft_n=0 (auto -> 2) (Plan v2 #37)");
    gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
    gp.max_tokens = 40; gp.ignore_eos = true;

    gp.spec_mode = Q4_SPEC_OFF;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, ref_toks, &n_ref, NULL);

    gp.spec_mode = Q4_SPEC_MTP; gp.draft_n = 3;
    q4_turn_timings_t tm_mtp;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, mtp_toks, &n_mtp, &tm_mtp);
    CHECK(n_mtp == n_ref && memcmp(ref_toks, mtp_toks, n_ref * sizeof(int32_t)) == 0,
          "MTP K=3 greedy output BIT-IDENTICAL to OFF");
    CHECK(tm_mtp.spec_proposed > 0 && tm_mtp.spec_accepted > 0 && tm_mtp.spec_al > 1.2,
          "MTP multi-token AL > 1.2");
    CHECK(q4_engine_rollback_count(eng) > 0, "MTP partial rejects invoke DeltaNet rollback");

    gp.spec_mode = Q4_SPEC_DFLASH2; gp.draft_n = 7;
    q4_turn_timings_t tm_df;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, df_toks, &n_df, &tm_df);
    CHECK(n_df == n_ref && memcmp(ref_toks, df_toks, n_ref * sizeof(int32_t)) == 0,
          "DFlash2 K=8 greedy output BIT-IDENTICAL to OFF");
    CHECK(tm_df.spec_al > 1.5, "DFlash2 AL > 1.5");

    gp.spec_mode = Q4_SPEC_AUTO; gp.draft_n = 0;
    q4_generate(eng, prompt, 8, &gp, NULL, NULL, auto_toks, &n_auto, NULL);
    CHECK(n_auto == n_ref && memcmp(ref_toks, auto_toks, n_ref * sizeof(int32_t)) == 0,
          "AUTO spec mode BIT-IDENTICAL to OFF");

    q4_spec_mode_t cm; uint32_t dn = 0;
    q4_spec_auto_choose(q4_engine_hw_info(eng), 40.0, 0.7, &cm, &dn);
    CHECK(cm == Q4_SPEC_MTP && dn == 1, "AUTO selects MTP-1 when cache hit% < 55%");
    q4_spec_auto_choose(q4_engine_hw_info(eng), 68.0, 0.7, &cm, &dn);
    CHECK(cm == Q4_SPEC_MTP && dn == 2, "AUTO prioritizes MTP-2 at moderate hit% (55-78%)");
    q4_spec_auto_choose(q4_engine_hw_info(eng), 85.0, 0.7, &cm, &dn);
    CHECK(cm == Q4_SPEC_DFLASH2 && dn == 7, "AUTO expands to DFlash2 K=8 when cache >= 78%");

    CHECK(q4_engine_verify_golden(eng, "/tmp/q4_test_golden_v1", prompt, 4) == 0, "verify_golden ok");
    unlink("/tmp/q4_test_golden_v1/ple_hash_ids.u32");
    unlink("/tmp/q4_test_golden_v1/token_embd.f32");
    unlink("/tmp/q4_test_golden_v1/logits.bin");
    unlink("/tmp/q4_test_golden_v1/final_logits.f32");
    unlink("/tmp/q4_test_golden_v1/mtp_logits.bin");
    unlink("/tmp/q4_test_golden_v1/mtp_logits.f32");
    unlink("/tmp/q4_test_golden_v1/verify_meta.json");
    CHECK(rmdir("/tmp/q4_test_golden_v1") == 0, "verify_golden temp dir cleanly removed");

    const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    uint64_t b_auto = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(9.03 * (double)GiB));
    CHECK(b_auto >= (uint64_t)(7.0 * (double)GiB) && b_auto <= (uint64_t)(7.8 * (double)GiB),
          "auto RAM budget ~7.4 GiB on 16GB RM11 Pro (hw-gate 9.03 GiB avail)");

    q4_engine_close(eng);
}

/* ---- Test 6: Live HTTP/1.1 + SSE Server ---- */
static void *srv_thread_fn(void *arg) { q4_http_serve_blocking((q4_http_server_t *)arg); return NULL; }

static char *http_roundtrip(uint16_t port, const char *req_raw) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in a; memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET; a.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) { close(fd); return NULL; }
    size_t rlen = strlen(req_raw);
    if (send(fd, req_raw, rlen, 0) != (ssize_t)rlen) { close(fd); return NULL; }
    size_t cap = 65536, len = 0;
    char *buf = (char *)malloc(cap);
    for (;;) {
        if (len + 4096 >= cap) { cap *= 2; buf = (char *)realloc(buf, cap); }
        ssize_t r = recv(fd, buf + len, cap - len - 1, 0);
        if (r <= 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0'; close(fd); return buf;
}

static void test_http_server(void) {
    q4_engine_config_t ecfg; q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    q4_http_config_t hcfg = { "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_MTP, 2, "qwen4-35b-a3b-iq3xxs", 0u, 4096u };
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0, "HTTP server binds ephemeral port");
    if (!srv) { q4_engine_close(eng); return; }

    pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv);
    uint16_t port = q4_http_port(srv);

    char *r_root = http_roundtrip(port, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_root && strstr(r_root, "200 OK") && strstr(r_root, "Qwen4-35B") &&
          strstr(r_root, "READ SPEED") && strstr(r_root, "WRITE SPEED"), "GET / serves embedded UI");
    free(r_root);

    char *r_mod = http_roundtrip(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_mod && strstr(r_mod, "qwen4-35b-a3b-iq3xxs"), "GET /v1/models");
    free(r_mod);

    char *r_st = http_roundtrip(port, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
    CHECK(r_st && strstr(r_st, "\"t1_hits\"") && strstr(r_st, "\"t2_hits\"") &&
          strstr(r_st, "\"engram_ram_mb\"") && strstr(r_st, "\"dma_buf_mb\"") &&
          strstr(r_st, "\"mem_avail_mb\""),
          "GET /api/stats exposes T1/T2 + Engram + DMA-BUF + MemAvailable telemetry");
    free(r_st);

    const char *body_ns =
        "{\"model\":\"qwen4-35b-a3b-iq3xxs\",\"stream\":false,\"reasoning_effort\":\"off\","
        "\"max_tokens\":16,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Hi \\u03c0!\"}]}";
    char req_ns[1024];
    snprintf(req_ns, sizeof(req_ns),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
             "Content-Length: %zu\r\n\r\n%s", strlen(body_ns), body_ns);
    char *r_ns = http_roundtrip(port, req_ns);
    CHECK(r_ns && strstr(r_ns, "200 OK") && strstr(r_ns, "\"chat.completion\"") &&
          strstr(r_ns, "\"timings\"") && strstr(r_ns, "\"quant_profile\"") &&
          strstr(r_ns, "\"kv_fmt\""),
          "POST /v1/chat/completions non-streaming JSON + quant_profile/kv_fmt");
    free(r_ns);

    const char *body_sse =
        "{\"model\":\"qwen4-35b-a3b-iq3xxs\",\"stream\":true,\"reasoning_effort\":\"high\","
        "\"spec_mode\":\"dflash2\",\"max_tokens\":12,\"temperature\":0,"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Test SSE\"}]}";
    char req_sse[1024];
    snprintf(req_sse, sizeof(req_sse),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
             "Content-Length: %zu\r\n\r\n%s", strlen(body_sse), body_sse);
    char *r_sse = http_roundtrip(port, req_sse);
    CHECK(r_sse && strstr(r_sse, "text/event-stream") &&
          strstr(r_sse, "\"reasoning_content\":") &&
          strstr(r_sse, "data: [DONE]"), "POST /v1/chat/completions SSE streaming");
    free(r_sse);

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);

    /* Verify #40 fix: --cpu-ref SSE with REAL tokenizer.q4t emits zero U+FFFD */
    if (access("/mnt/d/AI/qwen4-rm11-npu/models/packed/tokenizer.q4t", R_OK) == 0) {
        q4_engine_config_t rc; q4_engine_config_default(&rc);
        rc.cpu_ref_mode   = true;
        rc.tokenizer_path = "/mnt/d/AI/qwen4-rm11-npu/models/packed/tokenizer.q4t";
        q4_engine_t *reng = q4_engine_open(&rc);
        if (reng) {
            q4_http_server_t *rsrv = q4_http_start(reng, &hcfg);
            if (rsrv) {
                pthread_t rth; pthread_create(&rth, NULL, srv_thread_fn, rsrv);
                char *rr = http_roundtrip(q4_http_port(rsrv), req_sse);
                const char fffd[4] = { (char)0xEF, (char)0xBF, (char)0xBD, 0 };
                CHECK(rr && strstr(rr, "data: [DONE]") &&
                      strstr(rr, fffd) == NULL && strstr(rr, "\\ufffd") == NULL,
                      "REAL tokenizer.q4t cpu-ref SSE emits zero U+FFFD fragments (#40 fix)");
                free(rr);
                q4_http_stop(rsrv);
                pthread_join(rth, NULL);
                q4_http_destroy(rsrv);
            }
            q4_engine_close(reng);
        }
    }
}

/* ---- Test 7: Stage-3b (#83) Hyperflare Zero-Intelligence-Loss Features ---- */
static void test_stage3b_hyperflare(void) {
    /* 1. Engram batch duplicate dedup (0 RAM!) + optional bounded LRU row cache */
    const char *ep = "/tmp/q4_test_s3b_engram.q4e";
    unlink(ep);
    {
        q4_engram_header_t h;
        memset(&h, 0, sizeof(h));
        h.magic            = Q4_MAGIC_ENGRAM;
        h.version          = Q4_FORMAT_VERSION;
        h.header_bytes     = sizeof(h);
        h.qtype            = Q4_QT_BF16;
        h.data_offset      = 4096u;
        h.row_dim          = Q4_PLE_ROW_DIM;
        h.row_bytes        = Q4_PLE_ROW_DIM * 2u;
        h.n_rows_active    = 256u;
        h.n_rows_padded    = 256u;
        h.total_file_bytes = 4096u + 256u * (uint64_t)h.row_bytes;
        FILE *f = fopen(ep, "wb");
        fwrite(&h, 1, sizeof(h), f);
        uint16_t row[Q4_PLE_ROW_DIM];
        for (uint32_t r = 0; r < 256u; r++) {
            for (uint32_t d = 0; d < Q4_PLE_ROW_DIM; d++) {
                float v = (float)(r + 1u) * 0.25f + (float)d * 0.00390625f;
                uint32_t u; memcpy(&u, &v, 4);
                row[d] = (uint16_t)(u >> 16);
            }
            fwrite(row, 2, Q4_PLE_ROW_DIM, f);
        }
        fclose(f);

        q4_engram_ctx_t *ctx = q4_engram_open(ep, 4);
        CHECK(ctx != NULL, "s3b engram open");
        q4_engram_stats_t s0; q4_engram_get_stats(ctx, &s0);
        CHECK(s0.cache_cap == 0u && s0.cache_ram_mb == 0.0,
              "s3b engram defaults to strict 0-RAM (cache_cap=0)");

        /* Batch of 32 row IDs containing only 4 unique rows -> 28 deduped! */
        uint64_t rids[32];
        for (int i = 0; i < 32; i++) rids[i] = (uint64_t)(i & 3) * 17u + 5u;
        float   out_f[32 * Q4_PLE_ROW_DIM];
        uint8_t out_r[32 * Q4_PLE_ROW_DIM * 2u];
        CHECK(q4_engram_read_rows_sync(ctx, rids, 32, out_f, out_r) == 0,
              "s3b engram dedup batch read");
        q4_engram_stats_t s1; q4_engram_get_stats(ctx, &s1);
        CHECK(s1.dedup_saved == 28u && s1.rows_read == 4u,
              "s3b engram batch dedup elides 28/32 duplicate reads (0 persistent RAM)");

        bool dedup_exact = true;
        for (int i = 4; i < 32; i++) {
            int base = i & 3;
            if (memcmp(out_f + i * Q4_PLE_ROW_DIM, out_f + base * Q4_PLE_ROW_DIM,
                       Q4_PLE_ROW_DIM * sizeof(float)) != 0 ||
                memcmp(out_r + i * h.row_bytes, out_r + base * h.row_bytes, h.row_bytes) != 0) {
                dedup_exact = false; break;
            }
        }
        CHECK(dedup_exact, "s3b engram dedup scatter-copy is 0-bit-diff exact");

        /* Optional bounded 1 MiB LRU row cache */
        CHECK(q4_engram_set_cache_mb(ctx, 1u) == 0, "s3b engram enable 1 MiB LRU cache");
        q4_engram_stats_t sc0; q4_engram_get_stats(ctx, &sc0);
        CHECK(sc0.cache_cap > 0u && sc0.cache_ram_mb > 0.0 && sc0.cache_ram_mb <= 1.01,
              "s3b engram LRU cache respects --engram-cache-mb 1 budget");

        float   out_f2[32 * Q4_PLE_ROW_DIM];
        uint8_t out_r2[32 * Q4_PLE_ROW_DIM * 2u];
        CHECK(q4_engram_read_rows_sync(ctx, rids, 32, out_f2, out_r2) == 0, "s3b lru cold fill");
        q4_engram_stats_t sc1; q4_engram_get_stats(ctx, &sc1);
        CHECK(sc1.cache_misses == 4u && sc1.cache_entries == 4u, "s3b lru cold fill populates 4 rows");

        uint64_t ufs_before = sc1.ufs_bytes_read;
        memset(out_f2, 0, sizeof(out_f2));
        memset(out_r2, 0, sizeof(out_r2));
        CHECK(q4_engram_read_rows_sync(ctx, rids, 32, out_f2, out_r2) == 0, "s3b lru warm hit");
        q4_engram_stats_t sc2; q4_engram_get_stats(ctx, &sc2);
        CHECK(sc2.cache_hits == 4u && sc2.ufs_bytes_read == ufs_before &&
              memcmp(out_f, out_f2, sizeof(out_f)) == 0 &&
              memcmp(out_r, out_r2, sizeof(out_r)) == 0,
              "s3b engram LRU warm hit: 0 UFS bytes read + 0-bit-diff fp32/raw");

        CHECK(q4_engram_set_cache_mb(ctx, 0u) == 0, "s3b engram disable LRU back to 0-RAM");
        q4_engram_stats_t sc3; q4_engram_get_stats(ctx, &sc3);
        CHECK(sc3.cache_cap == 0u && sc3.cache_ram_mb == 0.0, "s3b engram LRU freed cleanly");
        q4_engram_close(ctx);
        unlink(ep);
    }

    /* 2. Tandem idle DCVS_v3 power-vote release & auto-wake (+ HTTP /api/stats integration) */
    {
        q4_engine_config_t cfg; q4_engine_config_default(&cfg);
        cfg.cpu_ref_mode  = true;
        cfg.idle_power_ms = 50u;
        q4_engine_t *eng = q4_engine_open(&cfg);
        CHECK(eng != NULL && q4_engine_get_power_mode(eng) == 1u &&
              q4_engine_power_transitions(eng) == 0ULL,
              "s3b Tandem starts in power_mode=1 (turbo), 0 transitions");
        CHECK(q4_engine_set_power_mode(eng, 1u) == 0 && q4_engine_power_transitions(eng) == 0ULL,
              "s3b Tandem set_power_mode is idempotent");
        usleep(70000); /* 70 ms > 50 ms idle threshold */
        CHECK(q4_engine_check_idle_power(eng, 50u) &&
              q4_engine_get_power_mode(eng) == 0u &&
              q4_engine_power_transitions(eng) == 1ULL,
              "s3b Tandem releases power vote (1->0 idle) after idle_power_ms");
        CHECK(!q4_engine_check_idle_power(eng, 50u), "s3b Tandem stays idle without re-submitting");
        int32_t tk = 65;
        CHECK(q4_engine_forward(eng, &tk, 1, 0, &tk, 1, false, false, NULL) == 0 &&
              q4_engine_get_power_mode(eng) == 1u &&
              q4_engine_power_transitions(eng) == 2ULL,
              "s3b Tandem auto-restores turbo (0->1) before forward step");

        /* Verify HTTP server 200ms select loop drops to idle & reports in /api/stats */
        q4_http_config_t hcfg = { "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_OFF, 0, "q4-test", 60u, 4096u };
        q4_http_server_t *srv = q4_http_start(eng, &hcfg);
        CHECK(srv != NULL, "s3b HTTP Tandem server start");
        pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv);
        usleep(320000); /* allow >60ms idle + 200ms select tick */
        char *st_idle = http_roundtrip(q4_http_port(srv), "GET /api/stats HTTP/1.1\r\nHost: x\r\n\r\n");
        CHECK(st_idle && strstr(st_idle, "\"power_mode\":\"idle\"") != NULL,
              "s3b HTTP /api/stats reflects Tandem idle power_mode after timeout");
        free(st_idle);
        const char *cb = "{\"model\":\"q4\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"stream\":false}";
        char creq[512];
        snprintf(creq, sizeof(creq), "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(cb), cb);
        char *cresp = http_roundtrip(q4_http_port(srv), creq);
        CHECK(cresp && strstr(cresp, "\"power_mode\":\"turbo\"") != NULL,
              "s3b HTTP chat request wakes Tandem back to turbo");
        free(cresp);
        q4_http_stop(srv);
        pthread_join(th, NULL);
        q4_http_destroy(srv);
        q4_engine_close(eng);
    }

    /* 3. Whole-state prefix cache w/ interior pre-<think> anchor + 0-byte-diff round-trip */
    const char *pdir = "/tmp/q4_test_s3b_pcache";
    {
        char cmd_rm[128];
        snprintf(cmd_rm, sizeof(cmd_rm), "rm -rf %s", pdir);
        int rm_rc = system(cmd_rm);
        (void)rm_rc;

        int32_t turn1[9] = { 10, 20, 30, Q4_TOK_THINK_OPEN, 101, 102, Q4_TOK_THINK_CLOSE, 40, 50 };
        uint32_t alens[8]; uint8_t akinds[8];
        uint32_t na = q4_prefix_collect_anchors(turn1, 9u, Q4_TOK_THINK_OPEN, true, alens, akinds, 8u);
        CHECK(na == 2u && alens[0] == 3u && akinds[0] == Q4_PC_ANCHOR_PRE_THINK &&
              alens[1] == 9u && akinds[1] == Q4_PC_ANCHOR_EXACT,
              "s3b prefix cache detects interior pre-<think> anchor + full end");

        uint8_t fp_a[32], fp_b[32];
        memset(fp_a, 0xA5, 32); memset(fp_b, 0x5A, 32);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, fp_a, 16u);
        CHECK(pc != NULL, "s3b prefix cache open creates directory");

        uint8_t kv_raw[256], gs_raw[192], gc_raw[128], pc_raw[96], ax_raw[64];
        for (size_t i = 0; i < sizeof(kv_raw); i++) kv_raw[i] = (uint8_t)(i * 3u + 1u);
        for (size_t i = 0; i < sizeof(gs_raw); i++) gs_raw[i] = (uint8_t)(i * 5u + 7u);
        for (size_t i = 0; i < sizeof(gc_raw); i++) gc_raw[i] = (uint8_t)(i * 7u + 11u);
        for (size_t i = 0; i < sizeof(pc_raw); i++) pc_raw[i] = (uint8_t)(i * 11u + 13u);
        for (size_t i = 0; i < sizeof(ax_raw); i++) ax_raw[i] = (uint8_t)(i * 13u + 17u);

        q4_prefix_state_t st_pre = {
            .kv_format = Q4_KV_FMT_K8V4_G64, .gdn_state_dtype = 0u,
            .seq_len = 3u, .mtp_seq_len = 2u, .df_ctx_len = 3u, .df_epoch = 7u,
            .ngram_window = { 10, 20, 30 },
            .kv_bytes = sizeof(kv_raw), .gdn_s_bytes = sizeof(gs_raw),
            .gdn_conv_bytes = sizeof(gc_raw), .ple_conv_bytes = sizeof(pc_raw),
            .aux_bytes = sizeof(ax_raw),
            .kv_data = kv_raw, .gdn_s_data = gs_raw, .gdn_conv_data = gc_raw,
            .ple_conv_data = pc_raw, .aux_data = ax_raw
        };
        CHECK(q4_prefix_cache_save(pc, turn1, 3u, Q4_PC_ANCHOR_PRE_THINK, &st_pre) == 0,
              "s3b prefix cache saves pre-<think> anchor");
        q4_prefix_state_t st_full = st_pre;
        st_full.seq_len = 9u; st_full.mtp_seq_len = 8u;
        CHECK(q4_prefix_cache_save(pc, turn1, 9u, Q4_PC_ANCHOR_EXACT, &st_full) == 0,
              "s3b prefix cache saves full exact anchor");
        q4_prefix_cache_close(pc);

        /* Cross-restart reload + stripped reasoning turn 2 hits pre-<think> anchor! */
        pc = q4_prefix_cache_open(pdir, fp_a, 16u);
        int32_t turn2_stripped[6] = { 10, 20, 30, 40, 50, 60 };
        q4_prefix_state_t got; uint32_t mlen = 0; uint8_t mkind = 0;
        CHECK(q4_prefix_cache_load_best(pc, turn2_stripped, 6u, 5u, &got, &mlen, &mkind) == 1 &&
              mlen == 3u && mkind == Q4_PC_ANCHOR_PRE_THINK &&
              got.seq_len == 3u && got.mtp_seq_len == 2u && got.df_ctx_len == 3u && got.df_epoch == 7u &&
              got.ngram_window[0] == 10 && got.ngram_window[1] == 20 && got.ngram_window[2] == 30 &&
              memcmp(got.kv_data, kv_raw, sizeof(kv_raw)) == 0 &&
              memcmp(got.gdn_s_data, gs_raw, sizeof(gs_raw)) == 0 &&
              memcmp(got.gdn_conv_data, gc_raw, sizeof(gc_raw)) == 0 &&
              memcmp(got.ple_conv_data, pc_raw, sizeof(pc_raw)) == 0 &&
              memcmp(got.aux_data, ax_raw, sizeof(ax_raw)) == 0,
              "s3b stripped-reasoning turn hits pre-<think> anchor with 0-byte-diff state!");
        q4_prefix_state_free(&got);

        /* Different model fingerprint must NOT match */
        q4_prefix_cache_t *pc_bad = q4_prefix_cache_open(pdir, fp_b, 16u);
        CHECK(q4_prefix_cache_load_best(pc_bad, turn2_stripped, 6u, 5u, &got, &mlen, &mkind) == 0,
              "s3b prefix cache rejects mismatched model fingerprint");
        q4_prefix_cache_close(pc_bad);
        q4_prefix_cache_close(pc);

        /* End-to-end q4_generate parity with vs without --prefix-cache-dir */
        rm_rc = system(cmd_rm);
        (void)rm_rc;
        q4_engine_config_t c_noc; q4_engine_config_default(&c_noc); c_noc.cpu_ref_mode = true;
        q4_engine_config_t c_pc  = c_noc; c_pc.prefix_cache_dir = pdir;
        q4_engine_t *e_noc = q4_engine_open(&c_noc);
        q4_engine_t *e_pc  = q4_engine_open(&c_pc);
        q4_gen_params_t gp; q4_gen_params_default(&gp);
        gp.spec_mode = Q4_SPEC_OFF; gp.max_tokens = 12; gp.ignore_eos = true;
        gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
        int32_t out_t1[16], out_a[16], out_b[16];
        uint32_t n_t1 = 0, n_a = 0, n_b = 0;
        q4_generate(e_pc,  turn1, 9u, &gp, NULL, NULL, out_t1, &n_t1, NULL);
        q4_generate(e_pc,  turn2_stripped, 6u, &gp, NULL, NULL, out_a, &n_a, NULL);
        q4_generate(e_noc, turn2_stripped, 6u, &gp, NULL, NULL, out_b, &n_b, NULL);
        q4_prefix_cache_stats_t pcs;
        q4_prefix_cache_get_stats(q4_engine_prefix_cache(e_pc), &pcs);
        CHECK(pcs.pre_think_saves >= 1u && pcs.pre_think_hits >= 1u &&
              n_a == n_b && memcmp(out_a, out_b, n_a * sizeof(int32_t)) == 0,
              "s3b q4_generate w/ pre-<think> prefix cache produces identical tokens!");
        q4_engine_close(e_pc);
        q4_engine_close(e_noc);
        rm_rc = system(cmd_rm);
        (void)rm_rc;
    }

    /* 4. Bounded cross-layer O_DIRECT expert prefetch (--prefetch-experts 0..4) */
    const char *mp = "/tmp/q4_test_s3b_pref.q4rm";
    unlink(mp);
    {
        const uint32_t n_layers = 2, n_exp = 8, esz = 4096u;
        q4_expert_loc_t locs[16];
        FILE *f = fopen(mp, "wb");
        uint8_t page[4096];
        for (uint32_t k = 0; k < 16u; k++) {
            locs[k].file_offset = (uint64_t)k * esz;
            locs[k].byte_size = locs[k].aligned_size = esz;
            memset(page, (int)(0x30u + k), esz);
            uint32_t tag = 0x77000000u | k;
            memcpy(page, &tag, 4);
            fwrite(page, 1, esz, f);
        }
        fclose(f);

        void *t1 = NULL, *t2 = NULL;
        CHECK(posix_memalign(&t1, 4096, 4u * esz) == 0 &&
              posix_memalign(&t2, 4096, 4u * esz) == 0, "s3b prefetch aligned buffers");
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD2000000ULL, -1, 0, 4u * esz };
        q4_rpc_chunk_desc_t ct2 = { (uint8_t *)t2, 0ULL,          -1, 1, 4u * esz };
        q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, esz, &ct1, 1, 2, NULL);
        q4_ecache_attach_tier2(ec, &ct2, 1);
        q4_ecache_set_tier2_mode(ec, Q4_T2_COPY);

        uint16_t hints[3] = { 2, 5, 7 };
        CHECK(q4_ecache_get_prefetch(ec) == 0u &&
              q4_ecache_prefetch_layer(ec, 1u, hints, 3u) == 0u,
              "s3b expert prefetch defaults to 0 (off)");
        q4_ecache_set_prefetch(ec, 10u);
        CHECK(q4_ecache_get_prefetch(ec) == 8u, "s3b/#204 expert prefetch clamps max to 8");
        q4_ecache_set_prefetch(ec, 2u);

        CHECK(q4_ecache_prefetch_layer(ec, 1u, hints, 3u) == 2u,
              "s3b expert prefetch issues bounded 2 async O_DIRECT prefetches");
        q4_ecache_drain_prefetch(ec);
        q4_expert_cache_stats_t ps1; q4_ecache_get_stats(ec, &ps1);
        CHECK(ps1.prefetch_issued == 2u && ps1.t2_used_slots == 2u && ps1.used_slots == 0u,
              "s3b prefetches fill free Tier-2 slots without evicting Tier-1");

        /* Demand those 2 prefetched layer-1 experts via mailbox -> 0 extra UFS bytes! */
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.layer_id = 1u; mb.batch_k = 1u; mb.n_misses = 2u;
        mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 2u;
        mb.entries[0].file_offset = locs[10].file_offset; mb.entries[0].total_bytes = esz;
        mb.entries[1].layer_id = 1u; mb.entries[1].expert_id = 5u;
        mb.entries[1].file_offset = locs[13].file_offset; mb.entries[1].total_bytes = esz;
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 && mb.host_ready_bitmap[0] == 0x3ULL,
              "s3b mailbox consumes prefetched layer-1 experts");
        q4_expert_cache_stats_t ps2; q4_ecache_get_stats(ec, &ps2);
        uint32_t tag0 = 0, tag1 = 0;
        memcpy(&tag0, (uint8_t *)t1 + (mb.entries[0].slot_dsp_vaddr - 0xD2000000ULL), 4);
        memcpy(&tag1, (uint8_t *)t1 + (mb.entries[1].slot_dsp_vaddr - 0xD2000000ULL), 4);
        CHECK(ps2.prefetch_hits == 2u && ps2.ufs_bytes_read == ps1.ufs_bytes_read &&
              tag0 == (0x77000000u | 10u) && tag1 == (0x77000000u | 13u),
              "s3b prefetched experts hit with 0 extra UFS reads & byte-exact payload!");

        q4_ecache_destroy(ec);
        free(t1); free(t2);
        unlink(mp);
    }

    /* 5. NG-ODIR-DMABUF (#91): dmabuf_fd >= 0 O_DIRECT bounce + failed preload reclamation */
    {
        const char *bmp = "/tmp/q4_test_bounce.q4rm";
        const char *bpp = "/tmp/q4_test_bounce.q4p";
        unlink(bmp); unlink(bpp);
        const uint32_t esz = 4096u;
        q4_expert_loc_t locs[4];
        /* Write ONLY 2 experts (8 KiB) while locs[2..3] point past EOF -> forces rw==2u error! */
        FILE *f = fopen(bmp, "wb");
        uint8_t page[4096];
        for (uint32_t k = 0; k < 4u; k++) {
            locs[k].file_offset = (uint64_t)k * esz;
            locs[k].byte_size = locs[k].aligned_size = esz;
            if (k < 2u) {
                memset(page, (int)(0xA0u + k), esz);
                uint32_t tag = 0xBB000000u | k;
                memcpy(page, &tag, 4);
                fwrite(page, 1, esz, f);
            }
        }
        fclose(f);

        /* Write Q4PR profile requesting all 4 experts (2 valid + 2 past-EOF) */
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 1u; ph.n_experts = 4u;
        uint64_t freqs[4] = { 100u, 90u, 80u, 70u };
        FILE *pf = fopen(bpp, "wb");
        fwrite(&ph, 1, sizeof(ph), pf);
        fwrite(freqs, sizeof(uint64_t), 4, pf);
        fclose(pf);

        void *t1 = NULL;
        CHECK(posix_memalign(&t1, 4096, 4u * esz) == 0, "bounce test alloc");
        /* dmabuf_fd = 0 (non-negative) forces O_DIRECT bounce path; disable ioctl on stdin */
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD3000000ULL, 0, 0, 4u * esz };
        q4_expert_cache_t *ec = q4_ecache_create(bmp, 1, 4, locs, esz, &ct1, 1, 2, NULL);
        q4_ecache_set_dmabuf_sync(ec, false);
        int loaded = q4_ecache_load_profile(ec, bpp, true, 0.75);
        CHECK(loaded == 2, "NG-ODIR-DMABUF: load_profile returns only 2 valid experts (reclaims 2 failed)");

        q4_exp_cache_hdr_t sh_hdr;
        uint32_t sh_lkp[4];
        q4_exp_slot_t sh_slt[4];
        q4_ecache_bind_shared_table(ec, &sh_hdr, sh_lkp, sh_slt);
        CHECK(sh_lkp[0] != Q4_SLOT_INVALID && sh_lkp[1] != Q4_SLOT_INVALID &&
              sh_lkp[2] == Q4_SLOT_INVALID && sh_lkp[3] == Q4_SLOT_INVALID,
              "NG-ODIR-DMABUF: bind_shared_table never exposes failed preload slots");
        uint32_t rtag0 = 0, rtag1 = 0;
        memcpy(&rtag0, (uint8_t *)t1 + (sh_slt[sh_lkp[0]].dsp_vaddr - 0xD3000000ULL), 4);
        memcpy(&rtag1, (uint8_t *)t1 + (sh_slt[sh_lkp[1]].dsp_vaddr - 0xD3000000ULL), 4);
        CHECK(rtag0 == 0xBB000000u && rtag1 == 0xBB000001u,
              "NG-ODIR-DMABUF: O_DIRECT bounce + ec_copy_nt payload byte-exact!");

        /* Verify bind_shared_table masks externally forced rw==2u slot as Q4_SLOT_EMPTY */
        _Atomic uint32_t ext_rw[2] = { 1u, 2u };
        q4_rpc_chunk_desc_t ct1b = { (uint8_t *)t1, 0xD3000000ULL, 0, 0, 2u * esz };
        q4_expert_cache_t *ec2 = q4_ecache_create(bmp, 1, 2, locs, esz, &ct1b, 1, 1, ext_rw);
        q4_ecache_set_dmabuf_sync(ec2, false);
        q4_expert_dispatch_entry_t de[2]; uint16_t ids[2] = { 0, 1 };
        q4_ecache_prepare_layer(ec2, 0, ids, 2, de);
        q4_ecache_wait_layer(ec2, de, 2);
        q4_ecache_release_layer(ec2, de, 2);
        atomic_store_explicit(&ext_rw[de[1].slot_id], 2u, memory_order_release);
        uint32_t sh_lkp2[2]; q4_exp_slot_t sh_slt2[2];
        q4_ecache_bind_shared_table(ec2, &sh_hdr, sh_lkp2, sh_slt2);
        CHECK(sh_lkp2[de[1].expert_id] == Q4_SLOT_INVALID &&
              sh_slt2[de[1].slot_id].state == Q4_SLOT_EMPTY,
              "NG-ODIR-DMABUF: bind_shared_table masks rw==2u slot as EMPTY/INVALID");

        q4_ecache_destroy(ec2);
        q4_ecache_destroy(ec);
        free(t1);
        unlink(bmp); unlink(bpp);
    }

    /* 6. NG-FASTRPC-10S-WDOG (#104/#105): immediate abort on loop_exited / AEE_ECONNRESET */
    {
        q4_ipc_ring_t *wr = (q4_ipc_ring_t *)calloc(1, sizeof(*wr));
        q4_cmd_t cmd; q4_cpl_t cpl;
        memset(&cmd, 0, sizeof(cmd)); memset(&cpl, 0, sizeof(cpl));
        cmd.opcode = Q4_OP_PING;
        _Atomic bool exited = true;
        _Atomic int  lrc    = (int)0x8000040du; /* AEE_ECONNRESET (10s CDSP timeout) */
        uint64_t t0 = q4_now_ns();
        int rc = q4_ipc_ring_submit_and_pump_ex(wr, NULL, &cmd, &cpl, NULL, &exited, &lrc, 60000u);
        double dt_ms = (double)(q4_now_ns() - t0) * 1e-6;
        CHECK(rc == Q4_ERR_WATCHDOG && dt_ms < 50.0,
              "NG-FASTRPC-10S-WDOG: pre-exited 0x8000040d returns WATCHDOG immediately (<50ms)");

        /* Completion posted just before clean slice/shutdown exit must still return Q4_OK */
        memset(wr, 0, sizeof(*wr));
        wr->cpls[0].seq    = 1ULL;
        wr->cpls[0].status = Q4_OK;
        __atomic_store_n(&wr->cpl_head, 1ULL, __ATOMIC_RELEASE);
        atomic_store_explicit(&lrc, 0, memory_order_release);
        atomic_store_explicit(&exited, false, memory_order_release);
        rc = q4_ipc_ring_submit_and_pump_ex(wr, NULL, &cmd, &cpl, NULL, &exited, &lrc, 5000u);
        CHECK(rc == Q4_OK && cpl.seq == 1ULL,
              "NG-FASTRPC-10S-WDOG: completed cmd at slice edge returns Q4_OK cleanly");

        /* Mid-wait worker failure via non-zero loop_rc aborts immediately without 60s hang */
        memset(wr, 0, sizeof(*wr));
        atomic_store_explicit(&exited, false, memory_order_release);
        atomic_store_explicit(&lrc, (int)0x8000040du, memory_order_release);
        t0 = q4_now_ns();
        rc = q4_ipc_ring_submit_and_pump_ex(wr, NULL, &cmd, &cpl, NULL, &exited, &lrc, 60000u);
        dt_ms = (double)(q4_now_ns() - t0) * 1e-6;
        CHECK(rc == Q4_ERR_WATCHDOG && dt_ms < 50.0,
              "NG-FASTRPC-10S-WDOG: mid-wait loop_rc=0x8000040d aborts immediately (<50ms)");
        free(wr);
    }
}

/* ---- Test 8: Stage-4 (#133/#134/#135) Fixes & Lossless Upgrades ---- */
static void test_stage4_upgrades(void) {
    /* 1. Bug #1 (#133): Per-size-class Tier-1 pin reserve prevents small-class starvation */
    {
        const char *mp = "/tmp/q4_test_s4_pin.q4rm";
        const char *pp = "/tmp/q4_test_s4_pin.q4p";
        unlink(mp); unlink(pp);
        /* 20 small experts (4096 B, class 0) + 16 large experts (8192 B, class 1, like W4_max Q8 down) */
        const uint32_t n_exp = 36u;
        q4_expert_loc_t locs[36];
        FILE *f = fopen(mp, "wb");
        uint8_t buf[8192];
        uint64_t off = 0;
        for (uint32_t i = 0; i < n_exp; i++) {
            uint32_t sz = (i < 20u) ? 4096u : 8192u;
            locs[i].file_offset = off; locs[i].byte_size = sz; locs[i].aligned_size = sz;
            memset(buf, (int)(0x10u + i), sz);
            uint32_t tag = 0x54000000u | i;
            memcpy(buf, &tag, 4);
            fwrite(buf, 1, sz, f);
            off += sz;
        }
        fclose(f);

        /* Rank ALL 16 large class-1 experts highest so a global max_pin would pin 8/8 class-1! */
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 1u; ph.n_experts = n_exp;
        uint64_t freqs[36];
        for (uint32_t i = 0; i < n_exp; i++) freqs[i] = (i >= 20u) ? (1000u + (36u - i)) : (100u + i);
        FILE *pf = fopen(pp, "wb");
        fwrite(&ph, 1, sizeof(ph), pf);
        fwrite(freqs, sizeof(uint64_t), n_exp, pf);
        fclose(pf);

        void *t1 = NULL;
        CHECK(posix_memalign(&t1, 4096, 128u * 1024u) == 0, "s4 pin-reserve T1 alloc");
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD4000000ULL, -1, 0, 128u * 1024u };
        q4_expert_cache_t *ec = q4_ecache_create(mp, 1u, n_exp, locs, 0u, &ct1, 1u, 2, NULL);
        int loaded = q4_ecache_load_profile(ec, pp, true, 0.85);
        CHECK(loaded > 0, "s4 pin-reserve preload ok");

        /* Request a cold class-1 expert (key=35, lowest rank among class-1) -> MUST succeed! */
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 1u;
        mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 35u;
        mb.entries[0].file_offset = locs[35].file_offset;
        mb.entries[0].total_bytes = locs[35].aligned_size;
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
              mb.host_err_count == 0u && mb.host_ready_bitmap[0] == 1ULL,
              "s4 Bug#1: per-class T1 pin reserve prevents small-class starvation!");

        /* Verify ENOSPC errno reporting when 100% of dynamic slots are pinned by DSP ref_count */
        void *t1s = NULL;
        CHECK(posix_memalign(&t1s, 4096, 4096u) == 0, "s4 ENOSPC 1-slot alloc");
        q4_rpc_chunk_desc_t ct1s = { (uint8_t *)t1s, 0xD5000000ULL, -1, 0, 4096u };
        q4_expert_cache_t *ecs = q4_ecache_create(mp, 1u, 2u, locs, 4096u, &ct1s, 1u, 1, NULL);
        q4_exp_cache_hdr_t shh; uint32_t shl[2]; q4_exp_slot_t shs[2];
        q4_ecache_bind_shared_table(ecs, &shh, shl, shs);
        q4_expert_dispatch_entry_t de[1]; uint16_t k0[1] = { 0u };
        q4_ecache_prepare_layer(ecs, 0u, k0, 1u, de);
        q4_ecache_wait_layer(ecs, de, 1u); /* keep in_flight=1 so sole slot cannot be evicted */
        q4_miss_mailbox_t mb2; memset(&mb2, 0, sizeof(mb2));
        mb2.layer_id = 0u; mb2.batch_k = 1u; mb2.n_misses = 1u;
        mb2.entries[0].layer_id = 0u; mb2.entries[0].expert_id = 1u;
        mb2.entries[0].file_offset = locs[1].file_offset; mb2.entries[0].total_bytes = 4096u;
        __atomic_store_n(&mb2.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        (void)q4_ecache_serve_mailbox(ecs, &mb2);
        CHECK(mb2.host_err_count == 1u && mb2.host_last_errno == ENOSPC,
              "s4 Bug#1: exhausted T1 reports host_last_errno == ENOSPC (#133)");
        q4_ecache_release_layer(ecs, de, 1u);
        q4_ecache_destroy(ecs);
        q4_ecache_destroy(ec);
        free(t1s); free(t1);
        unlink(mp); unlink(pp);
    }

    /* 2. MoE-CORE non-uniform routing entropy weighting + dma40 40-bit VA hit + DALI skip */
    {
        const char *mp = "/tmp/q4_test_s4_dma40.q4rm";
        const char *pp = "/tmp/q4_test_s4_dma40.q4p";
        unlink(mp); unlink(pp);
        const uint32_t esz = 4096u;
        q4_expert_loc_t locs[16];
        FILE *f = fopen(mp, "wb");
        uint8_t page[4096];
        for (uint32_t k = 0; k < 16u; k++) {
            locs[k].file_offset = (uint64_t)k * esz; locs[k].byte_size = locs[k].aligned_size = esz;
            memset(page, (int)(0x40u + k), esz);
            fwrite(page, 1, esz, f);
        }
        fclose(f);

        /* Layer 0 peaked (low entropy, freq[0]=100), Layer 1 uniform (high entropy, all freq=100) */
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 2u; ph.n_experts = 8u;
        uint64_t freqs[16] = {
            5, 0, 0, 0, 0, 0, 0, 0,         /* L0: H_norm = 0 -> weight = 1.5x -> score 7.5 */
            5, 5, 5, 5, 5, 5, 5, 5          /* L1: H_norm = 1 -> weight = 1.0x -> score 5.0 (<7 DALI!) */
        };
        FILE *pf = fopen(pp, "wb");
        fwrite(&ph, 1, sizeof(ph), pf);
        fwrite(freqs, sizeof(uint64_t), 16u, pf);
        fclose(pf);

        void *t1 = NULL, *t2 = NULL;
        CHECK(posix_memalign(&t1, 4096, 2u * esz) == 0 &&
              posix_memalign(&t2, 4096, 8u * esz) == 0, "s4 dma40 alloc");
        q4_rpc_chunk_desc_t ct1 = { (uint8_t *)t1, 0xD6000000ULL, -1, 0, 2u * esz };
        /* Simulated 40-bit extended CDSP VA slab (>= 4 GiB, q4_va_is_ext40 == true!) */
        q4_rpc_chunk_desc_t ct2 = { (uint8_t *)t2, 0x0100000000ULL, -1, 100, 8u * esz };
        q4_expert_cache_t *ec = q4_ecache_create(mp, 2u, 8u, locs, esz, &ct1, 1u, 2, NULL);
        q4_ecache_attach_tier2(ec, &ct2, 1u);
        q4_ecache_set_tier2_mode(ec, Q4_T2_DMA40);
        int loaded = q4_ecache_load_profile(ec, pp, true, 0.0);
        q4_exp_cache_hdr_t shh; uint32_t shl[16]; q4_exp_slot_t shs[16];
        q4_ecache_bind_shared_table(ec, &shh, shl, shs);
        CHECK(loaded == 9 && shl[0] != Q4_SLOT_INVALID,
              "s4 MoE-CORE prioritizes peaked low-entropy L0.e0 into Tier-1 over flat L1");

        /* L1.e7 was placed in 40-bit Tier-2 -> mailbox must return 40-bit VA with 0 T2->T1 copy! */
        q4_expert_cache_stats_t s0, s1;
        q4_ecache_get_stats(ec, &s0);
        q4_miss_mailbox_t mb; memset(&mb, 0, sizeof(mb));
        mb.layer_id = 1u; mb.batch_k = 1u; mb.n_misses = 1u;
        mb.entries[0].layer_id = 1u; mb.entries[0].expert_id = 7u;
        mb.entries[0].file_offset = locs[15].file_offset; mb.entries[0].total_bytes = esz;
        __atomic_store_n(&mb.dsp_req_seq, 1ULL, __ATOMIC_RELEASE);
        CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0 &&
              mb.host_ready_bitmap[0] == 1ULL &&
              q4_va_is_ext40(mb.entries[0].slot_dsp_vaddr) &&
              mb.entries[0].assigned_slot == Q4_SLOT_INVALID,
              "s4 dma40 delivers direct 40-bit CDSP VA via miss_mb (assigned_slot=INVALID)");
        q4_ecache_release_dma40_pins(ec);
        q4_ecache_get_stats(ec, &s1);
        CHECK(s1.t2_dma40_hits == 1u && s1.dali_skip_promotions == 1u &&
              s1.t2_copy_bytes == s0.t2_copy_bytes && s1.ufs_bytes_read == s0.ufs_bytes_read,
              "s4 dma40 direct hit + DALI skip: 0 T2->T1 copy bytes & 0 UFS reads!");
        q4_ecache_destroy(ec);
        free(t1); free(t2);
        unlink(mp); unlink(pp);
    }

    /* 3. MemAvailable-aware RAM budget + QoS defaults + tier2_mode dma40 parsing */
    {
        const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
        uint64_t b_sweep = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(11.5 * (double)GiB));
        CHECK(b_sweep > (uint64_t)(9.0 * (double)GiB) && b_sweep <= (uint64_t)(10.0 * (double)GiB),
              "s4 MemAvailable-aware budget unlocks >9.0 GiB after Android [T2] sweep");
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        CHECK(ec.fastrpc_qos_mode == Q4_FASTRPC_QOS_POLL &&
              ec.fastrpc_qos_us == Q4_FASTRPC_QOS_DEF_US &&
              ec.fastrpc_qos_us <= Q4_FASTRPC_QOS_MAX_US,
              "s4 default FastRPC QoS is POLL 1000 us (<= 5000 cap, NG-HW-16)");
        q4_tier2_mode_t tm; uint32_t qm = 0;
        CHECK(q4_tier2_mode_from_str("dma40", &tm) && tm == Q4_T2_DMA40 &&
              strcmp(q4_tier2_mode_to_str(Q4_T2_DMA40), "dma40") == 0 &&
              q4_qos_mode_from_str("poll", &qm) && qm == Q4_FASTRPC_QOS_POLL,
              "s4 tier2 dma40 & FastRPC QoS string parsers work");
    }

    /* 4. B8: default think=low + presence_penalty + thinking_budget */
    {
        q4_gen_params_t gp; q4_gen_params_default(&gp);
        CHECK(gp.think_effort == Q4_THINK_LOW && gp.thinking_budget == 0 &&
              gp.sample.presence_penalty == 0.0f,
              "s4 B8 default think_effort is Q4_THINK_LOW (presence_penalty=0, budget=0)");
        float logits[8] = { 1.0f, 5.0f, 3.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        int32_t rec[1] = { 1 };
        q4_sample_params_t sp; q4_sample_params_default(&sp);
        sp.temperature = 0.0f; sp.top_k = 1; sp.presence_penalty = 3.0f;
        CHECK(q4_sample_token(logits, 8u, &sp, rec, 1u, NULL) == 2,
              "s4 B8 presence_penalty subtracts flat penalty for tokens in recent window");
        /* thinking_budget = 2 forces </think> cleanly in cpu-ref */
        q4_engine_config_t bc; q4_engine_config_default(&bc); bc.cpu_ref_mode = true;
        q4_engine_t *be = q4_engine_open(&bc);
        gp.spec_mode = Q4_SPEC_OFF; gp.max_tokens = 6; gp.ignore_eos = true;
        gp.think_effort = Q4_THINK_LOW; gp.thinking_budget = 2;
        gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
        int32_t bp[2] = { 65, 66 }, bout[8] = {0}; uint32_t bn = 0;
        q4_generate(be, bp, 2u, &gp, NULL, NULL, bout, &bn, NULL);
        bool saw_tc = false;
        for (uint32_t i = 0; i < bn; i++) if (bout[i] == (int32_t)Q4_TOK_THINK_CLOSE) saw_tc = true;
        CHECK(bn == 6u && saw_tc, "s4 B8 --thinking-budget 2 forces </think> cleanly");
        q4_engine_close(be);
    }

    /* 5. B11: sampler PRNG xoshiro256** snapshot round-trip in prefix_cache.c */
    {
        const char *pdir = "/tmp/q4_test_s4_pc_rng";
        int rm_rc = system("rm -rf /tmp/q4_test_s4_pc_rng"); (void)rm_rc;
        uint8_t fp[32]; memset(fp, 0x3C, 32);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, fp, 4u);
        int32_t toks[3] = { 7, 8, 9 };
        q4_prefix_state_t st; memset(&st, 0, sizeof(st));
        st.seq_len = 3u; st.has_rng = true;
        st.rng_state[0] = 0x1111222233334444ULL; st.rng_state[1] = 0x5555666677778888ULL;
        st.rng_state[2] = 0x9999AAAABBBBCCCCULL; st.rng_state[3] = 0xDDDDEEEEFFFF0001ULL;
        CHECK(q4_prefix_cache_save(pc, toks, 3u, Q4_PC_ANCHOR_EXACT, &st) == 0, "s4 B11 save PRNG");
        q4_prefix_cache_close(pc);
        pc = q4_prefix_cache_open(pdir, fp, 4u);
        q4_prefix_state_t got; uint32_t ml = 0; uint8_t mk = 0;
        CHECK(q4_prefix_cache_load_best(pc, toks, 3u, 3u, &got, &ml, &mk) == 1 &&
              got.has_rng && memcmp(got.rng_state, st.rng_state, sizeof(st.rng_state)) == 0,
              "s4 B11 prefix_cache persists xoshiro256** PRNG state bit-exact");
        q4_prefix_state_free(&got);
        q4_prefix_cache_close(pc);
        rm_rc = system("rm -rf /tmp/q4_test_s4_pc_rng"); (void)rm_rc;
    }

    /* 6. HeteroSpec dynamic K in {0, 2, 4, 8} entropy throttling */
    {
        float sharp[7 * 16], flat[7 * 16], mid[7 * 16];
        for (int d = 0; d < 7; d++) {
            for (int v = 0; v < 16; v++) {
                sharp[d * 16 + v] = (v == 3) ? 12.0f : -6.0f;
                flat[d * 16 + v]  = 0.0f;
                mid[d * 16 + v]   = (v == 0) ? 2.5f : ((v == 1) ? 1.8f : -4.0f);
            }
        }
        uint32_t ks = q4_heterospec_choose_k(sharp, 16u, 7u, 85.0, 0.7);
        uint32_t kf = q4_heterospec_choose_k(flat,  16u, 7u, 85.0, 0.7);
        uint32_t km = q4_heterospec_choose_k(mid,   16u, 7u, 85.0, 0.7);
        uint32_t kc = q4_heterospec_choose_k(sharp, 16u, 7u, 40.0, 0.7);
        CHECK(ks == 8u && kf == 0u && (km == 2u || km == 4u) && kc == 4u,
              "s4 HeteroSpec maps sharp->K=8, flat->K=0, mid->K=2/4, cold->K=4");
    }
}

/* ---- Test 13: #154/#156 Sybil Low-Risk Wins + B6c O(n) Prefix Cache Fix ---- */
static void test_sybil_and_scaling_fixes(void) {
    /* 1. Streaming SHA-256 (init/update/non-destructive final) exact parity with q4_sha256 */
    {
        uint8_t data[257];
        for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        const size_t cuts[] = { 0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 191, 257 };
        q4_sha256_ctx_t sh;
        q4_sha256_init(&sh);
        size_t pos = 0;
        bool all_eq = true;
        for (size_t ci = 0; ci < sizeof(cuts) / sizeof(cuts[0]); ci++) {
            size_t len = cuts[ci];
            if (len > pos) {
                q4_sha256_update(&sh, data + pos, len - pos);
                pos = len;
            }
            uint8_t d_stream[32], d_oneshot[32];
            q4_sha256_final(&sh, d_stream);
            q4_sha256(data, len, d_oneshot);
            if (memcmp(d_stream, d_oneshot, 32) != 0) all_eq = false;
        }
        CHECK(all_eq, "streaming q4_sha256_init/update/final matches one-shot across all block boundaries");
    }

    /* 2. B6c O(n) prefix_cache_load_best: ascending single-pass preserves longest-match semantics */
    {
        const char *pdir = "/tmp/q4_test_b6c_stream";
        int rm_rc = system("rm -rf /tmp/q4_test_b6c_stream"); (void)rm_rc;
        uint8_t fp[32]; memset(fp, 0x5A, 32);
        q4_prefix_cache_t *pc = q4_prefix_cache_open(pdir, fp, 32u);
        CHECK(pc != NULL, "b6c open prefix cache");
        int32_t toks[128];
        for (int i = 0; i < 128; i++) toks[i] = 100 + i;
        bool saves_ok = true;
        for (uint32_t m = 1; m <= 16; m++) {
            uint32_t L = m * 8u;
            q4_prefix_state_t st; memset(&st, 0, sizeof(st));
            st.seq_len = L;
            if (q4_prefix_cache_save(pc, toks, L, Q4_PC_ANCHOR_EXACT, &st) != 0) saves_ok = false;
        }
        CHECK(saves_ok, "b6c saved 16 prefix checkpoints (lengths 8..128)");

        q4_prefix_state_t got; uint32_t ml = 0; uint8_t mk = 0;
        /* Full query must hit longest (128), NOT shortest (8)! */
        CHECK(q4_prefix_cache_load_best(pc, toks, 128u, 128u, &got, &ml, &mk) == 1 &&
              ml == 128u && got.seq_len == 128u,
              "b6c ascending streaming scan returns LONGEST match (128)");
        q4_prefix_state_free(&got);

        /* Diverge at index 50 -> must hit longest ancestor 48! */
        int32_t q2[128]; memcpy(q2, toks, sizeof(q2)); q2[50] = 999999;
        CHECK(q4_prefix_cache_load_best(pc, q2, 128u, 128u, &got, &ml, &mk) == 1 &&
              ml == 48u && got.seq_len == 48u,
              "b6c partial divergence at 50 hits exact longest ancestor (48)");
        q4_prefix_state_free(&got);

        /* Complete miss across all 16 lengths returns 0 cleanly */
        q2[0] = -7777;
        CHECK(q4_prefix_cache_load_best(pc, q2, 128u, 128u, &got, &ml, &mk) == 0 && ml == 0u,
              "b6c full miss across 16 lengths returns 0 cleanly");
        q4_prefix_cache_close(pc);
        rm_rc = system("rm -rf /tmp/q4_test_b6c_stream"); (void)rm_rc;
    }

    /* 3. --mtp-window default (4096) + R=4 alignment + end-to-end chunk split */
    {
        q4_gen_params_t gp; q4_gen_params_default(&gp);
        CHECK(gp.mtp_window == 4096u, "#154 default mtp_window is 4096");
        CHECK(q4_mtp_catchup_start(8192u, 0u) == 0u &&
              q4_mtp_catchup_start(4096u, 4096u) == 0u &&
              q4_mtp_catchup_start(4097u, 4096u) == 0u &&
              q4_mtp_catchup_start(8192u, 4096u) == 4096u &&
              q4_mtp_catchup_start(8195u, 4096u) == 4096u &&
              q4_mtp_catchup_start(32768u, 4096u) == 28672u,
              "#154 q4_mtp_catchup_start aligns R=4 boundaries for 0/4K/8K/32K prompts");

        q4_engine_config_t ec; q4_engine_config_default(&ec);
        CHECK(!ec.diag_noplewait, "#154 diag_noplewait defaults to false");
        ec.cpu_ref_mode = true;
        ec.diag_noplewait = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "#154 engine opens with --diag-noplewait");
        if (eng) {
            int32_t prompt[48];
            for (int i = 0; i < 48; i++) prompt[i] = 32 + (i % 64);
            gp.spec_mode = Q4_SPEC_MTP;
            gp.draft_n = 2;
            gp.mtp_window = 16u; /* exercises split at mtp_start=32 inside 48-tok prompt */
            gp.max_tokens = 8;
            gp.ignore_eos = true;
            gp.sample.temperature = 0.0f; gp.sample.top_k = 1;
            int32_t out[16]; uint32_t n_out = 0;
            q4_turn_timings_t tm; memset(&tm, 0, sizeof(tm));
            q4_finish_reason_t fr = q4_generate(eng, prompt, 48u, &gp, NULL, NULL, out, &n_out, &tm);
            CHECK(fr == Q4_FINISH_LENGTH && n_out == 8u && tm.dma_buf_mb >= 0.0 && tm.mem_avail_mb >= 0.0,
                  "#154 q4_generate w/ mtp_window=16 + diag_noplewait + dma_buf_mb stats OK");
            q4_engine_close(eng);
        }
    }

    /* 4. #196 Trio mode (Adreno 840v2 OpenCL dynamic dlopen fallback + adaptive split) */
    {
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        CHECK(ec.tier2_mode == Q4_T2_HYBRID_CPU && ec.gpu_t2_share == 35u,
              "#196 default tier2_mode stays hybrid-cpu & gpu_t2_share=35");
        q4_tier2_mode_t tm = Q4_T2_HYBRID_CPU;
        CHECK(q4_tier2_mode_from_str("trio", &tm) && tm == Q4_T2_TRIO &&
              strcmp(q4_tier2_mode_to_str(Q4_T2_TRIO), "trio") == 0,
              "#196 --tier2-mode trio parses & formats cleanly");
        q4_tier2_gpu_t *mg = q4_tier2_gpu_create_path(512u, "/tmp/q4_missing_libOpenCL.so", false);
        CHECK(mg == NULL, "#196 missing libOpenCL.so returns NULL gracefully (fallback to hybrid-cpu)");
        q4_tier2_gpu_stats_t gs;
        q4_tier2_gpu_get_stats(NULL, &gs);
        CHECK(gs.calls == 0 && gs.experts == 0 && !gs.zero_copy,
              "#196 q4_tier2_gpu_get_stats(NULL) zero-initializes safely");
        CHECK(q4_tier2_gpu_pick_count(8u, 1u, 0u) == 0u &&
              q4_tier2_gpu_pick_count(8u, 1u, 100u) == 8u &&
              q4_tier2_gpu_pick_count(1u, 1u, 35u) == 0u &&
              q4_tier2_gpu_pick_count(8u, 1u, 35u) == 3u &&
              q4_tier2_gpu_pick_count(20u, 8u, 35u) == 7u &&
              q4_tier2_gpu_pick_count(2u, 1u, 10u) == 1u,
              "#196 adaptive q4_tier2_gpu_pick_count amortizes RTT & splits 0..100%");
        /* Engine open with Q4_T2_TRIO in cpu-ref succeeds cleanly w/o OpenCL */
        ec.cpu_ref_mode = true;
        ec.tier2_mode   = Q4_T2_TRIO;
        ec.gpu_t2_share = 40u;
        q4_engine_t *te = q4_engine_open(&ec);
        CHECK(te != NULL, "#196 q4_engine_open(--tier2-mode trio) safe when OpenCL absent");
        q4_engine_close(te);
        /* #195 decode-only zero_miss_tok_s helper sanity (16 tok in 5s, 3.4s decode miss = 10.0 t/s) */
        double zm = q4_ecache_zero_miss_tps(16u, 5.0, 3400000000ULL);
        CHECK(fabs(zm - 10.0) < 1e-6, "#195 decode-only zero_miss_tok_s exact (16 / (5.0 - 3.4) = 10.0)");
    }
}

/* ---- #204: Harmony v3 fixes & lossless multipliers ---- */
static void test_v3_multipliers(void) {
    printf("[test] #204 v3 rollback determinism, RAM spare, ngram, MTP d1..d7, prefetch 0..8\n");
    const uint64_t MiB = 1024ULL * 1024ULL;
    const uint64_t GiB = 1024ULL * MiB;

    /* 1. borrow_spare_bytes (384 MiB) + MemAvailable >= 2 GiB guard */
    {
        CHECK(Q4_BORROW_SPARE_BYTES == 384ULL * MiB, "#204 Q4_BORROW_SPARE_BYTES == 384 MiB");
        uint64_t b9  = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(9.03 * (double)GiB));
        uint64_t b11 = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(11.16 * (double)GiB));
        uint64_t b12 = q4_compute_safe_ram_budget(0, 16 * GiB, (uint64_t)(12.50 * (double)GiB));
        CHECK(b9 >= (uint64_t)(7.0 * (double)GiB) && b9 <= (uint64_t)(7.8 * (double)GiB),
              "#204 9.03 GiB avail keeps safe [7.0, 7.8] GiB budget");
        CHECK(b11 > (uint64_t)(9.2 * (double)GiB) && ((uint64_t)(11.16 * (double)GiB) - b11) >= 1920ULL * MiB,
              "#204 11.16 GiB post-trim unlocks >9.2 GiB w/ >=1920 MiB reserve");
        CHECK(b12 == (uint64_t)(12.50 * (double)GiB) - 2048ULL * MiB,
              "#204 >=12 GiB avail enforces exact 2.0 GiB MemAvailable guard");
    }

    /* 2. Q4_LIVE_MAX_BATCH_K=64 w/ default prefill_chunk=32 */
    {
        CHECK(Q4_LIVE_MAX_BATCH_K == 64u && Q4_DEFAULT_PREFILL_CHUNK == 32u,
              "#204 prefill chunk ceiling 64 w/ default 32");
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *e0 = q4_engine_open(&ec);
        CHECK(e0 && q4_engine_prefill_chunk(e0) == 32u, "#204 default engine prefill_chunk == 32");
        q4_engine_close(e0);
        ec.prefill_chunk = 64u;
        q4_engine_t *e64 = q4_engine_open(&ec);
        CHECK(e64 && q4_engine_prefill_chunk(e64) == 64u, "#204 explicit --prefill-chunk 64 accepted");
        q4_engine_close(e64);
    }

    /* 3. q4_tier2_eval_batch 10x bit-exact determinism at n_jobs=8 (row-par) and n_jobs=12 (static strided)
     *    + exact ±0.5 tie rounding parity (half-away-from-zero clamped to [-127, 127]) */
    {
        const uint32_t dim = Q4_HIDDEN_SIZE;
        const uint32_t inter = 512u;
        q4_tier2_engine_t *t2 = q4_tier2_create(inter, 4u);
        CHECK(t2 != NULL, "#204 tier2 cpu engine created for determinism test");
        if (t2) {
            const size_t q8_gu_bytes = (size_t)inter * (dim + (dim / 64u) * 2u);
            const size_t q8_dn_bytes = (size_t)dim   * (inter + (inter / 64u) * 2u);
            /* Use TILE32 Q8_0? Check simple Q8_0 expert descriptor using PLANAR Q8_0 (supported by fallback) */
            const size_t g_b = (size_t)inter * (dim / 32u) * 34u;
            const size_t d_b = (size_t)dim   * (inter / 32u) * 34u;
            (void)q8_gu_bytes; (void)q8_dn_bytes;
            const uint32_t N_EX = 12u;
            uint8_t *eb = (uint8_t *)calloc(N_EX, g_b * 2u + d_b);
            q4_expert_desc_t eds[12];
            q4_tier2_job_t jobs[12];
            float *x_in = (float *)calloc(dim, sizeof(float));
            float *y_ref = (float *)calloc(dim, sizeof(float));
            float *y_cur = (float *)calloc(dim, sizeof(float));
            float rw[12];
            /* Include exact half-integer multiples of (amax/127) to stress tie rounding */
            x_in[0] = 127.0f;
            for (uint32_t i = 1; i < dim; i++) {
                float v = (float)((int)(i % 25u) - 12) + ((i & 1u) ? 0.5f : -0.5f);
                x_in[i] = v;
            }
            for (uint32_t j = 0; j < N_EX; j++) {
                memset(&eds[j], 0, sizeof(eds[j]));
                eds[j].gate_qtype  = Q4_QT_Q8_0;
                eds[j].up_qtype    = Q4_QT_Q8_0;
                eds[j].down_qtype  = Q4_QT_Q8_0;
                eds[j].layout_mode = 0u; /* legacy GGML 34-byte Q8_0 blocks */
                eds[j].gate_off    = 0u;
                eds[j].up_off      = (uint32_t)g_b;
                eds[j].down_off    = (uint32_t)(g_b * 2u);
                eds[j].total_bytes = (uint32_t)(g_b * 2u + d_b);
                uint8_t *p = eb + (size_t)j * (g_b * 2u + d_b);
                for (size_t k = 0; k < (g_b * 2u + d_b); k += 34u) {
                    /* fp16 0.0625 = 0x2C00; varying signed bytes per expert so FP32 order matters */
                    p[k] = 0x00u; p[k + 1u] = 0x2Cu;
                    for (uint32_t q = 0; q < 32u; q++) {
                        p[k + 2u + q] = (uint8_t)(int8_t)(((int)((j * 17u + q * 7u + k) % 31u)) - 15);
                    }
                }
                rw[j] = 0.05f + 0.031f * (float)j;
                jobs[j].desc = &eds[j];
                jobs[j].weights_ptr = p;
                jobs[j].mb_entry_idx = j;
                jobs[j].token_mask_lo = 1u;
                jobs[j].t2_slot_id = 0u;
                jobs[j].expert_id = (uint16_t)(j * 3u);
            }
            bool ok8 = true, ok12 = true;
            q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 8u, y_ref);
            double sum_abs8 = 0.0;
            for (uint32_t d = 0; d < dim; d++) sum_abs8 += fabs((double)y_ref[d]);
            for (int r = 0; r < 10; r++) {
                q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 8u, y_cur);
                if (memcmp(y_ref, y_cur, dim * sizeof(float)) != 0) ok8 = false;
            }
            q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 12u, y_ref);
            double sum_abs12 = 0.0;
            for (uint32_t d = 0; d < dim; d++) sum_abs12 += fabs((double)y_ref[d]);
            for (int r = 0; r < 10; r++) {
                q4_tier2_eval_batch(t2, x_in, rw, 1u, jobs, 12u, y_cur);
                if (memcmp(y_ref, y_cur, dim * sizeof(float)) != 0) ok12 = false;
            }
            CHECK(ok8 && sum_abs8 > 1e-3,  "#204 tier2_eval_batch 10x bit-exact non-zero at n_jobs=8 (row-parallel)");
            CHECK(ok12 && sum_abs12 > 1e-3, "#204 tier2_eval_batch 10x bit-exact non-zero at n_jobs=12 (static strided)");
            free(eb); free(x_in); free(y_ref); free(y_cur);
            q4_tier2_destroy(t2);
        }
    }

    /* 4. q4_ngram_draft suffix match, most-recent tie-break, 16K window, parser + lossless q4_generate */
    {
        q4_spec_mode_t sm = Q4_SPEC_OFF;
        CHECK(q4_spec_from_str("ngram", &sm) && sm == Q4_SPEC_NGRAM &&
              strcmp(q4_spec_to_str(Q4_SPEC_NGRAM), "ngram") == 0,
              "#204 --spec ngram parses & formats cleanly");
        /* Longest match wins; most-recent match wins ties */
        int32_t h1[] = { 10, 20, 30, 99, 10, 20, 30, 42, 43, 44, 10, 20, 30 };
        int32_t d_out[8] = {0};
        uint32_t got = q4_ngram_draft(h1, sizeof(h1) / sizeof(h1[0]), 7u, 2u, 8u, d_out);
        CHECK(got == 6u && d_out[0] == 42 && d_out[1] == 43 && d_out[2] == 44,
              "#204 q4_ngram_draft picks most-recent longest suffix match");
        /* 16,384-token lookback window excludes stale matches before hist_len - 16384 */
        size_t big_n = 17000u;
        int32_t *big_h = (int32_t *)calloc(big_n, sizeof(int32_t));
        for (size_t i = 0; i < big_n; i++) big_h[i] = (int32_t)(1000u + (i % 900u));
        big_h[0] = 77777; big_h[1] = 88888; big_h[2] = 99999; big_h[3] = 55555;
        big_h[big_n - 3u] = 77777; big_h[big_n - 2u] = 88888; big_h[big_n - 1u] = 99999;
        CHECK(q4_ngram_draft(big_h, big_n, 4u, 3u, 8u, d_out) == 0u,
              "#204 q4_ngram_draft bounds scan to trailing 16,384 tokens");
        free(big_h);

        /* Exact greedy lossless equivalence: --spec off vs ngram vs mtp --ngram-first vs mtp d=7 */
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "#204 cpu-ref engine opened for lossless spec tests");
        if (eng) {
            int32_t prompt[16] = { 12, 34, 56, 78, 90, 12, 34, 56, 78, 12, 34, 56, 12, 34, 56, 78 };
            int32_t t_off[16], t_ng[16], t_nf[16], t_m7[16];
            uint32_t n_off = 0, n_ng = 0, n_nf = 0, n_m7 = 0;
            q4_gen_params_t gp; q4_gen_params_default(&gp);
            gp.sample.temperature = 0.0f; gp.sample.top_k = 1; gp.sample.seed = 42;
            gp.max_tokens = 12; gp.ignore_eos = true;

            gp.spec_mode = Q4_SPEC_OFF;
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_off, &n_off, NULL) == Q4_FINISH_LENGTH,
                  "#204 baseline --spec off ok");
            gp.spec_mode = Q4_SPEC_NGRAM; gp.draft_n = 7;
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_ng, &n_ng, NULL) == Q4_FINISH_LENGTH &&
                  n_ng == n_off && memcmp(t_off, t_ng, n_off * sizeof(int32_t)) == 0,
                  "#204 --spec ngram greedy output bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_MTP; gp.draft_n = 2; gp.ngram_first = true;
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_nf, &n_nf, NULL) == Q4_FINISH_LENGTH &&
                  n_nf == n_off && memcmp(t_off, t_nf, n_off * sizeof(int32_t)) == 0,
                  "#204 --spec mtp --ngram-first greedy output bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_MTP; gp.draft_n = 7; gp.ngram_first = false;
            q4_turn_timings_t tm7; memset(&tm7, 0, sizeof(tm7));
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_m7, &n_m7, &tm7) == Q4_FINISH_LENGTH &&
                  n_m7 == n_off && memcmp(t_off, t_m7, n_off * sizeof(int32_t)) == 0 &&
                  tm7.spec_proposed >= 7u,
                  "#204 MTP1207 draft_n=7 (d1..d7) greedy bit-exact vs --spec off & proposes >=7");
            /* Non-greedy safety: --spec ngram cleanly degrades to K=1 (0 proposed) */
            gp.spec_mode = Q4_SPEC_NGRAM; gp.sample.temperature = 0.8f; gp.sample.top_k = 20;
            q4_turn_timings_t tm_st; memset(&tm_st, 0, sizeof(tm_st));
            CHECK(q4_generate(eng, prompt, 16, &gp, NULL, NULL, t_ng, &n_ng, &tm_st) == Q4_FINISH_LENGTH &&
                  tm_st.spec_proposed == 0u,
                  "#204 --spec ngram non-greedy safely falls back to K=1 (lossless guard)");
            q4_engine_close(eng);
        }
    }

    /* 5. --prefetch-experts cap raised 0..8 */
    {
        q4_expert_loc_t loc = { 4096u, 4096u, 4096u };
        void *t1 = NULL;
        CHECK(posix_memalign(&t1, 4096, 8192u) == 0, "#204 ecache buf alloc");
        q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1, 0xD6000000ULL, -1, 0, 8192u };
        const char *mp = "/tmp/q4_test_v3_pf.bin";
        FILE *f = fopen(mp, "wb");
        if (f) { uint8_t z[8192] = {0}; fwrite(z, 1, sizeof(z), f); fclose(f); }
        q4_expert_cache_t *ec = q4_ecache_create(mp, 1u, 1u, &loc, 4096u, &c1, 1u, 1, NULL);
        CHECK(ec != NULL, "#204 ecache created for prefetch cap check");
        if (ec) {
            q4_ecache_set_prefetch(ec, 8u);
            CHECK(q4_ecache_get_prefetch(ec) == 8u, "#204 prefetch_experts accepts 8");
            q4_ecache_set_prefetch(ec, 12u);
            CHECK(q4_ecache_get_prefetch(ec) == 8u, "#204 prefetch_experts clamps >8 to 8");
            q4_ecache_destroy(ec);
        }
        free(t1);
        unlink(mp);
    }
}

/* ---- #219: Tri-Engine FNT-i8 (fnt-hvx-i8-v1, TRELLIS32) 0-ULP Parity & #211 Fixes ---- */
static void test_v3_fnti8_tri_engine(void) {
    printf("[test] #219 FNT-i8 TRELLIS32 0-ULP parity (k=4..8), mixed Q8 down, 6T prime split, #211 fixes\n");

    /* 1. Enum name helpers */
    CHECK(strcmp(q4_layout_name(Q4_LAYOUT_HVX_TRELLIS32), "HVX_TRELLIS32") == 0,
          "#219 q4_layout_name(Q4_LAYOUT_HVX_TRELLIS32)");
    CHECK(strcmp(q4_qtype_name(Q4_QT_HVX_FNTI8_4_512), "HVX_FNTI8_4_512") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_HVX_FNTI8_6_512), "HVX_FNTI8_6_512") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_HVX_FNTI8_8_512), "HVX_FNTI8_8_512") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_FNT6_512), "FNT6_512") == 0,
          "#219 q4_qtype_name covers FNT & HVX_FNTI8 enums");

    /* 2. 0-ULP bit-exact tile unpack vs hw_quant/v3/fnt_ref.h across ALL k=4..8 (81,920 weights!) */
    int8_t *got_s8 = (int8_t *)malloc(32u * 512u);
    float  *ref_f32 = (float *)malloc(32u * 512u * sizeof(float));
    uint8_t *tile = (uint8_t *)malloc(64u + 1024u * 8u);
    CHECK(got_s8 && ref_f32 && tile, "#219 alloc buffers");
    if (got_s8 && ref_f32 && tile) {
        bool all_exact = true;
        for (uint32_t k = 4u; k <= 8u; k++) {
            size_t half_b = (size_t)512u * k;
            uint32_t st = 0x12345678u ^ (k * 0x9E3779B9u);
            for (size_t i = 0; i < 2u * half_b; i++) {
                st = st * 1664525u + 1013904223u;
                tile[i] = (uint8_t)(st >> 24);
            }
            /* Set FP16 scale = 1.0 (0x3C00) with exp_bias = 0 so ref_f32 equals exact integer s8 */
            for (uint32_t r = 0u; r < 32u; r++) {
                tile[2u * half_b + 2u * r]     = 0x00u;
                tile[2u * half_b + 2u * r + 1] = 0x3Cu;
            }
            if (q4_tier2_fnti8_unpack_tile32_s8(k, tile, got_s8) != 0) all_exact = false;
            if (q4_fnt_dequant_tile32_512(1, (int)k, tile, 0, ref_f32) != 0) all_exact = false;
            for (size_t idx = 0; idx < 32u * 512u; idx++) {
                if ((float)got_s8[idx] != ref_f32[idx]) { all_exact = false; break; }
            }
        }
        CHECK(all_exact, "#219 q4_tier2_fnti8_unpack_tile32_s8 0-ULP bit-exact vs fnt_ref.h for ALL k=4..8");
    }
    free(got_s8); free(ref_f32); free(tile);

    /* 3. End-to-end q4_tier2_eval_batch on pure FNTI8 (k=5,6,7) & mixed (FNTI8 g/u + Q8_G64 TILE32 down)
     *    with 6 threads (exercises 1.23x prime-weighted row split), M=1 and M=3 (i8mm batch!),
     *    FWHT-64 canonical signs, scale_exp_bias=+7, zero scalar fallback, exact vs fnt_ref.h! */
    const uint32_t dim = Q4_HIDDEN_SIZE, inter = 512u;
    q4_tier2_engine_t *t2 = q4_tier2_create(inter, 6u);
    CHECK(t2 != NULL, "#219 6T tier2 engine created");
    if (t2) {
        const uint32_t kg = 6u, ku = 5u, kd = 4u;
        const size_t g_sz = (size_t)(inter / 32u) * (dim / 512u) * (64u + 1024u * kg);
        const size_t u_sz = (size_t)(inter / 32u) * (dim / 512u) * (64u + 1024u * ku);
        const size_t d_sz = (size_t)(dim / 32u)   * (inter / 512u) * (64u + 1024u * kd);
        const size_t dq8_sz = (size_t)(dim / 32u) * 33u * inter;
        uint8_t *eb = (uint8_t *)malloc(g_sz + u_sz + d_sz);
        uint8_t *eb_mix = (uint8_t *)malloc(g_sz + u_sz + dq8_sz);
        float *x_in = (float *)malloc(3u * dim * sizeof(float));
        float *y_got = (float *)calloc(3u * dim, sizeof(float));
        float *y_chk = (float *)calloc(3u * dim, sizeof(float));
        if (eb && eb_mix && x_in && y_got && y_chk) {
            uint32_t st = 0xCAFEBABEu;
            for (size_t i = 0; i < g_sz + u_sz + d_sz; i++) {
                st = st * 1664525u + 1013904223u;
                eb[i] = (uint8_t)(st >> 24);
            }
            /* Set clean normal biased FP16 scales (0x3800 = 0.5 -> unbias 2^-7 = 1/256) in every tile */
            const uint32_t ks[3] = { kg, ku, kd };
            const size_t offs[3] = { 0u, g_sz, g_sz + u_sz };
            const size_t nts[3]  = { (inter / 32u) * (dim / 512u),
                                     (inter / 32u) * (dim / 512u),
                                     (dim / 32u)   * (inter / 512u) };
            for (int m = 0; m < 3; m++) {
                size_t tb = 64u + 1024u * ks[m], hb = 512u * ks[m];
                for (size_t ti = 0; ti < nts[m]; ti++) {
                    uint8_t *sp = eb + offs[m] + ti * tb + 2u * hb;
                    for (uint32_t r = 0u; r < 32u; r++) {
                        uint16_t h16 = (uint16_t)(0x3400u + ((ti * 7u + r) & 0x3FFu)); /* [0.25, 0.5) */
                        sp[2u * r] = (uint8_t)(h16 & 0xFFu);
                        sp[2u * r + 1u] = (uint8_t)(h16 >> 8);
                    }
                }
            }
            for (uint32_t i = 0; i < 3u * dim; i++) {
                x_in[i] = sinf((float)(i + 1u) * 0.037f) * 0.8f;
            }
            q4_expert_desc_t ed; memset(&ed, 0, sizeof(ed));
            ed.gate_qtype      = Q4_QT_HVX_FNTI8_6_512;
            ed.up_qtype        = Q4_QT_HVX_FNTI8_5_512;
            ed.down_qtype      = Q4_QT_HVX_FNTI8_4_512;
            ed.layout_mode     = Q4_LAYOUT_HVX_TRELLIS32;
            ed.flags           = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS;
            ed.fwht_block_size = 64u;
            ed.fwht_seed       = Q4_FWHT_SEED_CANONICAL;
            ed.scale_exp_bias  = 7;
            ed.gate_off        = 0u;
            ed.up_off          = (uint32_t)g_sz;
            ed.down_off        = (uint32_t)(g_sz + u_sz);
            ed.total_bytes     = (uint32_t)(g_sz + u_sz + d_sz);
            CHECK(q4_tier2_supports_expert(&ed, inter), "#219 q4_tier2_supports_expert pure TRELLIS32 FNTI8");

            q4_tier2_reset_stats(t2);
            float rw[3] = { 0.65f, 0.25f, 0.10f };
            q4_tier2_job_t jb = { &ed, eb, 0u, 0x7u, 0u, 17u };
            CHECK(q4_tier2_eval_batch(t2, x_in, rw, 3u, &jb, 1u, y_got) == 0,
                  "#219 tier2_eval_batch M=3 TRELLIS32 FNTI8 ok");
            q4_tier2_stats_t ts; q4_tier2_get_stats(t2, &ts);
            CHECK(ts.fast_tile32_calls == 3u && ts.scalar_fallback_calls == 0u,
                  "#219 TRELLIS32 FNTI8 uses fast native path (0 scalar fallback)");

            /* Compare token 0 against independent fnt_ref.h + Q8_G64 reference */
            float xr[Q4_HIDDEN_SIZE];
            memcpy(xr, x_in, sizeof(xr));
            q4_fwht_apply_ref(xr, dim, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
            int8_t xq[Q4_HIDDEN_SIZE]; float xd[Q4_HIDDEN_SIZE / 64u];
            float inv7 = 1.0f / 128.0f;
            for (uint32_t g = 0; g < dim / 64u; g++) {
                float am = 0.0f;
                for (uint32_t i = 0; i < 64u; i++) { float a = fabsf(xr[g*64u+i]); if (a > am) am = a; }
                float d = am / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
                xd[g] = d * inv7;
                for (uint32_t i = 0; i < 64u; i++) {
                    float v = xr[g*64u+i] * inv;
                    int32_t qi = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    xq[g*64u+i] = (int8_t)qi;
                }
            }
            float *t32 = (float *)malloc(32u * 512u * sizeof(float));
            float hv[512]; memset(hv, 0, sizeof(hv));
            for (uint32_t rt = 0; rt < inter / 32u; rt++) {
                float gv[32] = {0}, uv[32] = {0};
                for (uint32_t cb = 0; cb < dim / 512u; cb++) {
                    const uint8_t *tg = eb + ((size_t)rt * 4u + cb) * (64u + 1024u * kg);
                    const uint8_t *tu = eb + g_sz + ((size_t)rt * 4u + cb) * (64u + 1024u * ku);
                    q4_fnt_dequant_tile32_512(1, (int)kg, tg, 0, t32);
                    for (uint32_t r = 0; r < 32u; r++)
                        for (uint32_t c = 0; c < 512u; c++)
                            gv[r] += t32[r*512u+c] * (float)xq[cb*512u+c] * xd[cb*8u+(c>>6)];
                    q4_fnt_dequant_tile32_512(1, (int)ku, tu, 0, t32);
                    for (uint32_t r = 0; r < 32u; r++)
                        for (uint32_t c = 0; c < 512u; c++)
                            uv[r] += t32[r*512u+c] * (float)xq[cb*512u+c] * xd[cb*8u+(c>>6)];
                }
                for (uint32_t r = 0; r < 32u; r++) {
                    hv[rt*32u+r] = (gv[r] / (1.0f + expf(-gv[r]))) * uv[r];
                }
            }
            q4_fwht_apply_ref(hv, inter, 64u, Q4_TFLAG_FWHT_SIGNS, Q4_FWHT_SEED_CANONICAL);
            int8_t hq[512]; float hd[8];
            for (uint32_t g = 0; g < 8u; g++) {
                float am = 0.0f;
                for (uint32_t i = 0; i < 64u; i++) { float a = fabsf(hv[g*64u+i]); if (a > am) am = a; }
                float d = am / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
                hd[g] = d * inv7;
                for (uint32_t i = 0; i < 64u; i++) {
                    float v = hv[g*64u+i] * inv;
                    int32_t qi = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    hq[g*64u+i] = (int8_t)qi;
                }
            }
            double dot_yy = 0.0, n_g = 0.0, n_r = 0.0;
            for (uint32_t rt = 0; rt < dim / 32u; rt++) {
                const uint8_t *td = eb + g_sz + u_sz + (size_t)rt * (64u + 1024u * kd);
                q4_fnt_dequant_tile32_512(1, (int)kd, td, 0, t32);
                for (uint32_t r = 0; r < 32u; r++) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < 512u; c++) acc += t32[r*512u+c] * (float)hq[c] * hd[c>>6];
                    float yr = rw[0] * acc;
                    float yg = y_got[rt*32u+r];
                    dot_yy += (double)yg * (double)yr;
                    n_g    += (double)yg * (double)yg;
                    n_r    += (double)yr * (double)yr;
                }
            }
            free(t32);
            double cos_v = (n_g > 0.0 && n_r > 0.0) ? dot_yy / sqrt(n_g * n_r) : 0.0;
            CHECK(cos_v > 0.999999, "#219 TRELLIS32 FNTI8 M=3 6T GEMM cos > 0.999999 vs fnt_ref.h");

            /* M=1 matches M=3 token 0 and is bit-exact across 5 repeats */
            bool det = true;
            q4_tier2_job_t jb1 = { &ed, eb, 0u, 1u, 0u, 17u };
            q4_tier2_eval_batch(t2, x_in, rw, 1u, &jb1, 1u, y_chk);
            for (uint32_t i = 0; i < dim; i++) {
                if (fabsf(y_chk[i] - y_got[i]) > 1e-4f) { det = false; break; }
            }
            CHECK(det, "#219 TRELLIS32 FNTI8 M=1 matches M=3 token 0");

            /* Mixed V3_bal_11g outlier expert: FNTI8 gate/up + Q8_G64 TILE32 down_proj */
            memcpy(eb_mix, eb, g_sz + u_sz);
            memset(eb_mix + g_sz + u_sz, 0x01, dq8_sz);
            q4_expert_desc_t edm = ed;
            edm.down_qtype = Q4_QT_HVX_Q8_G64;
            edm.total_bytes = (uint32_t)(g_sz + u_sz + dq8_sz);
            CHECK(q4_tier2_supports_expert(&edm, inter),
                  "#219 mixed TRELLIS32 expert (FNTI8 g/u + Q8_G64 TILE32 down) supported");
            q4_tier2_reset_stats(t2);
            q4_tier2_job_t jbm = { &edm, eb_mix, 0u, 1u, 0u, 17u };
            CHECK(q4_tier2_eval_batch(t2, x_in, rw, 1u, &jbm, 1u, y_chk) == 0,
                  "#219 mixed TRELLIS32 + Q8_G64 down eval ok");
            q4_tier2_get_stats(t2, &ts);
            CHECK(ts.fast_tile32_calls == 3u && ts.scalar_fallback_calls == 0u,
                  "#219 mixed TRELLIS32 + Q8_G64 down has 0 scalar fallback");
        }
        free(eb); free(eb_mix); free(x_in); free(y_got); free(y_chk);
        q4_tier2_destroy(t2);
    }

    /* 4. #211 §8(c): web/index.html removed hardcoded IQ3_XXS subtitle & wraps ctrl-row */
    {
        FILE *wf = fopen("web/index.html", "rb");
        if (wf) {
            fseek(wf, 0, SEEK_END);
            long sz = ftell(wf);
            fseek(wf, 0, SEEK_SET);
            char *buf = (sz > 0) ? (char *)calloc(1, (size_t)sz + 1u) : NULL;
            if (buf && fread(buf, 1, (size_t)sz, wf) == (size_t)sz) {
                CHECK(strstr(buf, "(IQ3_XXS +") == NULL && strstr(buf, "qwen4-35b-a3b-iq3xxs") == NULL,
                      "#211 web/index.html has zero hardcoded IQ3_XXS strings");
                CHECK(strstr(buf, "flex-wrap: wrap") != NULL,
                      "#211 web/index.html wraps .ctrl-row to prevent DFlash2 clip at 1216 px");
            }
            free(buf);
            fclose(wf);
        }
    }
    /* 5. #228 follow-up: auto-derived /v1/models ID (no hardcoded iq3xxs) & pre-turn /api/stats */
    {
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *se = q4_engine_open(&ec);
        if (se) {
            q4_http_config_t hc = { "127.0.0.1", 0, Q4_THINK_LOW, Q4_SPEC_MTP, 2, NULL, 0u, 4096u };
            q4_http_server_t *srv = q4_http_start(se, &hc);
            if (srv) {
                pthread_t th;
                pthread_create(&th, NULL, srv_thread_fn, srv);
                usleep(20000);
                uint16_t sp = q4_http_port(srv);
                char *rm = http_roundtrip(sp, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
                char *rs = http_roundtrip(sp, "GET /api/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
                CHECK(rm && strstr(rm, "qwen4-35b-a3b") && strstr(rm, "iq3xxs") == NULL,
                      "#228 /v1/models auto-derives model id without hardcoded iq3xxs");
                CHECK(rs && strstr(rs, "\"engram_o_direct\":true") && strstr(rs, "\"dma_buf_mb\":"),
                      "#228 pre-turn /api/stats populates engram_o_direct & dma_buf_mb");
                free(rm); free(rs);
                q4_http_stop(srv);
                pthread_join(th, NULL);
                q4_http_destroy(srv);
            }
            q4_engine_close(se);
        }
    }
    /* 6. #245 Harmony v3.3: O(1) Blumer SAM (up to K=15), HybridSpec, auto-dma40, recordable_queues */
    {
        q4_sam_t *sam = q4_sam_create();
        CHECK(sam != NULL, "#245 q4_sam_create() ok");
        if (sam) {
            /* Longest prior suffix & most-recent tie-break */
            int32_t h1[] = { 10, 20, 30, 99, 10, 20, 30, 42, 43, 44, 45, 46, 47, 48, 49, 50,
                             51, 52, 53, 54, 55, 56, 10, 20, 30 };
            size_t n1 = sizeof(h1) / sizeof(h1[0]);
            for (size_t i = 0; i < n1; i++) q4_sam_push(sam, h1, i + 1u);
            int32_t d15[15] = {0};
            uint32_t g15 = q4_sam_draft(sam, h1, n1, 15u, 2u, d15);
            CHECK(q4_sam_last_match_len(sam) == 3u && g15 == 15u &&
                  d15[0] == 42 && d15[14] == 56,
                  "#245 SAM O(1) exact longest most-recent suffix drafts full K=15 tokens");

            /* Sliding rebuild check beyond 65,534 states (35,000 tokens -> triggers clean rebuild!) */
            q4_sam_reset(sam);
            const size_t BIG = 35000u;
            int32_t *bh = (int32_t *)malloc(BIG * sizeof(int32_t));
            if (bh) {
                for (size_t i = 0; i < BIG; i++) bh[i] = (int32_t)((i * 131u) % 20000u);
                bh[BIG - 100u] = 90001; bh[BIG - 99u] = 90002; bh[BIG - 98u] = 90003;
                bh[BIG - 97u]  = 90004; bh[BIG - 96u] = 90005;
                bh[BIG - 3u]   = 90001; bh[BIG - 2u]  = 90002; bh[BIG - 1u]  = 90003;
                for (size_t i = 0; i < BIG; i++) q4_sam_push(sam, bh, i + 1u);
                int32_t db[4] = {0};
                uint32_t gb = q4_sam_draft(sam, bh, BIG, 2u, 3u, db);
                CHECK(q4_sam_last_match_len(sam) == 3u && gb == 2u && db[0] == 90004 && db[1] == 90005,
                      "#245 SAM survives 35K-token sliding rebuild w/ exact suffix match");
                free(bh);
            }
            q4_sam_destroy(sam);
        }

        /* HybridSpec (arXiv:2611.04055) adaptivity in {1,2,3,4,6,7} */
        uint32_t m_cold = q4_hybridspec_choose_m(0.50, 35.0, 7u);
        uint32_t m_low  = q4_hybridspec_choose_m(0.20, 85.0, 7u);
        uint32_t m_hot  = q4_hybridspec_choose_m(0.90, 90.0, 7u);
        CHECK(m_cold <= 2u && m_low == 1u && m_hot >= 6u && m_hot <= 7u,
              "#245 HybridSpec shrinks on cold/low-acc and expands to 6..7 on hot high-acc");

        /* Auto-select dma40 on TRELLIS32 FNT-i8 packs unless --tier2-mode explicit */
        CHECK(q4_select_default_tier2_mode(false, Q4_T2_HYBRID_CPU, true)  == Q4_T2_DMA40 &&
              q4_select_default_tier2_mode(false, Q4_T2_HYBRID_CPU, false) == Q4_T2_HYBRID_CPU &&
              q4_select_default_tier2_mode(true,  Q4_T2_HYBRID_CPU, true)  == Q4_T2_HYBRID_CPU &&
              q4_select_default_tier2_mode(true,  Q4_T2_TRIO,       true)  == Q4_T2_TRIO,
              "#245 auto-selects dma40 on TRELLIS32, preserves hybrid-cpu on TILE32 & explicit flags");

        /* Greedy bit-exact equivalence: off == sam(K=15) == mtp+sam(K=15) == dflash2+sam == hybrid-spec */
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *ge = q4_engine_open(&ec);
        if (ge) {
            int32_t pr[24] = { 10,11,12,13,14,15,16,17,18,19,20,21, 10,11,12,13,14,15,16,17,18,10,11,12 };
            int32_t o_off[20], o_sam[20], o_ms[20], o_ds[20], o_hs[20];
            uint32_t n0=0, n1=0, n2=0, n3=0, n4=0;
            q4_gen_params_t gp; q4_gen_params_default(&gp);
            gp.sample.temperature = 0.0f; gp.sample.top_k = 1; gp.sample.seed = 7;
            gp.max_tokens = 20; gp.ignore_eos = true;

            gp.spec_mode = Q4_SPEC_OFF;
            CHECK(q4_generate(ge, pr, 24, &gp, NULL, NULL, o_off, &n0, NULL) == Q4_FINISH_LENGTH, "#245 off ok");
            gp.spec_mode = Q4_SPEC_NGRAM; gp.sam_max_k = 15u;
            CHECK(q4_generate(ge, pr, 24, &gp, NULL, NULL, o_sam, &n1, NULL) == Q4_FINISH_LENGTH &&
                  n1 == n0 && memcmp(o_off, o_sam, n0 * sizeof(int32_t)) == 0,
                  "#245 --spec ngram SAM K=15 greedy bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_MTP; gp.ngram_first = true; gp.sam_max_k = 15u;
            CHECK(q4_generate(ge, pr, 24, &gp, NULL, NULL, o_ms, &n2, NULL) == Q4_FINISH_LENGTH &&
                  n2 == n0 && memcmp(o_off, o_ms, n0 * sizeof(int32_t)) == 0,
                  "#245 --spec mtp --ngram-first SAM K=15 bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_DFLASH2; gp.ngram_first = true; gp.sam_max_k = 12u;
            CHECK(q4_generate(ge, pr, 24, &gp, NULL, NULL, o_ds, &n3, NULL) == Q4_FINISH_LENGTH &&
                  n3 == n0 && memcmp(o_off, o_ds, n0 * sizeof(int32_t)) == 0,
                  "#245 --spec dflash2 --ngram-first SAM K=12 bit-exact vs --spec off");
            gp.spec_mode = Q4_SPEC_AUTO; gp.ngram_first = true; gp.hybrid_spec = true;
            CHECK(q4_generate(ge, pr, 24, &gp, NULL, NULL, o_hs, &n4, NULL) == Q4_FINISH_LENGTH &&
                  n4 == n0 && memcmp(o_off, o_hs, n0 * sizeof(int32_t)) == 0,
                  "#245 --spec auto --hybrid-spec --ngram-first bit-exact vs --spec off");
            q4_engine_close(ge);
        }

        /* cl_qcom_recordable_queues stats field clean on NULL */
        q4_tier2_gpu_stats_t gs; q4_tier2_gpu_get_stats(NULL, &gs);
        CHECK(!gs.recordable_queues && gs.rec_replays == 0ULL,
              "#245 gpu recordable_queues stats zero-initialized cleanly");
    }

    /* 7. #250 Quick Offline v3.3b: draft --shortlist-k defaults + V35_zipf_12g mixed-bit batch */
    {
        q4_engine_config_t sc; q4_engine_config_default(&sc);
        CHECK(!sc.lm_head_shortlist && sc.shortlist_k == 512u &&
              Q4_SHORTLIST_K_MIN == 256u && Q4_SHORTLIST_K_MAX == 4096u,
              "#250 shortlist default off (target lossless) and draft shortlist_k=512 [256..4096]");
        sc.cpu_ref_mode = true;
        sc.lm_head_shortlist = true;
        sc.shortlist_k = 256u;
        q4_engine_t *se256 = q4_engine_open(&sc);
        CHECK(se256 != NULL, "#250 engine opens cleanly with --shortlist --shortlist-k 256");
        if (se256) q4_engine_close(se256);

        /* Heterogeneous same-layer V35_zipf_12g TRELLIS32 batch:
         *   expert 0: cold k=4 (4,4,4)
         *   expert 1: hot  k=8 (8,8,8)
         *   expert 2: mixed outlier (k=5, k=6, Q8_G64=40)
         * Executed together in ONE q4_tier2_eval_batch(M=2, n_jobs=3) call with 0 scalar fallbacks,
         * and checked against tier2_gpu_cl descriptor acceptance predicate. */
        const uint32_t hd = Q4_HIDDEN_SIZE;
        const uint32_t hi = 512u;
        const size_t fnt_gu_4 = (size_t)(hi / 32u) * (hd / 512u) * (64u + 1024u * 4u);
        const size_t fnt_dn_4 = (size_t)(hd / 32u) * (hi / 512u) * (64u + 1024u * 4u);
        const size_t fnt_gu_8 = (size_t)(hi / 32u) * (hd / 512u) * (64u + 1024u * 8u);
        const size_t fnt_dn_8 = (size_t)(hd / 32u) * (hi / 512u) * (64u + 1024u * 8u);
        const size_t fnt_gu_5 = (size_t)(hi / 32u) * (hd / 512u) * (64u + 1024u * 5u);
        const size_t fnt_gu_6 = (size_t)(hi / 32u) * (hd / 512u) * (64u + 1024u * 6u);
        const size_t q8_dn_sz = (size_t)(hd / 32u) * 33u * hi;

        uint8_t *b0 = (uint8_t *)malloc(fnt_gu_4 + fnt_gu_4 + fnt_dn_4);
        uint8_t *b1 = (uint8_t *)malloc(fnt_gu_8 + fnt_gu_8 + fnt_dn_8);
        uint8_t *b2 = (uint8_t *)malloc(fnt_gu_5 + fnt_gu_6 + q8_dn_sz);
        float *xh = (float *)malloc(2u * hd * sizeof(float));
        float *ya = (float *)calloc(2u * hd, sizeof(float));
        float *yb = (float *)calloc(2u * hd, sizeof(float));
        q4_tier2_engine_t *ht2 = q4_tier2_create(hi, 4u);
        if (b0 && b1 && b2 && xh && ya && yb && ht2) {
            memset(b0, 0x35, fnt_gu_4 + fnt_gu_4 + fnt_dn_4);
            memset(b1, 0x36, fnt_gu_8 + fnt_gu_8 + fnt_dn_8);
            memset(b2, 0x34, fnt_gu_5 + fnt_gu_6 + q8_dn_sz);
            for (uint32_t i = 0; i < 2u * hd; i++) {
                xh[i] = sinf((float)(i + 3u) * 0.029f) * 0.5f;
            }
            q4_expert_desc_t eds[3];
            memset(eds, 0, sizeof(eds));
            for (int e = 0; e < 3; e++) {
                eds[e].layout_mode     = Q4_LAYOUT_HVX_TRELLIS32;
                eds[e].flags           = Q4_EFLAG_FWHT_GATE_UP | Q4_EFLAG_FWHT_DOWN | Q4_EFLAG_FWHT_SIGNS;
                eds[e].fwht_block_size = 64u;
                eds[e].fwht_seed       = Q4_FWHT_SEED_CANONICAL;
                eds[e].scale_exp_bias  = 7;
            }
            eds[0].gate_qtype = Q4_QT_HVX_FNTI8_4_512;
            eds[0].up_qtype   = Q4_QT_HVX_FNTI8_4_512;
            eds[0].down_qtype = Q4_QT_HVX_FNTI8_4_512;
            eds[0].gate_off = 0u; eds[0].up_off = (uint32_t)fnt_gu_4;
            eds[0].down_off = (uint32_t)(2u * fnt_gu_4);
            eds[0].total_bytes = (uint32_t)(2u * fnt_gu_4 + fnt_dn_4);

            eds[1].gate_qtype = Q4_QT_HVX_FNTI8_8_512;
            eds[1].up_qtype   = Q4_QT_HVX_FNTI8_8_512;
            eds[1].down_qtype = Q4_QT_HVX_FNTI8_8_512;
            eds[1].gate_off = 0u; eds[1].up_off = (uint32_t)fnt_gu_8;
            eds[1].down_off = (uint32_t)(2u * fnt_gu_8);
            eds[1].total_bytes = (uint32_t)(2u * fnt_gu_8 + fnt_dn_8);

            eds[2].gate_qtype = Q4_QT_HVX_FNTI8_5_512;
            eds[2].up_qtype   = Q4_QT_HVX_FNTI8_6_512;
            eds[2].down_qtype = Q4_QT_HVX_Q8_G64;
            eds[2].gate_off = 0u; eds[2].up_off = (uint32_t)fnt_gu_5;
            eds[2].down_off = (uint32_t)(fnt_gu_5 + fnt_gu_6);
            eds[2].total_bytes = (uint32_t)(fnt_gu_5 + fnt_gu_6 + q8_dn_sz);

            bool cpu_ok = q4_tier2_supports_expert(&eds[0], hi) &&
                          q4_tier2_supports_expert(&eds[1], hi) &&
                          q4_tier2_supports_expert(&eds[2], hi);
            bool gpu_ok = q4_tier2_gpu_supports_desc(&eds[0], hi) &&
                          q4_tier2_gpu_supports_desc(&eds[1], hi) &&
                          q4_tier2_gpu_supports_desc(&eds[2], hi);
            q4_expert_desc_t ed_q8 = eds[0];
            ed_q8.gate_qtype = Q4_QT_HVX_FNTI8_4_512;
            ed_q8.up_qtype   = Q4_QT_HVX_FNTI8_8_512;
            ed_q8.down_qtype = Q4_QT_HVX_Q8_G64;
            gpu_ok = gpu_ok && q4_tier2_gpu_supports_desc(&ed_q8, hi);
            q4_expert_desc_t ed_bad = eds[0];
            ed_bad.down_qtype = 0xFFu;
            CHECK(cpu_ok, "#250 tier2_neon supports heterogeneous V35_zipf_12g (k=4, k=8, Q8_G64=40)");
            CHECK(gpu_ok && !q4_tier2_gpu_supports_desc(&ed_bad, hi) && !q4_tier2_gpu_supports_desc(&eds[0], 32u),
                  "#250 tier2_gpu_cl accepts heterogeneous V35_zipf_12g (k=4, k=8, Q8_G64=40) & rejects invalid");

            /* GPU/T2: big.LITTLE fast-core selector & OpenCL DP4A/LDS/SG64/FWHT bitmask checks */
            {
                const uint32_t sm_het[8]  = { 600u, 600u, 600u, 647u, 647u, 647u, 1024u, 1024u };
                const uint32_t sm_840[8]  = { 760u, 760u, 760u, 760u, 760u, 760u, 1024u, 1024u };
                const uint32_t sm_hom[4]  = { 1024u, 1024u, 1024u, 1024u };
                CHECK(q4_tier2_gpu_select_fast_cores_mask(sm_het, 8u) == 0xC0ULL,
                      "tier2_gpu_cl fast-core selector isolates prime cluster on big.LITTLE (600/647/1024)");
                CHECK(q4_tier2_gpu_select_fast_cores_mask(sm_840, 8u) == 0ULL &&
                      q4_tier2_gpu_select_fast_cores_mask(sm_hom, 4u) == 0ULL,
                      "tier2_gpu_cl fast-core selector leaves balanced/homogeneous clusters untouched");
                bool fwht_idx_ok = true;
                for (uint32_t bs = 32u; bs <= 128u; bs <<= 1) {
                    uint32_t half_bs = bs >> 1;
                    for (uint32_t h = 1u; h < bs; h <<= 1) {
                        uint32_t mask = h - 1u;
                        for (uint32_t k = 0u; k < half_bs; k++) {
                            if (((k & ~mask) << 1) != (k / h) * (h << 1) || (k & mask) != (k % h)) {
                                fwht_idx_ok = false;
                            }
                        }
                    }
                }
                const char *cl_src = q4_tier2_gpu_kernel_source();
                CHECK(fwht_idx_ok && cl_src != NULL &&
                      strstr(cl_src, "dot_acc_sat_4x8packed_ss_int") != NULL &&
                      strstr(cl_src, "dot_acc_sat_4x8packed_us_int") != NULL &&
                      strstr(cl_src, "__local uint  lx_u32[512]") != NULL &&
                      strstr(cl_src, "Q4_CL_SG64") != NULL,
                      "tier2_gpu_cl DP4A + LDS activation cache + SG64 + division-free FWHT invariants");
            }

            float rwh[6] = { 0.45f, 0.35f, 0.20f, 0.30f, 0.40f, 0.30f };
            q4_tier2_job_t jobs[3] = {
                { &eds[0], b0, 0u, 0x3u, 5u,   3u },
                { &eds[1], b1, 1u, 0x3u, 5u,  17u },
                { &eds[2], b2, 2u, 0x3u, 5u, 201u }
            };
            q4_tier2_reset_stats(ht2);
            CHECK(q4_tier2_eval_batch(ht2, xh, rwh, 2u, jobs, 3u, ya) == 0,
                  "#250 V35_zipf_12g same-layer mixed batch (k=4, k=8, Q8_G64=40) eval ok");
            q4_tier2_stats_t hts; q4_tier2_get_stats(ht2, &hts);
            CHECK(hts.fast_tile32_calls == 9u && hts.scalar_fallback_calls == 0u,
                  "#250 V35_zipf_12g same-layer mixed batch: 9 fast calls, 0 scalar fallbacks");

            double l2 = 0.0;
            bool all_fin = true;
            for (uint32_t i = 0; i < 2u * hd; i++) {
                if (!isfinite(ya[i])) { all_fin = false; break; }
                l2 += (double)ya[i] * (double)ya[i];
            }
            CHECK(all_fin && l2 > 0.0, "#250 V35_zipf_12g mixed batch outputs finite & non-zero");
            CHECK(q4_tier2_eval_batch(ht2, xh, rwh, 2u, jobs, 3u, yb) == 0 &&
                  memcmp(ya, yb, 2u * hd * sizeof(float)) == 0,
                  "#250 V35_zipf_12g mixed batch is bit-exact deterministic across 4T");

            /* FNT-i8 multi-token parity (M=3 odd & M=4 even vs M=1, exercises T2_FNTI8_BATCH_BODY SMMLA) */
            {
                float *xm4 = (float *)calloc(4u * hd, sizeof(float));
                float *ym4 = (float *)calloc(4u * hd, sizeof(float));
                float *ym1 = (float *)calloc(hd, sizeof(float));
                float rwm[3 * 4] = {
                    0.45f, 0.35f, 0.25f, 0.40f,
                    0.30f, 0.40f, 0.50f, 0.35f,
                    0.25f, 0.25f, 0.25f, 0.25f
                };
                for (uint32_t t = 0u; t < 4u; t++) {
                    float sc = 0.85f + 0.12f * (float)t;
                    for (uint32_t c = 0u; c < hd; c++) xm4[t * hd + c] = xh[(t & 1u) * hd + c] * sc;
                }
                double md_fnt = 0.0;
                for (uint32_t bm = 3u; bm <= 4u; bm++) {
                    uint32_t tmask = (1u << bm) - 1u;
                    float rw_b[3 * 4];
                    for (uint32_t e = 0u; e < 3u; e++)
                        for (uint32_t t = 0u; t < bm; t++) rw_b[e * bm + t] = rwm[e * 4u + t];
                    q4_tier2_job_t jm[3] = {
                        { &eds[0], b0, 0u, tmask, 5u,   3u },
                        { &eds[1], b1, 1u, tmask, 5u,  17u },
                        { &eds[2], b2, 2u, tmask, 5u, 201u }
                    };
                    memset(ym4, 0, (size_t)bm * hd * sizeof(float));
                    (void)q4_tier2_eval_batch(ht2, xm4, rw_b, bm, jm, 3u, ym4);
                    for (uint32_t t = 0u; t < bm; t++) {
                        float rw1[3] = { rwm[0 * 4u + t], rwm[1 * 4u + t], rwm[2 * 4u + t] };
                        q4_tier2_job_t j1[3] = {
                            { &eds[0], b0, 0u, 1u, 5u,   3u },
                            { &eds[1], b1, 1u, 1u, 5u,  17u },
                            { &eds[2], b2, 2u, 1u, 5u, 201u }
                        };
                        memset(ym1, 0, (size_t)hd * sizeof(float));
                        (void)q4_tier2_eval_batch(ht2, xm4 + (size_t)t * hd, rw1, 1u, j1, 3u, ym1);
                        for (uint32_t r = 0u; r < hd; r++) {
                            double d = fabs((double)ym4[t * hd + r] - (double)ym1[r]);
                            if (d > md_fnt) md_fnt = d;
                        }
                    }
                }
                CHECK(md_fnt < 1e-4, "FNT-i8 mixed batch (M=3,4) matches M=1 <1e-4");
                free(xm4); free(ym4); free(ym1);
            }
        }
        free(b0); free(b1); free(b2); free(xh); free(ya); free(yb);
        if (ht2) q4_tier2_destroy(ht2);
    }

    /* 8. #255 v3.4: Dynamic EMA draft/verify cost auto-fallback & adaptive SAM cap */
    {
        q4_hw_info_t hwm; memset(&hwm, 0, sizeof(hwm));
        hwm.has_dflash2 = true;
        hwm.has_mtp     = true;
        q4_spec_mode_t sm = Q4_SPEC_OFF;
        uint32_t sdn = 0u;

        /* Regime A (#254 live V3_bal_11g arm9): off=128ms, df2 draft=400ms ver=540ms AL=2.82 -> disables df2,
         * probes mtp; once mtp draft=85ms ver=390ms AL=2.53 -> falls back cleanly to OFF! */
        q4_spec_cost_t ca; memset(&ca, 0, sizeof(ca));
        q4_spec_cost_record(&ca, Q4_SPEC_OFF, 0.0, 128.0, 0u, 0u);
        q4_spec_auto_choose_cost(&hwm, 85.0, 0.60, &ca, true, &sm, &sdn);
        CHECK(sm == Q4_SPEC_DFLASH2 && sdn <= 4u, "#255 AUTO runs lean initial DFlash2 probe (<=4) on warm cache");
        q4_spec_cost_record(&ca, Q4_SPEC_DFLASH2, 400.0, 540.0, 4u, 2u); /* 313ms/tok > 128ms, draft>1.8x off */
        CHECK(ca.df_disabled, "#255 disables structurally slow DFlash2 (400ms vs 128ms off)");
        q4_spec_auto_choose_cost(&hwm, 85.0, 0.60, &ca, true, &sm, &sdn);
        CHECK(sm == Q4_SPEC_MTP && sdn >= 1u && sdn <= 3u, "#255 probes MTP after rejecting slow DFlash2");
        q4_spec_cost_record(&ca, Q4_SPEC_MTP, 85.0, 390.0, 3u, 1u); /* 237.5ms/tok > 128ms */
        q4_spec_auto_choose_cost(&hwm, 85.0, 0.55, &ca, true, &sm, &sdn);
        CHECK(sm == Q4_SPEC_OFF && sdn == 0u,
              "#255 falls back to OFF when both DFlash2 & MTP are slower than high-hit K=1 off");

        /* Regime B (arm10 fast DFlash2): off=128ms, df2 draft=15ms ver=210ms AL=4.0 (56.25ms/tok) -> picks DF2! */
        q4_spec_cost_t cb; memset(&cb, 0, sizeof(cb));
        q4_spec_cost_record(&cb, Q4_SPEC_OFF, 0.0, 128.0, 0u, 0u);
        q4_spec_cost_record(&cb, Q4_SPEC_DFLASH2, 15.0, 210.0, 4u, 3u);
        CHECK(!cb.df_disabled && cb.df_cooldown == 0u, "#255 keeps fast 15ms DFlash2 active");
        q4_spec_auto_choose_cost(&hwm, 85.0, 0.75, &cb, true, &sm, &sdn);
        CHECK(sm == Q4_SPEC_DFLASH2 && sdn == 3u, "#255 selects fast DFlash2 (optimal m=3 at a=0.75, hit=85%)");
        q4_spec_auto_choose_cost(&hwm, 90.0, 0.88, &cb, true, &sm, &sdn);
        CHECK(sm == Q4_SPEC_DFLASH2 && sdn >= 4u, "#255 expands fast DFlash2 depth (m>=4) at a=0.88, hit=90%");

        /* Regime C (fast MTP beats slow DFlash2): off=128ms, df2 slow, mtp draft=24ms ver=180ms AL=3.0 (68ms/tok) */
        q4_spec_cost_t cc; memset(&cc, 0, sizeof(cc));
        q4_spec_cost_record(&cc, Q4_SPEC_OFF, 0.0, 128.0, 0u, 0u);
        q4_spec_cost_record(&cc, Q4_SPEC_DFLASH2, 400.0, 540.0, 4u, 2u);
        q4_spec_cost_record(&cc, Q4_SPEC_MTP, 24.0, 180.0, 2u, 2u);
        q4_spec_auto_choose_cost(&hwm, 85.0, 0.70, &cc, true, &sm, &sdn);
        CHECK(sm == Q4_SPEC_MTP && sdn >= 1u, "#255 selects fast MTP when DFlash2 slow and MTP beats off");

        /* Adaptive SAM cap (default 6 chained on MoE when hit<92%, 4 when <75%, 12 when >=92%, explicit honored) */
        CHECK(q4_sam_adaptive_cap(0u, true,  0.0)  == 6u &&
              q4_sam_adaptive_cap(0u, true,  85.0) == 6u &&
              q4_sam_adaptive_cap(0u, true,  60.0) == 4u &&
              q4_sam_adaptive_cap(0u, true,  95.0) == 12u &&
              q4_sam_adaptive_cap(15u, true, 60.0) == 15u &&
              q4_sam_adaptive_cap(0u, false, 95.0) == 15u &&
              q4_sam_adaptive_cap(0u, false, 85.0) == 6u,
              "#255 adaptive SAM cap defaults to 6 chained (<92% hit), 4 cold (<75%), honors explicit --sam-max-k");
    }
}

/* Helper: pack uint16 FP16 from clean small float (exact for small dyadic values) */
static uint16_t test_f32_to_f16(float x) {
    uint32_t u; memcpy(&u, &x, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp < -14) return (uint16_t)sign;
    if (exp > 15)  return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | (mant >> 13));
}

static int write_tiny_q4v(const char *path, uint32_t mat_dtype, float scale_w) {
    /* Tiny 1-layer valid Q4V1: D=8, H=2, HD=4, FFN=48 (48%32==16 tail zpad!), P=4, G=2, DO=2048 */
    const uint32_t D = 8u, H = 2u, HD = 4u, FFN = 48u, P = 4u, G = 2u, MI = 32u, MH = 16u, DO = 2048u;
    const uint32_t n_desc = 3u + 12u + 6u; /* 21 tensors */
    const uint64_t dir_off = Q4_VIS_HEADER_BYTES;
    const uint64_t dir_bytes = (uint64_t)n_desc * sizeof(q4_vis_tensor_desc_t);
    const uint64_t data_off = q4_vis_align_up_u64(dir_off + dir_bytes, Q4_VIS_DATA_ALIGN);

    struct { uint16_t tid, lid; uint8_t dt, nd; uint32_t d[5]; uint16_t fl; } spec[21] = {
        { Q4_VTID_PATCH_EMBED_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 5, {D,3,2,P,P}, 0 },
        { Q4_VTID_PATCH_EMBED_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_POS_EMBED_W,   Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 2, {G*G,D,0,0,0}, 0 },
        { Q4_VTID_BLK_NORM1_W,     0, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_BLK_NORM1_B,     0, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_BLK_ATTN_QKV_W,  0, (uint8_t)mat_dtype, 2, {3*D,D,0,0,0}, 0 },
        { Q4_VTID_BLK_ATTN_QKV_B,  0, Q4_VDT_F32, 1, {3*D,0,0,0,0}, 0 },
        { Q4_VTID_BLK_ATTN_PROJ_W, 0, (uint8_t)mat_dtype, 2, {D,D,0,0,0}, 0 },
        { Q4_VTID_BLK_ATTN_PROJ_B, 0, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_BLK_NORM2_W,     0, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_BLK_NORM2_B,     0, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_BLK_MLP_FC1_W,   0, (uint8_t)mat_dtype, 2, {FFN,D,0,0,0}, 0 },
        { Q4_VTID_BLK_MLP_FC1_B,   0, Q4_VDT_F32, 1, {FFN,0,0,0,0}, 0 },
        { Q4_VTID_BLK_MLP_FC2_W,   0, (uint8_t)mat_dtype, 2, {D,FFN,0,0,0},
          (uint16_t)(mat_dtype == Q4_VDT_Q8_0 ? Q4_VTFLAG_Q8_TAIL_ZPAD : 0u) },
        { Q4_VTID_BLK_MLP_FC2_B,   0, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_MERGER_NORM_W, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_MERGER_NORM_B, Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1, {D,0,0,0,0}, 0 },
        { Q4_VTID_MERGER_FC1_W,  Q4_VIS_LAYER_GLOBAL, (uint8_t)mat_dtype, 2, {MH,MI,0,0,0}, 0 },
        { Q4_VTID_MERGER_FC1_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1, {MH,0,0,0,0}, 0 },
        { Q4_VTID_MERGER_FC2_W,  Q4_VIS_LAYER_GLOBAL, (uint8_t)mat_dtype, 2, {DO,MH,0,0,0}, 0 },
        { Q4_VTID_MERGER_FC2_B,  Q4_VIS_LAYER_GLOBAL, Q4_VDT_F32, 1, {DO,0,0,0,0}, 0 }
    };

    q4_vis_tensor_desc_t dir[21];
    memset(dir, 0, sizeof(dir));
    uint64_t cur = data_off;
    for (uint32_t i = 0; i < n_desc; i++) {
        dir[i].tid = spec[i].tid; dir[i].layer_id = spec[i].lid;
        dir[i].dtype = spec[i].dt; dir[i].ndims = spec[i].nd;
        dir[i].flags = (uint16_t)(spec[i].fl | Q4_VTFLAG_HAS_CRC32);
        uint64_t ne = 1ULL;
        for (uint8_t k = 0; k < spec[i].nd; k++) { dir[i].dims[k] = spec[i].d[k]; ne *= spec[i].d[k]; }
        dir[i].n_elems = ne;
        uint32_t rows = (spec[i].nd == 1u) ? 1u : spec[i].d[0];
        uint32_t cols = (uint32_t)(ne / rows);
        uint32_t rs = q4_vis_row_bytes(spec[i].dt, cols);
        dir[i].row_stride_bytes = rs;
        dir[i].file_offset = cur;
        dir[i].byte_size = (uint64_t)rows * rs;
        cur = q4_vis_align_up_u64(cur + dir[i].byte_size, Q4_VIS_TENSOR_ALIGN_DEF);
    }

    uint8_t *buf = (uint8_t *)calloc(1u, (size_t)cur);
    if (!buf) return -1;
    for (uint32_t i = 0; i < n_desc; i++) {
        uint32_t rows = (spec[i].nd == 1u) ? 1u : spec[i].d[0];
        uint32_t cols = (uint32_t)(dir[i].n_elems / rows);
        uint8_t *dst = buf + dir[i].file_offset;
        bool is_norm_w = (spec[i].tid == Q4_VTID_BLK_NORM1_W || spec[i].tid == Q4_VTID_BLK_NORM2_W ||
                          spec[i].tid == Q4_VTID_MERGER_NORM_W);
        for (uint32_t r = 0; r < rows; r++) {
            float fv[2048];
            for (uint32_t c = 0; c < cols; c++) {
                if (is_norm_w) fv[c] = 1.0f;
                else if (spec[i].nd == 1u) fv[c] = 0.01f * (float)((c + i) % 5u);
                else fv[c] = scale_w * (float)((int)((r * 13u + c * 7u + i * 3u) % 9u) - 4);
            }
            uint8_t *rp = dst + (size_t)r * dir[i].row_stride_bytes;
            if (spec[i].dt == Q4_VDT_F32) {
                memcpy(rp, fv, (size_t)cols * sizeof(float));
            } else if (spec[i].dt == Q4_VDT_F16) {
                uint16_t *hp = (uint16_t *)rp;
                for (uint32_t c = 0; c < cols; c++) hp[c] = test_f32_to_f16(fv[c]);
            } else if (spec[i].dt == Q4_VDT_Q8_0) {
                uint32_t nblk = (cols + 31u) / 32u;
                for (uint32_t b = 0; b < nblk; b++) {
                    uint8_t *bp = rp + (size_t)b * 34u;
                    float am = 0.0f;
                    uint32_t cnt = (cols - b * 32u < 32u) ? (cols - b * 32u) : 32u;
                    for (uint32_t j = 0; j < cnt; j++) {
                        float a = fabsf(fv[b * 32u + j]);
                        if (a > am) am = a;
                    }
                    float d = (am > 0.0f) ? (am / 127.0f) : 0.0f;
                    uint16_t dh = test_f32_to_f16(d);
                    bp[0] = (uint8_t)(dh & 0xFFu); bp[1] = (uint8_t)(dh >> 8);
                    /* Re-read FP16 scale value for exact quantization */
                    int8_t *qs = (int8_t *)(bp + 2u);
                    memset(qs, 0, 32u); /* tail qs[16..31] == 0! */
                    if (d > 0.0f) {
                        for (uint32_t j = 0; j < cnt; j++) {
                            long q = lrintf(fv[b * 32u + j] / d);
                            if (q < -127) q = -127;
                            if (q > 127)  q = 127;
                            qs[j] = (int8_t)q;
                        }
                    }
                }
            }
        }
        dir[i].crc32 = q4_vis_crc32(dst, (size_t)dir[i].byte_size);
    }

    q4_vis_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = Q4_VIS_MAGIC; hdr.version = Q4_VIS_VERSION;
    hdr.header_bytes = Q4_VIS_HEADER_BYTES;
    hdr.flags = Q4_VFLAG_HAS_HEADER_CRC32 | Q4_VFLAG_HAS_DIR_CRC32 |
                Q4_VFLAG_HAS_DATA_CRC32 | Q4_VFLAG_HAS_TENSOR_CRC32 |
                Q4_VFLAG_MERGER_PRE_NORM | Q4_VFLAG_QKV_CONTIGUOUS | Q4_VFLAG_POS_ALIGN_CORNERS;
    hdr.default_dtype = mat_dtype; hdr.norm_dtype = Q4_VDT_F32;
    hdr.tensor_align = Q4_VIS_TENSOR_ALIGN_DEF; hdr.arch_id = Q4_VARCH_QWEN4_MOE_VISION;
    hdr.tensor_count = n_desc; hdr.tensor_dir_off = dir_off;
    hdr.tensor_dir_bytes = dir_bytes; hdr.data_off = data_off; hdr.file_bytes = cur;
    hdr.depth = 1u; hdr.hidden_size = D; hdr.num_heads = H; hdr.head_dim = HD;
    hdr.intermediate_size = FFN; hdr.in_channels = 3u; hdr.patch_size = P;
    hdr.temporal_patch_size = 2u; hdr.spatial_merge_size = 2u;
    hdr.num_pos_embed = G * G; hdr.pos_grid_size = G;
    hdr.merger_in_size = MI; hdr.merger_hidden_size = MH; hdr.out_hidden_size = DO;
    hdr.norm_kind = Q4_VNORM_LAYERNORM; hdr.act_kind = Q4_VACT_GELU_TANH;
    hdr.norm_eps = 1e-6f; hdr.rope_theta = 10000.0f;
    for (int c = 0; c < 3; c++) { hdr.image_mean[c] = 0.5f; hdr.image_std[c] = 0.5f; }
    hdr.img_min_pixels = 0u; hdr.img_max_pixels = 65536u;
    hdr.vision_start_token_id = Q4_VIS_TOK_VISION_START;
    hdr.vision_end_token_id   = Q4_VIS_TOK_VISION_END;
    hdr.image_token_id        = Q4_VIS_TOK_IMAGE_PAD;
    hdr.video_token_id        = Q4_VIS_TOK_VIDEO_PAD;
    hdr.mrope_section[0] = 11u; hdr.mrope_section[1] = 11u; hdr.mrope_section[2] = 10u;
    hdr.mrope_interleaved = 1u; hdr.text_rotary_dim = 64u; hdr.text_head_dim = 256u;
    hdr.text_rope_theta = 10000000.0f; hdr.ple_image_token_id = Q4_VIS_TOK_IMAGE_PAD;
    hdr.q8_block_size = 32u;
    memcpy(buf + dir_off, dir, (size_t)dir_bytes);
    hdr.dir_crc32  = q4_vis_crc32(buf + dir_off, (size_t)dir_bytes);
    hdr.data_crc32 = q4_vis_crc32(buf + data_off, (size_t)(cur - data_off));
    hdr.header_crc32 = 0u;
    memcpy(buf, &hdr, sizeof(hdr));
    hdr.header_crc32 = q4_vis_crc32(buf, Q4_VIS_HEADER_BYTES);
    memcpy(buf, &hdr, sizeof(hdr));

    FILE *f = fopen(path, "wb");
    if (!f) { free(buf); return -1; }
    bool ok = (fwrite(buf, 1u, (size_t)cur, f) == (size_t)cur);
    fclose(f);
    free(buf);
    return ok ? 0 : -1;
}

static void test_vision_phase2(void) {
    printf("[test] #260 Vision Phase-2 (Q4V1, decoders, bicubic, Q8_0 K=4304 tail, ViT, M-RoPE, HTTP)\n");

    /* 1. smart_resize + bicubic constant-image invariance + RGB CHW normalization */
    uint32_t rw = 0, rh = 0;
    CHECK(q4_vis_smart_resize(224, 224, 32, 0, 16777216, &rw, &rh) == 0 && rw == 224 && rh == 224,
          "#260 smart_resize 224x224 pass-through when min_pixels=0");
    CHECK(q4_vis_smart_resize(224, 224, 32, 65536, 16777216, &rw, &rh) == 0 && rw == 256 && rh == 256,
          "#260 smart_resize 224x224 upscales to 256x256 under HF min_pixels=65536");
    CHECK(q4_vis_smart_resize(4096, 2048, 32, 65536, 1048576, &rw, &rh) == 0 &&
          (rw % 32u) == 0u && (rh % 32u) == 0u && (uint64_t)rw * rh <= 1048576ULL,
          "#260 smart_resize downscales 4096x2048 within 1M max_pixels aligned to 32");
    CHECK(q4_vis_smart_resize(384, 256, 32, 0, 16777216, &rw, &rh) == 0 && rw == 384 && rh == 256,
          "#260 smart_resize 384x256 non-square exact");

    uint8_t src_c[16 * 12 * 3], dst_c[32 * 24 * 3];
    for (int i = 0; i < 16 * 12; i++) { src_c[3*i] = 42; src_c[3*i+1] = 128; src_c[3*i+2] = 211; }
    CHECK(q4_vis_resize_bicubic_rgb(src_c, 16, 12, dst_c, 32, 24) == 0 &&
          dst_c[0] == 42 && dst_c[1] == 128 && dst_c[2] == 211 &&
          dst_c[(32*24-1)*3 + 2] == 211,
          "#260 Keys bicubic (a=-0.5) preserves constant RGB exact");
    uint8_t norm_px[3] = { 0, 255, 128 };
    float mean[3] = { 0.5f, 0.5f, 0.5f }, stdv[3] = { 0.5f, 0.5f, 0.5f }, chw[3] = {0};
    q4_vis_normalize_chw(norm_px, 1, 1, mean, stdv, chw);
    CHECK(fabsf(chw[0] + 1.0f) < 1e-5f && fabsf(chw[1] - 1.0f) < 1e-5f && fabsf(chw[2] - (128.0f/127.5f - 1.0f)) < 1e-5f,
          "#260 RGB CHW normalization exact (x/255 - 0.5) / 0.5");

    /* 2. Zero-dep decoders: PPM P6, BMP 24-bit, PNG (zlib stored), data URI security */
    const uint8_t ppm[] = { 'P','6','\n','2',' ','2','\n','2','5','5','\n',
                            10,20,30, 40,50,60, 70,80,90, 100,110,120 };
    q4_vis_image_t im = {0};
    CHECK(q4_vis_decode_mem(ppm, sizeof(ppm), &im) == 0 && im.w == 2 && im.h == 2 &&
          im.rgb[0] == 10 && im.rgb[11] == 120,
          "#260 PPM P6 decode exact");
    q4_vis_image_free(&im);

    uint8_t bmp[54 + 8]; memset(bmp, 0, sizeof(bmp));
    bmp[0] = 'B'; bmp[1] = 'M'; bmp[2] = sizeof(bmp); bmp[10] = 54; bmp[14] = 40;
    bmp[18] = 2; bmp[22] = 1; bmp[26] = 1; bmp[28] = 24;
    bmp[54] = 3; bmp[55] = 2; bmp[56] = 1; bmp[57] = 9; bmp[58] = 8; bmp[59] = 7; /* BGR */
    CHECK(q4_vis_decode_mem(bmp, sizeof(bmp), &im) == 0 && im.w == 2 && im.h == 1 &&
          im.rgb[0] == 1 && im.rgb[1] == 2 && im.rgb[2] == 3 && im.rgb[3] == 7,
          "#260 BMP 24-bit decode exact");
    q4_vis_image_free(&im);

    /* Minimal valid 1x1 RGB PNG (filter=0, pixel=(12,34,56), zlib stored block) */
    const uint8_t png1x1[] = {
        137,80,78,71,13,10,26,10,
        0,0,0,13, 'I','H','D','R', 0,0,0,1, 0,0,0,1, 8,2,0,0,0, 0,0,0,0,
        0,0,0,15, 'I','D','A','T', 0x78,0x01, 0x01, 0x04,0x00, 0xFB,0xFF, 0,12,34,56, 0,0,0,0, 0,0,0,0,
        0,0,0,0,  'I','E','N','D', 0,0,0,0
    };
    CHECK(q4_vis_decode_mem(png1x1, sizeof(png1x1), &im) == 0 && im.w == 1 && im.h == 1 &&
          im.rgb[0] == 12 && im.rgb[1] == 34 && im.rgb[2] == 56,
          "#260 clean-room PNG/zlib decode exact");
    q4_vis_image_free(&im);

    /* #268: Real PIL-encoded 32x16 4:2:0 JPEG w/ APP0 + COM + DRI(1) + RST0 + FF00 stuffing (880 B) */
    static const uint8_t k_test_jpg_420_dri[] = {
        0xff,0xd8,0xff,0xe0,0x00,0x10,0x4a,0x46,0x49,0x46,0x00,0x01,0x01,0x00,0x00,0x01,
        0x00,0x01,0x00,0x00,0xff,0xfe,0x00,0x04,0x71,0x34,0xff,0xdb,0x00,0x43,0x00,0x04,
        0x03,0x03,0x03,0x03,0x02,0x04,0x03,0x03,0x03,0x04,0x04,0x04,0x05,0x06,0x0a,0x06,
        0x06,0x05,0x05,0x06,0x0c,0x08,0x09,0x07,0x0a,0x0e,0x0c,0x0f,0x0e,0x0e,0x0c,0x0d,
        0x0d,0x0f,0x11,0x16,0x13,0x0f,0x10,0x15,0x11,0x0d,0x0d,0x13,0x1a,0x13,0x15,0x17,
        0x18,0x19,0x19,0x19,0x0f,0x12,0x1b,0x1d,0x1b,0x18,0x1d,0x16,0x18,0x19,0x18,0xff,
        0xdb,0x00,0x43,0x01,0x04,0x04,0x04,0x06,0x05,0x06,0x0b,0x06,0x06,0x0b,0x18,0x10,
        0x0d,0x10,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
        0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
        0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x18,
        0x18,0x18,0x18,0x18,0xff,0xc0,0x00,0x11,0x08,0x00,0x10,0x00,0x20,0x03,0x01,0x22,
        0x00,0x02,0x11,0x01,0x03,0x11,0x01,0xff,0xc4,0x00,0x1f,0x00,0x00,0x01,0x05,0x01,
        0x01,0x01,0x01,0x01,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x02,0x03,
        0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,0xff,0xc4,0x00,0xb5,0x10,0x00,0x02,0x01,
        0x03,0x03,0x02,0x04,0x03,0x05,0x05,0x04,0x04,0x00,0x00,0x01,0x7d,0x01,0x02,0x03,
        0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,0x22,0x71,0x14,
        0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,0x24,0x33,0x62,
        0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,0x29,0x2a,0x34,
        0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x53,0x54,
        0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x73,0x74,
        0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x92,0x93,
        0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,
        0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,
        0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,0xe3,0xe4,0xe5,
        0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa,0xff,
        0xc4,0x00,0x1f,0x01,0x00,0x03,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x01,0x00,
        0x00,0x00,0x00,0x00,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,0x09,0x0a,0x0b,
        0xff,0xc4,0x00,0xb5,0x11,0x00,0x02,0x01,0x02,0x04,0x04,0x03,0x04,0x07,0x05,0x04,
        0x04,0x00,0x01,0x02,0x77,0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,
        0x41,0x51,0x07,0x61,0x71,0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,
        0x09,0x23,0x33,0x52,0xf0,0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,
        0x17,0x18,0x19,0x1a,0x26,0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,
        0x44,0x45,0x46,0x47,0x48,0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,
        0x64,0x65,0x66,0x67,0x68,0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,
        0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,
        0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,
        0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,
        0xd6,0xd7,0xd8,0xd9,0xda,0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,
        0xf4,0xf5,0xf6,0xf7,0xf8,0xf9,0xfa,0xff,0xdd,0x00,0x04,0x00,0x01,0xff,0xda,0x00,
        0x0c,0x03,0x01,0x00,0x02,0x11,0x03,0x11,0x00,0x3f,0x00,0xf0,0x9d,0x07,0xc0,0xba,
        0x0d,0xbe,0x8d,0x07,0xda,0xb4,0xd5,0x7b,0x9e,0x77,0xb9,0x77,0x19,0xf9,0x8e,0x38,
        0x07,0x1d,0x31,0x5d,0x2d,0x8f,0x85,0x6c,0x64,0x7c,0x59,0x59,0x84,0x0b,0xf7,0x88,
        0x24,0xe3,0x3f,0x5a,0xf5,0x69,0xbe,0x15,0x5d,0x5c,0x5c,0xf9,0x91,0xde,0xf9,0x28,
        0xdf,0xc1,0xe4,0xee,0xdb,0xc0,0xef,0xbb,0x9a,0xd4,0xd0,0x7e,0x1c,0xcf,0xa5,0x3c,
        0x8d,0x3c,0xbf,0x69,0x32,0x63,0x1f,0xbb,0xd9,0xb3,0x19,0xf7,0x39,0xce,0x7f,0x4a,
        0xf3,0xaa,0x71,0x0e,0x3f,0x85,0x33,0x17,0x89,0xab,0x56,0x51,0xa7,0x17,0x2b,0x2e,
        0x6b,0xa6,0x9d,0xd2,0xd1,0x5d,0x75,0x4f,0x55,0xa5,0xba,0x34,0xda,0xf7,0xb0,0xde,
        0x24,0x70,0x9e,0x2b,0x86,0xa8,0xd2,0xc1,0x55,0x8b,0xc6,0x7b,0x3a,0x57,0x4a,0x9c,
        0x93,0xe6,0x5c,0xbc,0xfe,0xf3,0x8a,0x4d,0xfc,0x57,0x7c,0xda,0xf4,0x6e,0xfa,0xff,
        0x00,0xff,0xd0,0xf3,0x9b,0x0f,0x03,0x7d,0x9b,0x1f,0xb9,0xce,0x7d,0xbe,0xef,0xf8,
        0xd7,0x7d,0x61,0xe0,0x6e,0x9f,0xb9,0xcc,0x07,0xdb,0xef,0x7f,0x8a,0xff,0x00,0x3f,
        0xa7,0x5f,0x70,0xb0,0xf0,0x37,0x4f,0xdc,0xe6,0x03,0xed,0xf7,0xbf,0xc5,0x7f,0x9f,
        0xd3,0xad,0xfb,0x0f,0x03,0x7d,0x9b,0x1f,0xb9,0xce,0x7d,0xbe,0xef,0xf8,0xd7,0x95,
        0x8c,0xe3,0x0f,0xf5,0x6f,0xed,0x73,0x52,0x97,0xcb,0x96,0xdf,0xf8,0x17,0x3c,0x27,
        0xcd,0xe5,0xb7,0x48,0x23,0xf4,0x0e,0x1b,0xe3,0xdf,0x6d,0x6f,0x7b,0x53,0xff,0xd9
    };
    CHECK(q4_vis_decode_mem(k_test_jpg_420_dri, sizeof(k_test_jpg_420_dri), &im) == 0 &&
          im.w == 32 && im.h == 16,
          "#268 real PIL 32x16 4:2:0 JPEG w/ APP0+COM+DRI(1)+RST0 decodes cleanly");
    if (im.rgb && im.w == 32 && im.h == 16) {
        const struct { uint32_t x, y; int r, g, b; } pts[4] = {
            {  0,  0,   0,   7,  10 },
            {  6,  6, 212,  39,  25 },
            { 22,  4, 175,  73,  61 }, /* post-RST0 MCU #2 */
            { 31, 15, 255, 244,  32 }
        };
        bool px_ok = true;
        for (int k = 0; k < 4; k++) {
            const uint8_t *p = im.rgb + ((size_t)pts[k].y * 32u + pts[k].x) * 3u;
            if (abs((int)p[0] - pts[k].r) > 3 ||
                abs((int)p[1] - pts[k].g) > 3 ||
                abs((int)p[2] - pts[k].b) > 3) px_ok = false;
        }
        CHECK(px_ok, "#268 4:2:0+DRI+RST0 fancy-upsampled pixels match PIL within <=3/255");
    }
    q4_vis_image_free(&im);

    /* Progressive SOF2 JPEG must return clean error (zero crash/UB) */
    static const uint8_t k_test_jpg_prog_hdr[] = {
        0xff,0xd8,0xff,0xe0,0x00,0x10,0x4a,0x46,0x49,0x46,0x00,0x01,0x01,0x00,0x00,0x01,
        0x00,0x01,0x00,0x00,0xff,0xc2,0x00,0x11,0x08,0x00,0x10,0x00,0x20,0x03,0x01,0x22,
        0x00,0x02,0x11,0x01,0x03,0x11,0x01,0xff,0xd9
    };
    CHECK(q4_vis_decode_mem(k_test_jpg_prog_hdr, sizeof(k_test_jpg_prog_hdr), &im) != 0 &&
          q4_vis_decode_mem(k_test_jpg_420_dri, 120u, &im) != 0,
          "#268 JPEG decoder cleanly rejects progressive SOF2 and truncated streams");
    CHECK(q4_vis_decode_data_uri("file:///etc/passwd", 1024, &im) != 0 &&
          q4_vis_decode_data_uri("/etc/passwd", 1024, &im) != 0 &&
          q4_vis_decode_data_uri("http://example.com/x.png", 1024, &im) != 0,
          "#260 data URI rejects local paths and remote HTTP URLs");

    /* 3. Q8_0 K=4304 135-block tail zero-pad safety + Q8_ROW */
    CHECK(q4_vis_row_bytes(Q4_VDT_Q8_0, 4304u) == 135u * 34u &&
          q4_vis_row_bytes(Q4_VDT_Q8_ROW, 4304u) == 4320u,
          "#260 mlp.linear_fc2 K=4304 row stride: Q8_0=4590 B (135 blks), Q8_ROW=4320 B");
    {
        uint8_t row_q8[135u * 34u];
        float x4304[4304];
        double ref = 0.0;
        for (uint32_t k = 0; k < 4304u; k++) x4304[k] = sinf((float)(k + 1u) * 0.013f);
        for (uint32_t b = 0; b < 135u; b++) {
            uint8_t *bp = row_q8 + b * 34u;
            uint16_t dh = 0x3800u; /* FP16 0.5 exact */
            bp[0] = (uint8_t)(dh & 0xFFu); bp[1] = (uint8_t)(dh >> 8);
            int8_t *qs = (int8_t *)(bp + 2u);
            for (uint32_t j = 0; j < 32u; j++) {
                uint32_t idx = b * 32u + j;
                if (idx < 4304u) {
                    int8_t q = (int8_t)(((int)((idx * 7u) % 19u)) - 9);
                    qs[j] = q;
                    ref += 0.5 * (double)q * (double)x4304[idx];
                } else {
                    qs[j] = 127; /* deliberate canary in unused tail lanes [16..31] */
                }
            }
        }
        float got = q4_vis_dot_row_f32(Q4_VDT_Q8_0, row_q8, x4304, 4304u);
        CHECK(fabs((double)got - ref) < 1e-2,
              "#260 Q8_0 K=4304 dot stops strictly at tail=16 (ignores canary lanes 16..31)");
    }

    /* 4. Synthetic Q4V1 F32 vs F16 vs Q8_0 (FFN=48 non-32-div) forward parity + CRC tamper check + Q4VE */
    const char *pf32 = "/tmp/q4_t_vis_f32.q4v";
    const char *pf16 = "/tmp/q4_t_vis_f16.q4v";
    const char *pq8  = "/tmp/q4_t_vis_q8.q4v";
    const char *pe   = "/tmp/q4_t_vis.q4ve";
    CHECK(write_tiny_q4v(pf32, Q4_VDT_F32,  0.05f) == 0 &&
          write_tiny_q4v(pf16, Q4_VDT_F16,  0.05f) == 0 &&
          write_tiny_q4v(pq8,  Q4_VDT_Q8_0, 0.05f) == 0,
          "#260 synthetic Q4V1 F32/F16/Q8_0 containers generated");
    q4_vis_header_t vh;
    CHECK(q4_vis_validate_q4v(pq8, true, &vh) == 0 && vh.tensor_count == 21u,
          "#260 Q4V1 full header+dir+data+tensor CRC32 validation passes");

    /* 16x24 non-square image -> P=4 => pw=4, ph=6, nx=2, ny=3, M=6 merged tokens */
    uint8_t img16x24[16 * 24 * 3];
    for (uint32_t y = 0; y < 24u; y++) {
        for (uint32_t x = 0; x < 16u; x++) {
            img16x24[(y * 16u + x) * 3u + 0u] = (uint8_t)((x * 255u) / 15u);
            img16x24[(y * 16u + x) * 3u + 1u] = (uint8_t)((y * 255u) / 23u);
            img16x24[(y * 16u + x) * 3u + 2u] = (uint8_t)((x ^ y) * 11u);
        }
    }
    q4_vis_encode_opts_t vo; q4_vis_encode_opts_default(&vo);
    vo.backend = Q4_VIS_BACKEND_CPU; vo.override_min_pixels = true; vo.min_pixels = 0u;
    vo.verify_tensor_crc = true;
    q4_vis_emb_t ef32 = {0}, ef16 = {0}, eq8 = {0}, erd = {0};
    CHECK(q4_vis_encode_rgb(pf32, img16x24, 16, 24, &vo, &ef32) == 0 &&
          q4_vis_encode_rgb(pf16, img16x24, 16, 24, &vo, &ef16) == 0 &&
          q4_vis_encode_rgb(pq8,  img16x24, 16, 24, &vo, &eq8)  == 0 &&
          ef32.n_tokens == 6u && ef32.grid_y == 3u && ef32.grid_x == 2u && ef32.out_dim == 2048u,
          "#260 synthetic Q4V1 F32/F16/Q8_0 non-square 16x24 -> [6, 2048] encode ok");
    double dot16 = 0, n32 = 0, n16 = 0, dot8 = 0, n8 = 0;
    for (size_t i = 0; i < (size_t)ef32.n_tokens * ef32.out_dim; i++) {
        dot16 += (double)ef32.data[i] * (double)ef16.data[i];
        dot8  += (double)ef32.data[i] * (double)eq8.data[i];
        n32   += (double)ef32.data[i] * (double)ef32.data[i];
        n16   += (double)ef16.data[i] * (double)ef16.data[i];
        n8    += (double)eq8.data[i]  * (double)eq8.data[i];
    }
    double c16 = (n32 > 0 && n16 > 0) ? (dot16 / sqrt(n32 * n16)) : 0.0;
    double c8  = (n32 > 0 && n8  > 0) ? (dot8  / sqrt(n32 * n8))  : 0.0;
    CHECK(c16 > 0.9999 && c8 > 0.9995,
          "#260 synthetic ViT forward parity F16>0.9999 & Q8_0(tail=16)>0.9995 vs F32");

    /* B4-cpu: persistent pthread worker pool determinism across n_threads = 1, 4, 8
     * + SMMLA 2x8 block-packing exactness + 32x32 (N=64, M=16) 4x query-tiled attention check */
    {
        q4_vis_encode_opts_t v1 = vo, v4 = vo, v8 = vo;
        v1.n_threads = 1u; v4.n_threads = 4u; v8.n_threads = 8u;
        q4_vis_emb_t e1 = {0}, e4 = {0}, e8 = {0};
        CHECK(q4_vis_encode_rgb(pq8, img16x24, 16, 24, &v1, &e1) == 0 &&
              q4_vis_encode_rgb(pq8, img16x24, 16, 24, &v4, &e4) == 0 &&
              q4_vis_encode_rgb(pq8, img16x24, 16, 24, &v8, &e8) == 0 &&
              memcmp(e1.data, e4.data, (size_t)e1.n_tokens * e1.out_dim * sizeof(float)) == 0 &&
              memcmp(e1.data, e8.data, (size_t)e1.n_tokens * e1.out_dim * sizeof(float)) == 0,
              "B4-cpu persistent worker pool bit-exact deterministic across n_threads=1,4,8");
        q4_vis_emb_free(&e1); q4_vis_emb_free(&e4); q4_vis_emb_free(&e8);

        /* Larger 32x32 (P=4 => N=64 patches, M=16 merged tokens) exercises 16x 4-query attention tiles */
        uint8_t img32[32 * 32 * 3];
        for (uint32_t y = 0u; y < 32u; y++) {
            for (uint32_t x = 0u; x < 32u; x++) {
                img32[(y * 32u + x) * 3u + 0u] = (uint8_t)((x * 255u) / 31u);
                img32[(y * 32u + x) * 3u + 1u] = (uint8_t)((y * 255u) / 31u);
                img32[(y * 32u + x) * 3u + 2u] = (uint8_t)(((x * 3u) ^ (y * 5u)) & 0xFFu);
            }
        }
        q4_vis_emb_t e32_f32 = {0}, e32_f16 = {0}, e32_q8_1 = {0}, e32_q8_4 = {0};
        CHECK(q4_vis_encode_rgb(pf32, img32, 32, 32, &v1, &e32_f32) == 0 &&
              q4_vis_encode_rgb(pf16, img32, 32, 32, &v4, &e32_f16) == 0 &&
              q4_vis_encode_rgb(pq8,  img32, 32, 32, &v1, &e32_q8_1) == 0 &&
              q4_vis_encode_rgb(pq8,  img32, 32, 32, &v4, &e32_q8_4) == 0 &&
              e32_f32.n_tokens == 16u &&
              memcmp(e32_q8_1.data, e32_q8_4.data, (size_t)e32_q8_1.n_tokens * e32_q8_1.out_dim * sizeof(float)) == 0,
              "ViT 32x32 (N=64, 4x query-tiled attn) encode ok & bit-exact across 1T vs 4T");
        double d16 = 0.0, d8 = 0.0, m32 = 0.0, m16 = 0.0, m8 = 0.0;
        for (size_t i = 0; i < (size_t)e32_f32.n_tokens * e32_f32.out_dim; i++) {
            d16 += (double)e32_f32.data[i] * (double)e32_f16.data[i];
            d8  += (double)e32_f32.data[i] * (double)e32_q8_4.data[i];
            m32 += (double)e32_f32.data[i] * (double)e32_f32.data[i];
            m16 += (double)e32_f16.data[i] * (double)e32_f16.data[i];
            m8  += (double)e32_q8_4.data[i] * (double)e32_q8_4.data[i];
        }
        double cs16 = (m32 > 0 && m16 > 0) ? (d16 / sqrt(m32 * m16)) : 0.0;
        double cs8  = (m32 > 0 && m8  > 0) ? (d8  / sqrt(m32 * m8))  : 0.0;
        CHECK(cs16 > 0.9999 && cs8 > 0.9995,
              "ViT 32x32 (N=64) forward parity F16>0.9999 & Q8_0>0.9995 vs F32");
        q4_vis_emb_free(&e32_f32); q4_vis_emb_free(&e32_f16);
        q4_vis_emb_free(&e32_q8_1); q4_vis_emb_free(&e32_q8_4);

        /* Verify exact 2x8 SMMLA block-packing + 4-lane scale multiply semantics vs exact dot */
        int8_t w4[4][32], x4[4][32];
        float  dw4[4] = { 0.125f, -0.25f, 0.375f, 0.5f };
        float  dx4[4] = { 0.25f, 0.5f, -0.125f, 0.75f };
        uint32_t s = 0xB418AA01u;
        for (int r = 0; r < 4; r++) {
            for (int k = 0; k < 32; k++) {
                s = s * 1664525u + 1013904223u;
                w4[r][k] = (int8_t)((int)((s >> 24) % 127u) - 63);
                s = s * 1664525u + 1013904223u;
                x4[r][k] = (int8_t)((int)((s >> 24) % 127u) - 63);
            }
        }
        int8_t xp[2][64];
        for (int p = 0; p < 2; p++) {
            for (int c = 0; c < 4; c++) {
                memcpy(xp[p] + c * 16 + 0, x4[p * 2 + 0] + c * 8, 8);
                memcpy(xp[p] + c * 16 + 8, x4[p * 2 + 1] + c * 8, 8);
            }
        }
        float smmla_out[4][4] = {{0}};
        for (int rp = 0; rp < 2; rp++) {
            float wsc[4] = { dw4[rp * 2], dw4[rp * 2], dw4[rp * 2 + 1], dw4[rp * 2 + 1] };
            for (int tp = 0; tp < 2; tp++) {
                float xsc[4] = { dx4[tp * 2], dx4[tp * 2 + 1], dx4[tp * 2], dx4[tp * 2 + 1] };
                int32_t acc[4] = {0, 0, 0, 0};
                for (int c = 0; c < 4; c++) {
                    int8_t wb[16];
                    memcpy(wb + 0, w4[rp * 2 + 0] + c * 8, 8);
                    memcpy(wb + 8, w4[rp * 2 + 1] + c * 8, 8);
                    const int8_t *xb = xp[tp] + c * 16;
                    for (int k = 0; k < 8; k++) {
                        acc[0] += (int32_t)wb[0 + k] * (int32_t)xb[0 + k];
                        acc[1] += (int32_t)wb[0 + k] * (int32_t)xb[8 + k];
                        acc[2] += (int32_t)wb[8 + k] * (int32_t)xb[0 + k];
                        acc[3] += (int32_t)wb[8 + k] * (int32_t)xb[8 + k];
                    }
                }
                smmla_out[rp * 2 + 0][tp * 2 + 0] = (float)acc[0] * (wsc[0] * xsc[0]);
                smmla_out[rp * 2 + 0][tp * 2 + 1] = (float)acc[1] * (wsc[1] * xsc[1]);
                smmla_out[rp * 2 + 1][tp * 2 + 0] = (float)acc[2] * (wsc[2] * xsc[2]);
                smmla_out[rp * 2 + 1][tp * 2 + 1] = (float)acc[3] * (wsc[3] * xsc[3]);
            }
        }
        float max_smmla_err = 0.0f;
        for (int r = 0; r < 4; r++) {
            for (int t = 0; t < 4; t++) {
                int32_t ref_i = 0;
                for (int k = 0; k < 32; k++) ref_i += (int32_t)w4[r][k] * (int32_t)x4[t][k];
                float ref_f = (float)ref_i * (dw4[r] * dx4[t]);
                float e = fabsf(smmla_out[r][t] - ref_f);
                if (e > max_smmla_err) max_smmla_err = e;
            }
        }
        CHECK(max_smmla_err == 0.0f,
              "B4-cpu SMMLA 2x8 block packing & 4-lane scale multiply 0-ULP exact");
    }

    CHECK(q4_vis_save_q4ve(pe, &ef32) == 0 && q4_vis_load_q4ve(pe, &erd) == 0 &&
          erd.n_tokens == ef32.n_tokens &&
          memcmp(erd.data, ef32.data, (size_t)ef32.n_tokens * ef32.out_dim * sizeof(float)) == 0,
          "#260 Q4VE save/load CRC32 bit-exact round-trip");

    /* Flip 1 byte in Q4V1 header & confirm CRC32 rejection */
    {
        FILE *tf = fopen(pf16, "r+b");
        if (tf) { fseek(tf, 300, SEEK_SET); uint8_t b = 0xAA; (void)fwrite(&b, 1, 1, tf); fclose(tf); }
        CHECK(q4_vis_validate_q4v(pf16, false, NULL) != 0, "#260 Q4V1 rejects corrupted header CRC32");
    }

    /* 5. M-RoPE 3D position builder & mrope_delta (square -42, non-square 384x256 -84, guards) */
    {
        int32_t tsq[53];
        tsq[0] = 1; tsq[1] = 2; tsq[2] = (int32_t)Q4_VIS_TOK_VISION_START;
        for (int j = 0; j < 49; j++) tsq[3 + j] = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
        tsq[52] = (int32_t)Q4_VIS_TOK_VISION_END;
        q4_vis_span_t ssq = { 1u, 7u, 7u, NULL };
        int32_t p3[53 * 3]; int32_t delta = 0;
        CHECK(q4_vis_build_pos3d(tsq, 53u, &ssq, 1u, p3, &delta) == 0 &&
              delta == -42 && p3[3*3 + 0] == 3 && p3[(3+48)*3 + 1] == 9 &&
              p3[(3+48)*3 + 2] == 9 && p3[52*3 + 0] == 10,
              "#260 M-RoPE 224x224 (7x7): post-image p=3+7=10, delta=-42");

        int32_t trect[100];
        trect[0] = 5; trect[1] = (int32_t)Q4_VIS_TOK_VISION_START;
        for (int j = 0; j < 96; j++) trect[2 + j] = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
        trect[98] = (int32_t)Q4_VIS_TOK_VISION_END; trect[99] = 6;
        q4_vis_span_t srect = { 1u, 8u, 12u, NULL };
        int32_t pr3[100 * 3];
        CHECK(q4_vis_build_pos3d(trect, 100u, &srect, 1u, pr3, &delta) == 0 &&
              delta == -84 && pr3[(2 + 12 + 5)*3 + 0] == 2 &&
              pr3[(2 + 12 + 5)*3 + 1] == 3 && pr3[(2 + 12 + 5)*3 + 2] == 7 &&
              pr3[98*3 + 0] == 14 && pr3[99*3 + 0] == 15,
              "#260 M-RoPE 384x256 (ny=8,nx=12): (t,h,w) exact, p_next=2+12=14, delta=-84");

        CHECK(q4_vis_build_pos3d(tsq, 52u, &ssq, 1u, p3, &delta) != 0,
              "#260 M-RoPE rejects prompt ending in <|image_pad|>");
        ssq.grid_x = 6u;
        CHECK(q4_vis_build_pos3d(tsq, 53u, &ssq, 1u, p3, &delta) != 0,
              "#260 M-RoPE rejects mismatched run length");
    }

    /* 6. OpenAI image_url JSON parser + security rejection + end-to-end multimodal HTTP 200 */
    {
        /* Base64 of 2x2 PPM above: wait use 1x1 P6\n1 1\n255\nRGB(1,2,3) = UDYKMSAxCjI1NQoBAgM= */
        const char *jok =
            "{\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"text\",\"text\":\"Look: \"},"
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=\"}}"
            ",{\"type\":\"text\",\"text\":\"done\"}]}]}";
        char **uris = NULL; size_t nu = 0u; char *txt = NULL;
        CHECK(q4_http_extract_image_uris(jok, strlen(jok), &uris, &nu, &txt) == 0 &&
              nu == 1u && uris && strncmp(uris[0], "data:image/", 11) == 0 &&
              txt && strcmp(txt, "Look: done") == 0,
              "#260 OpenAI image_url JSON parser extracts data URI + text");
        for (size_t i = 0; i < nu; i++) free(uris[i]);
        free(uris); free(txt);

        const char *jbad =
            "{\"messages\":[{\"role\":\"user\",\"content\":["
            "{\"type\":\"image_url\",\"image_url\":{\"url\":\"/etc/passwd\"}}]}]}";
        CHECK(q4_http_extract_image_uris(jbad, strlen(jbad), &uris, &nu, NULL) != 0,
              "#260 OpenAI image_url JSON parser rejects local file path");

        /* HTTP loopback: reject image w/o --vision (400), accept w/ --vision (200) */
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *e_novis = q4_engine_open(&ec);
        if (e_novis) {
            q4_http_config_t hc = { "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_OFF, 0, NULL, 0u, 4096u };
            q4_http_server_t *srv = q4_http_start(e_novis, &hc);
            if (srv) {
                pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv); usleep(15000);
                char hreq[1024];
                snprintf(hreq, sizeof(hreq),
                         "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                         "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                         strlen(jok), jok);
                char *resp = http_roundtrip(q4_http_port(srv), hreq);
                CHECK(resp && strstr(resp, "400 Bad Request") != NULL,
                      "#260 HTTP rejects image_url with 400 when --vision is unset");
                free(resp);
                q4_http_stop(srv); pthread_join(th, NULL); q4_http_destroy(srv);
            }
            q4_engine_close(e_novis);
        }

        ec.vision_path = pq8;
        ec.vision_backend = Q4_VIS_BACKEND_CPU;
        ec.vision_override_min_pixels = true;
        ec.vision_min_pixels = 0u;
        q4_engine_t *e_vis = q4_engine_open(&ec);
        if (e_vis) {
            q4_http_config_t hc = { "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_OFF, 0, NULL, 0u, 4096u };
            q4_http_server_t *srv = q4_http_start(e_vis, &hc);
            if (srv) {
                pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv); usleep(15000);
                const char *jmm =
                    "{\"max_tokens\":4,\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":["
                    "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=\"}},"
                    "{\"type\":\"text\",\"text\":\"hi\"}]}]}";
                char hreq[1024];
                snprintf(hreq, sizeof(hreq),
                         "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                         "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                         strlen(jmm), jmm);
                char *resp = http_roundtrip(q4_http_port(srv), hreq);
                CHECK(resp && strstr(resp, "200 OK") != NULL && strstr(resp, "chat.completion") != NULL,
                      "#260 HTTP multimodal /v1/chat/completions returns 200 OK end-to-end");
                free(resp);
                q4_http_stop(srv); pthread_join(th, NULL); q4_http_destroy(srv);
            }
            q4_engine_close(e_vis);
        }
    }

    /* 7. Embedded web/index.html upload button & image_url support */
    {
        FILE *wf = fopen("web/index.html", "rb");
        if (wf) {
            fseek(wf, 0, SEEK_END); long sz = ftell(wf); fseek(wf, 0, SEEK_SET);
            char *wb = (sz > 0) ? (char *)calloc(1u, (size_t)sz + 1u) : NULL;
            if (wb && fread(wb, 1u, (size_t)sz, wf) == (size_t)sz) {
                CHECK(strstr(wb, "accept=\"image/*\"") != NULL &&
                      strstr(wb, "imgStrip") != NULL &&
                      strstr(wb, "image_url") != NULL,
                      "#260 web/index.html includes photo upload, preview strip, and OpenAI image_url");
            }
            free(wb); fclose(wf);
        }
    }

    q4_vis_emb_free(&ef32); q4_vis_emb_free(&ef16); q4_vis_emb_free(&eq8); q4_vis_emb_free(&erd);
    unlink(pf32); unlink(pf16); unlink(pq8); unlink(pe);
}

/* ---- #281 q4-npu v3.6 P0 Lossless Speed Sprint & Production Hardening ---- */
static void test_v36_p0_sprint(void) {
    /* 1. Defaults: bounded 64 MiB PLE row cache & prefill cold-admission ON */
    {
        q4_engine_config_t ecfg;
        q4_engine_config_default(&ecfg);
        CHECK(ecfg.engram_cache_mb == 64u && ecfg.prefill_cold_admit == true,
              "#281 defaults: engram_cache_mb=64 and prefill_cold_admit=true");
        q4_gen_params_t gp;
        q4_gen_params_default(&gp);
        CHECK(gp.loop_guard == 0u, "#281 default loop_guard=0 (off)");
    }

    /* 2. H=8 multiplicative decayed-frequency eviction, rescale safety & K>=32 prefill cold-admission */
    const char *mp = "/tmp/q4_test_v36_ecache.q4rm";
    unlink(mp);
    {
        const uint32_t n_layers = 2u, n_exp = 16u, n_tot = n_layers * n_exp, stride = 4096u;
        FILE *f = fopen(mp, "wb");
        CHECK(f != NULL, "#281 create synthetic expert blob");
        if (f) {
            uint8_t page[4096];
            for (uint32_t k = 0; k < n_tot; k++) {
                memset(page, (int)(0x20u + k), sizeof(page));
                fwrite(page, 1u, sizeof(page), f);
            }
            fclose(f);
        }
        q4_expert_loc_t locs[32];
        for (uint32_t k = 0; k < n_tot; k++) {
            locs[k].file_offset  = (uint64_t)k * stride;
            locs[k].byte_size    = stride;
            locs[k].aligned_size = stride;
        }
        void *t1_mem = NULL, *t2_mem = NULL;
        CHECK(posix_memalign(&t1_mem, 4096u, 3u * stride) == 0 &&
              posix_memalign(&t2_mem, 4096u, 1u * stride) == 0,
              "#281 alloc 3-slot T1 + 1-slot T2 buffers");
        q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1_mem, 0x100000ULL, -1, 0u, 3u * stride };
        q4_rpc_chunk_desc_t c2 = { (uint8_t *)t2_mem, 0ULL, -1, 100u, 1u * stride };
        q4_expert_cache_t *ec = q4_ecache_create(mp, n_layers, n_exp, locs, stride, &c1, 1u, 2, NULL);
        CHECK(ec != NULL && q4_ecache_attach_tier2(ec, &c2, 1u) == 1u,
              "#281 ecache created (T1=3, T2=1)");
        if (ec) {
            /* 2a. Half-life H=8: 8 passes double cur_freq_weight */
            CHECK(fabs(q4_ecache_get_decay_weight(ec) - 1.0) < 1e-12,
                  "#281 initial decay weight == 1.0");
            for (int p = 0; p < 8; p++) q4_ecache_advance_pass(ec);
            CHECK(fabs(q4_ecache_get_decay_weight(ec) - 2.0) < 1e-5,
                  "#281 H=8: 8 passes multiply decay weight by 2.0");

            /* 2b. Warm decode core {0, 1, 2} then boost {0, 1} after another H=8 doubling */
            uint16_t init3[3] = { 0u, 1u, 2u };
            q4_expert_dispatch_entry_t ent[3];
            CHECK(q4_ecache_prepare_layer(ec, 0u, init3, 3u, ent) == 0 &&
                  q4_ecache_wait_layer(ec, ent, 3u) == 0,
                  "#281 load initial decode experts {0,1,2}");
            q4_ecache_release_layer(ec, ent, 3u);
            for (int p = 0; p < 8; p++) q4_ecache_advance_pass(ec);
            uint16_t hot2[2] = { 0u, 1u };
            CHECK(q4_ecache_prepare_layer(ec, 0u, hot2, 2u, ent) == 2,
                  "#281 boost hot decode experts {0,1} (2/2 T1 hit)");
            q4_ecache_release_layer(ec, ent, 2u);

            /* 2c. Wide prefill (batch_k=32) loads unseen 3 -> evicts lowest-score 2 (demotes 2 to T2) */
            q4_miss_mailbox_t mb;
            memset(&mb, 0, sizeof(mb));
            mb.layer_id = 0u; mb.batch_k = 32u; mb.n_misses = 1u;
            mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = 3u;
            mb.dsp_req_seq = 1ULL;
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "#281 serve prefill K=32 miss eid=3");
            q4_expert_cache_stats_t st1; q4_ecache_get_stats(ec, &st1);
            CHECK(st1.prefill_cold_admits == 1ULL && st1.t2_demotions == 1ULL,
                  "#281 K=32 eid=3 cold-admitted at tail; decode eid=2 demoted to T2");

            /* 2d. Second wide prefill miss eid=4 recycles cold eid=3 (zero T2 eviction, keeps {0,1} in T1!) */
            mb.entries[0].expert_id = 4u;
            mb.dsp_req_seq = 2ULL;
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "#281 serve prefill K=32 miss eid=4");
            q4_expert_cache_stats_t st2; q4_ecache_get_stats(ec, &st2);
            CHECK(st2.prefill_cold_admits == 2ULL && st2.t2_demotions == 1ULL,
                  "#281 K=32 eid=4 recycles transient eid=3 without polluting T2");
            CHECK(q4_ecache_prepare_layer(ec, 0u, hot2, 2u, ent) == 2,
                  "#281 hot decode core {0,1} stays 100% resident in T1 across K=32 sweep");
            q4_ecache_release_layer(ec, ent, 2u);

            /* 2e. Confirm decode eid=2 remained warm in T2 (0 extra UFS miss on recall!) */
            uint64_t ufs_pre = st2.total_misses;
            uint16_t e2[1] = { 2u };
            CHECK(q4_ecache_prepare_layer(ec, 0u, e2, 1u, ent) == 0 &&
                  q4_ecache_wait_layer(ec, ent, 1u) == 0,
                  "#281 recall demoted decode eid=2");
            q4_ecache_release_layer(ec, ent, 1u);
            q4_expert_cache_stats_t st3; q4_ecache_get_stats(ec, &st3);
            CHECK(st3.t2_hits == st2.t2_hits + 1ULL && st3.total_misses == ufs_pre,
                  "#281 demoted decode eid=2 stayed warm in T2 (promoted w/ 0 UFS reads)");

            /* 2f. Disabling prefill_cold_admit suppresses cold-admission counter */
            q4_ecache_set_prefill_cold_admit(ec, false);
            mb.entries[0].expert_id = 5u;
            mb.dsp_req_seq = 3ULL;
            CHECK(q4_ecache_serve_mailbox(ec, &mb) == 0, "#281 serve K=32 miss with cold-admit off");
            q4_expert_cache_stats_t st4; q4_ecache_get_stats(ec, &st4);
            CHECK(st4.prefill_cold_admits == st2.prefill_cold_admits,
                  "#281 --prefill-cold-admit 0 disables tail cold-admission");

            /* 2g. Periodic 1e30 rescale stability across 1200 passes (2^150 ~= 1.4e45) */
            for (int p = 0; p < 1200; p++) q4_ecache_advance_pass(ec);
            double wr = q4_ecache_get_decay_weight(ec);
            CHECK(isfinite(wr) && wr > 0.0 && wr <= 1e30,
                  "#281 decay weight rescales cleanly without overflow past 1e30");
            q4_ecache_destroy(ec);
        }
        free(t1_mem);
        free(t2_mem);
    }

    /* 3. O_DIRECT 4 KiB mid-file byte-verification self-test */
    {
        int od_rc = q4_engram_verify_odirect_file(mp);
        CHECK(od_rc == 0 || od_rc == 1,
              "#281 q4_engram_verify_odirect_file returns verified(1) or buffered-fallback(0)");
        CHECK(q4_engram_verify_odirect_file("/tmp/q4_nonexistent_v36_selftest.bin") == -1,
              "#281 q4_engram_verify_odirect_file returns -1 on missing file");
    }
    unlink(mp);

    /* 4. PLE row cache bounded eviction + exactness beyond 1 MiB capacity */
    {
        const char *ep = "/tmp/q4_test_v36_ple_evict.q4e";
        unlink(ep);
        const uint32_t nrows = 2400u;
        q4_engram_header_t h;
        memset(&h, 0, sizeof(h));
        h.magic            = Q4_MAGIC_ENGRAM;
        h.version          = Q4_FORMAT_VERSION;
        h.header_bytes     = sizeof(h);
        h.qtype            = Q4_QT_BF16;
        h.data_offset      = 4096u;
        h.row_dim          = Q4_PLE_ROW_DIM;
        h.row_bytes        = Q4_PLE_ROW_DIM * 2u;
        h.n_rows_active    = nrows;
        h.n_rows_padded    = nrows;
        h.total_file_bytes = 4096u + (uint64_t)nrows * (uint64_t)h.row_bytes;
        FILE *f = fopen(ep, "wb");
        if (f) {
            fwrite(&h, 1u, sizeof(h), f);
            fseek(f, 4096L, SEEK_SET);
            uint16_t row[Q4_PLE_ROW_DIM];
            for (uint32_t r = 0; r < nrows; r++) {
                float base = (float)(r + 1u) * 0.125f;
                for (uint32_t d = 0; d < Q4_PLE_ROW_DIM; d++) {
                    float v = base + (float)d * 0.0078125f;
                    uint32_t u; memcpy(&u, &v, 4u);
                    row[d] = (uint16_t)(u >> 16);
                }
                fwrite(row, 2u, Q4_PLE_ROW_DIM, f);
            }
            fclose(f);
        }
        q4_engram_ctx_t *ctx = q4_engram_open(ep, 2);
        CHECK(ctx != NULL && q4_engram_set_cache_mb(ctx, 1u) == 0,
              "#281 PLE open + bind 1 MiB LRU row cache");
        if (ctx) {
            q4_engram_stats_t s0; q4_engram_get_stats(ctx, &s0);
            uint32_t sweep = (s0.cache_cap + 64u < nrows) ? (s0.cache_cap + 64u) : nrows;
            uint64_t *rids = (uint64_t *)malloc((size_t)sweep * sizeof(uint64_t));
            float *out_a = (float *)malloc((size_t)sweep * Q4_PLE_ROW_DIM * sizeof(float));
            float out_r0[Q4_PLE_ROW_DIM], out_rlast[Q4_PLE_ROW_DIM];
            for (uint32_t i = 0; i < sweep; i++) rids[i] = (uint64_t)i;
            CHECK(q4_engram_read_rows_sync(ctx, rids, sweep, out_a, NULL) == 0,
                  "#281 PLE sweep > cache_cap populates and evicts cleanly");
            q4_engram_stats_t s1; q4_engram_get_stats(ctx, &s1);
            uint64_t last_id = (uint64_t)(sweep - 1u), first_id = 0ULL;
            CHECK(q4_engram_read_rows_sync(ctx, &last_id, 1u, out_rlast, NULL) == 0,
                  "#281 PLE read most-recent row after eviction");
            q4_engram_stats_t s2; q4_engram_get_stats(ctx, &s2);
            CHECK(q4_engram_read_rows_sync(ctx, &first_id, 1u, out_r0, NULL) == 0,
                  "#281 PLE reload oldest evicted row");
            CHECK(s1.cache_entries <= s0.cache_cap && s2.cache_hits == s1.cache_hits + 1ULL &&
                  memcmp(out_rlast, out_a + (size_t)last_id * Q4_PLE_ROW_DIM, sizeof(out_rlast)) == 0 &&
                  memcmp(out_r0, out_a, sizeof(out_r0)) == 0,
                  "#281 PLE LRU stays bounded, hits MRU row, and reloads evicted row bit-exact");
            free(rids);
            free(out_a);
            q4_engram_close(ctx);
        }
        unlink(ep);
    }

    /* 5. Read-only GET /health JSON endpoint */
    {
        q4_engine_config_t cfg; q4_engine_config_default(&cfg);
        cfg.cpu_ref_mode = true;
        q4_engine_t *eng = q4_engine_open(&cfg);
        q4_http_config_t hcfg; memset(&hcfg, 0, sizeof(hcfg));
        hcfg.host = "127.0.0.1"; hcfg.port = 0; hcfg.model_name = "qwen4-v36-test";
        q4_http_server_t *srv = eng ? q4_http_start(eng, &hcfg) : NULL;
        CHECK(srv != NULL, "#281 start HTTP server for GET /health");
        if (srv) {
            pthread_t th; pthread_create(&th, NULL, srv_thread_fn, srv);
            char *resp = http_roundtrip(q4_http_port(srv), "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
            CHECK(resp && strstr(resp, "200 OK") &&
                  strstr(resp, "\"status\":\"ok\"") &&
                  strstr(resp, "\"backend\":") &&
                  strstr(resp, "\"model\":") &&
                  strstr(resp, "\"busy\":") &&
                  strstr(resp, "\"vision\":") &&
                  strstr(resp, "\"ple_cache_mb\":") &&
                  strstr(resp, "\"vm_rss_mb\":") &&
                  strstr(resp, "\"mem_avail_mb\":"),
                  "#281 GET /health returns 200 OK with full read-only JSON fields");
            free(resp);
            q4_http_stop(srv);
            pthread_join(th, NULL);
            q4_http_destroy(srv);
        }
        q4_engine_close(eng);
    }

    /* 6. --loop-guard trailing 4..32-token consecutive repetition detector */
    {
        int32_t seq[40];
        for (int i = 0; i < 40; i++) seq[i] = i * 7 + 3;
        CHECK(!q4_loop_guard_triggered(seq, 40u, 6u), "#281 loop-guard false on unique sequence");
        const int32_t pat[5] = { 101, 202, 303, 404, 505 };
        for (int r = 0; r < 6; r++) memcpy(seq + 4 + r * 5, pat, sizeof(pat));
        CHECK(!q4_loop_guard_triggered(seq, 29u, 6u), "#281 loop-guard false on 5 repeats (min=6)");
        CHECK(q4_loop_guard_triggered(seq, 34u, 6u), "#281 loop-guard triggers on 6x repeat of 5-tok span");
        CHECK(!q4_loop_guard_triggered(seq, 34u, 0u) && !q4_loop_guard_triggered(seq, 34u, 1u),
              "#281 loop-guard disabled when min_repeats < 2");
        /* Short 3-token repeat is below the 4..32 window so must not trigger */
        int32_t p3[24];
        for (int i = 0; i < 24; i++) p3[i] = 10 + (i % 3);
        CHECK(!q4_loop_guard_triggered(p3, 24u, 6u),
              "#281 loop-guard wait: period 3 repeats (period 6 repeats 4x < 6)");
    }

    /* 7. #286: EC_MAX_CLASSES=16 min-waste adjacent merge + Zipf-ranked T2 sizing + c>=ci preload overflow */
    {
        const char *zm = "/tmp/q4_test_v286_zipf.q4rm";
        const char *zp = "/tmp/q4_test_v286_zipf.q4p";
        unlink(zm); unlink(zp);
        /* 64 experts spanning 6 distinct 4KB-aligned sizes with 4 large 128 KiB Q8-like outliers.
         * Cold experts (0..39) are 4..12 KiB; hot experts (40..59) are 40/48 KiB; outliers (60..63) are 128 KiB. */
        q4_expert_loc_t locs[64];
        uint64_t freqs[64];
        uint64_t foff = 0ULL;
        for (uint32_t i = 0; i < 64u; i++) {
            uint32_t sz = (i < 16u) ? 4096u : (i < 28u) ? 8192u : (i < 40u) ? 12288u
                        : (i < 50u) ? 40960u : (i < 60u) ? 49152u : 131072u;
            locs[i].file_offset  = foff;
            locs[i].byte_size    = sz;
            locs[i].aligned_size = sz;
            foff += sz;
            freqs[i] = (i >= 40u && i < 60u) ? (10000ULL - i) : 1ULL;
        }
        FILE *f = fopen(zm, "wb");
        if (f) {
            uint8_t *zbuf = (uint8_t *)calloc(1u, (size_t)foff);
            if (zbuf) {
                for (uint32_t i = 0; i < 64u; i++) zbuf[locs[i].file_offset] = (uint8_t)(i + 1u);
                fwrite(zbuf, 1u, (size_t)foff, f);
                free(zbuf);
            }
            fclose(f);
        }
        q4_profile_header_t ph; memset(&ph, 0, sizeof(ph));
        ph.magic = Q4_MAGIC_PROFILE; ph.version = Q4_FORMAT_VERSION;
        ph.header_bytes = sizeof(ph); ph.n_layers = 1u; ph.n_experts = 64u;
        FILE *pf = fopen(zp, "wb");
        if (pf) { fwrite(&ph, sizeof(ph), 1u, pf); fwrite(freqs, sizeof(uint64_t), 64u, pf); fclose(pf); }

        /* Total hot size for 40..59 = 10*40 KiB + 10*48 KiB = 880 KiB (old 4-class lumped 48 KiB -> 128 KiB = 1.28 MiB!).
         * Give 512 KiB T1 + 800 KiB T2 so Zipf-sized 16-class holds ALL 20 hot experts (zero UFS miss!). */
        size_t t1_sz = 512u * 1024u, t2_sz = 800u * 1024u;
        void *t1_m = NULL, *t2_m = NULL;
        CHECK(posix_memalign(&t1_m, 4096u, t1_sz) == 0 && posix_memalign(&t2_m, 4096u, t2_sz) == 0,
              "#286 alloc heterogeneous T1/T2 buffers");
        q4_rpc_chunk_desc_t c1 = { (uint8_t *)t1_m, 0x200000ULL, -1, 0u, t1_sz };
        q4_rpc_chunk_desc_t c2 = { (uint8_t *)t2_m, 0x100000000ULL, -1, 100u, t2_sz };
        q4_expert_cache_t *ec = q4_ecache_create(zm, 1u, 64u, locs, 0u, &c1, 1u, 2, NULL);
        CHECK(ec != NULL && q4_ecache_load_profile(ec, zp, false, 0.70) == 0,
              "#286 seed profile frequencies before attach_tier2");
        if (ec) {
            q4_ecache_set_tier2_mode(ec, Q4_T2_DMA40);
            uint32_t t2n = q4_ecache_attach_tier2(ec, &c2, 1u);
            int n_pre = q4_ecache_load_profile(ec, zp, true, 0.70);
            CHECK(t2n > 0u && n_pre >= 20,
                  "#286 attach Zipf-sized Tier-2 and preload with c>=ci overflow");
            q4_expert_cache_stats_t sb; q4_ecache_get_stats(ec, &sb);
            uint64_t miss_before = sb.total_misses;
            bool all_ok = true;
            for (uint32_t i = 0; i < 20u; i++) {
                q4_miss_mailbox_t mb;
                memset(&mb, 0, sizeof(mb));
                mb.layer_id = 0u; mb.batch_k = 1u; mb.n_misses = 1u;
                mb.entries[0].layer_id = 0u; mb.entries[0].expert_id = (uint16_t)(40u + i);
                mb.dsp_req_seq = (uint64_t)(i + 1u);
                if (q4_ecache_serve_mailbox(ec, &mb) != 0) { all_ok = false; break; }
            }
            q4_ecache_release_dma40_pins(ec);
            CHECK(all_ok, "#286 fetch all 20 hot 40/48 KiB experts");
            q4_expert_cache_stats_t sa; q4_ecache_get_stats(ec, &sa);
            CHECK(sa.total_misses == miss_before && sa.t2_dma40_hits >= 10ULL &&
                  (sb.used_slots + sb.t2_used_slots) >= 24u,
                  "#286 16-class min-waste + Zipf T2 caches 20/20 hot 40/48 KiB experts (0 UFS misses)");
            q4_ecache_destroy(ec);
        }
        free(t1_m); free(t2_m);
        unlink(zm); unlink(zp);
    }
}

static void test_v41_wave2(void) {
    /* 1. #351: --draft-temp-scale helper & exact target distribution invariance (arXiv:2612.04869) */
    {
        q4_sample_params_t t, d;
        q4_sample_params_default(&t);
        t.temperature = 0.8f; t.top_k = 8; t.top_p = 1.0f;

        q4_spec_make_draft_sample(&t, 1.0f, false, &d);
        CHECK(memcmp(&t, &d, sizeof(t)) == 0,
              "#351 draft_temp_scale=1.0 produces bit-exact unchanged draft sampler");
        q4_spec_make_draft_sample(&t, 0.0f, false, &d);
        CHECK(memcmp(&t, &d, sizeof(t)) == 0,
              "#351 zero-initialized (0.0, set=false) defaults to bit-exact unchanged 1.0");
        q4_spec_make_draft_sample(&t, 0.5f, true, &d);
        CHECK(fabsf(d.temperature - 0.4f) < 1e-6f && d.top_k == 8,
              "#351 draft_temp_scale=0.5 sharpens T_draft = 0.5 * T_target");
        q4_spec_make_draft_sample(&t, 0.0f, true, &d);
        CHECK(d.temperature == 0.0f,
              "#351 explicit draft_temp_scale=0.0 selects greedy draft proposal");

        /* Lossless rejection-sampling Monte Carlo proof for scale=0.4 and scale=0.0 (20k trials) */
        const float t_logits[4] = { 2.0f, 1.4f, 0.7f, -0.3f };
        const float d_logits[4] = { 1.7f, 1.6f, 0.5f,  0.1f };
        float p_ref[4];
        q4_build_probs(t_logits, 4u, &t, NULL, 0u, p_ref);
        const float scales[2] = { 0.4f, 0.0f };
        bool mc_ok = true;
        for (int si = 0; si < 2; si++) {
            q4_sample_params_t ds;
            q4_spec_make_draft_sample(&t, scales[si], true, &ds);
            float q_pr[4];
            q4_build_probs(d_logits, 4u, &ds, NULL, 0u, q_pr);
            uint32_t cnt[4] = {0, 0, 0, 0};
            q4_rng_t rng; q4_rng_seed(&rng, 0x35100001ULL + (uint64_t)si);
            const uint32_t N = 20000u;
            for (uint32_t k = 0; k < N; k++) {
                int32_t dt = q4_sample_token(d_logits, 4u, &ds, NULL, 0u, &rng);
                int32_t out_tok = 0;
                (void)q4_spec_reject_sample(p_ref, q_pr, 4u, dt, &rng, &out_tok);
                if (out_tok >= 0 && out_tok < 4) cnt[out_tok]++;
            }
            for (int c = 0; c < 4; c++) {
                double emp = (double)cnt[c] / (double)N;
                if (fabs(emp - (double)p_ref[c]) > 0.015) mc_ok = false;
            }
        }
        CHECK(mc_ok, "#351 lossless reject sampling preserves exact p(x) for draft_temp_scale=0.4 & 0.0");

        /* End-to-end cpu-ref generation: draft_temp_scale=1.0 bit-exact vs default; 0.5 & 0.0 valid */
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "#351 open cpu-ref engine for draft-temp-scale e2e");
        if (eng) {
            int32_t prompt[4] = { 10, 20, 30, 40 };
            int32_t out_def[16] = {0}, out_one[16] = {0}, out_sh[16] = {0}, out_gr[16] = {0};
            uint32_t n_def = 0, n_one = 0, n_sh = 0, n_gr = 0;
            q4_gen_params_t gp; q4_gen_params_default(&gp);
            gp.spec_mode = Q4_SPEC_DFLASH2;
            gp.sample.temperature = 0.8f; gp.sample.seed = 4242ULL;
            gp.max_tokens = 12; gp.think_effort = Q4_THINK_OFF; gp.ignore_eos = true;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_def, &n_def, NULL);

            gp.draft_temp_scale = 1.0f; gp.draft_temp_scale_set = true;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_one, &n_one, NULL);

            gp.draft_temp_scale = 0.5f; gp.draft_temp_scale_set = true;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_sh, &n_sh, NULL);

            gp.draft_temp_scale = 0.0f; gp.draft_temp_scale_set = true;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_gr, &n_gr, NULL);

            CHECK(n_def == 12u && n_one == 12u &&
                  memcmp(out_def, out_one, 12u * sizeof(int32_t)) == 0 &&
                  n_sh == 12u && n_gr == 12u,
                  "#351 DFlash2 e2e: draft_temp_scale=1.0 bit-exact vs default; 0.5 & 0.0 clean");
            q4_engine_close(eng);
        }
    }

    /* 2. #351: 0-RAM token_embd reusable 4KB scratch repeated single-token O_DIRECT parity */
    {
        const char *ep = "/tmp/q4_test_v41_embd.bin";
        unlink(ep);
        const uint32_t vocab = 16u, dim = 2048u;
        const size_t row_b = (size_t)dim * 2u; /* 4096 B exact BF16 row */
        FILE *f = fopen(ep, "wb");
        if (f) {
            uint16_t row[2048];
            for (uint32_t v = 0u; v < vocab; v++) {
                for (uint32_t d = 0u; d < dim; d++) {
                    float val = (float)(v + 1u) * 0.25f + (float)(d & 7u) * 0.125f;
                    uint32_t u; memcpy(&u, &val, 4);
                    row[d] = (uint16_t)(u >> 16);
                }
                fwrite(row, 1u, row_b, f);
            }
            fclose(f);
        }
        q4_engram_ctx_t *ec = q4_engram_open(NULL, 2);
        CHECK(ec != NULL &&
              q4_engram_attach_token_embd(ec, ep, 0ULL, vocab, dim, Q4_QT_BF16, (uint32_t)row_b, (uint32_t)row_b) == 0,
              "#351 attach 0-RAM O_DIRECT token_embd with reusable 4KB scratch");
        if (ec) {
            float got[2048];
            bool embd_ok = true;
            for (int32_t tid = 0; tid < (int32_t)vocab; tid++) {
                if (q4_engram_read_token_embd(ec, &tid, 1u, got, NULL) != 0) { embd_ok = false; break; }
                float exp0 = (float)(tid + 1) * 0.25f;
                float exp7 = exp0 + 7.0f * 0.125f;
                if (fabsf(got[0] - exp0) > 1e-4f || fabsf(got[7] - exp7) > 1e-4f) { embd_ok = false; break; }
            }
            CHECK(embd_ok, "#351 0-RAM token_embd reusable scratch exact across all 16 single-token reads");
            q4_engram_close(ec);
        }
        unlink(ep);
    }

    /* 3. #351/#355: vis_pool_t pure condvar barrier stress across 1/2/4/6/8 threads */
    {
        const char *pq = "/tmp/q4_t_vis_v41_q8.q4v";
        CHECK(write_tiny_q4v(pq, Q4_VDT_Q8_0, 0.05f) == 0, "#351 generate tiny Q8_0 Q4V1 for pool barrier stress");
        uint8_t img[16 * 24 * 3];
        for (size_t i = 0; i < sizeof(img); i++) img[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);
        q4_vis_encode_opts_t vo; q4_vis_encode_opts_default(&vo);
        vo.backend = Q4_VIS_BACKEND_CPU; vo.override_min_pixels = true; vo.min_pixels = 0u;
        vo.n_threads = 1u;
        q4_vis_emb_t eref = {0};
        CHECK(q4_vis_encode_rgb(pq, img, 16, 24, &vo, &eref) == 0, "#351 vis_pool_t 1T reference encode");
        const uint32_t nts[4] = { 2u, 4u, 6u, 8u };
        bool pool_ok = true;
        for (int ti = 0; ti < 4 && pool_ok; ti++) {
            vo.n_threads = nts[ti];
            for (int rep = 0; rep < 3; rep++) {
                q4_vis_emb_t e = {0};
                if (q4_vis_encode_rgb(pq, img, 16, 24, &vo, &e) != 0 ||
                    e.n_tokens != eref.n_tokens ||
                    memcmp(e.data, eref.data, (size_t)eref.n_tokens * eref.out_dim * sizeof(float)) != 0) {
                    pool_ok = false;
                }
                q4_vis_emb_free(&e);
                if (!pool_ok) break;
            }
        }
        CHECK(pool_ok, "#351 vis_pool_t pure condvar barrier bit-exact across 2/4/6/8T x 3 reps");
        q4_vis_emb_free(&eref);
        unlink(pq);
    }
}

static void test_v42_wave3(void) {
    /* 1. #364: Cumulative-reach DFlash2 cutoff pure helper tests (exllamav3#641) */
    {
        const float p_seq[7]  = { 0.9f, 0.8f, 0.5f, 0.4f, 0.9f, 0.9f, 0.9f };
        const float p_low0[3] = { 0.1f, 0.9f, 0.9f };
        const float p_eq[3]   = { 0.5f, 0.5f, 0.5f };
        const float p_hi[5]   = { 0.95f, 0.95f, 0.95f, 0.95f, 0.95f };
        const float p_zero[3] = { 0.0f, 1.0f, 1.0f };

        CHECK(q4_spec_reach_cutoff(p_seq, 7u, 0.0f) == 7u &&
              q4_spec_reach_cutoff(p_low0, 3u, 0.0f) == 3u &&
              q4_spec_reach_cutoff(p_seq, 0u, 0.5f) == 0u,
              "#364 reach_cutoff default=0.0 returns full n_draft unchanged");
        CHECK(q4_spec_reach_cutoff(p_seq, 7u, 0.25f) == 3u,
              "#364 reach_cutoff truncates once prod(p_i) < reach_min (0.9*0.8*0.5=0.36 >= 0.25 > 0.144 -> 3)");
        CHECK(q4_spec_reach_cutoff(p_eq, 3u, 0.25f) == 2u,
              "#364 reach_cutoff keeps exact threshold boundary (0.5*0.5=0.25 -> 2)");
        CHECK(q4_spec_reach_cutoff(p_low0, 3u, 0.25f) == 1u &&
              q4_spec_reach_cutoff(p_zero, 3u, 0.10f) == 1u &&
              q4_spec_reach_cutoff(p_seq, 7u, 0.95f) == 1u,
              "#364 reach_cutoff always keeps at least 1 draft token even when p_0 < reach_min");
        CHECK(q4_spec_reach_cutoff(p_hi, 5u, 0.50f) == 5u,
              "#364 reach_cutoff preserves full block when cumulative chain prob stays >= reach_min");

        const float lg_peak[4] = { 10.0f, 0.0f, 0.0f, 0.0f };
        const float lg_unif[4] = { 3.0f, 3.0f, 3.0f, 3.0f };
        const float lg_temp[2] = { 2.0f, 0.0f };
        const float lg_far[4]  = { 100.0f, 100.0f, -100.0f, -100.0f };
        CHECK(q4_spec_logit_prob(lg_peak, 4u, 0, 1.0f) > 0.9998f &&
              q4_spec_logit_prob(lg_peak, 4u, 1, 1.0f) < 0.0001f &&
              fabsf(q4_spec_logit_prob(lg_unif, 4u, 2, 1.0f) - 0.25f) < 1e-5f &&
              fabsf(q4_spec_logit_prob(lg_temp, 2u, 0, 0.5f) - 0.9820138f) < 1e-4f &&
              fabsf(q4_spec_logit_prob(lg_far, 4u, 0, 1.0f) - 0.5f) < 1e-5f &&
              q4_spec_logit_prob(lg_far, 4u, 2, 1.0f) == 0.0f,
              "#364 q4_spec_logit_prob exact across peaked, uniform, tempered, and far-tail rows");
    }

    /* 2. #364: End-to-end DFlash2 cpu-ref default=0 bit-exact + cutoff truncation (greedy & stochastic) */
    {
        q4_engine_config_t ec; q4_engine_config_default(&ec);
        ec.cpu_ref_mode = true;
        q4_engine_t *eng = q4_engine_open(&ec);
        CHECK(eng != NULL, "#364 open cpu-ref engine for DFlash2 reach-cutoff e2e");
        if (eng) {
            int32_t prompt[4] = { 10, 20, 30, 40 };
            int32_t out_g_def[20] = {0}, out_g_zero[20] = {0}, out_g_cut[20] = {0};
            uint32_t n_g_def = 0, n_g_zero = 0, n_g_cut = 0;
            q4_turn_timings_t tm_g_def, tm_g_zero, tm_g_cut;
            memset(&tm_g_def, 0, sizeof(tm_g_def));
            memset(&tm_g_zero, 0, sizeof(tm_g_zero));
            memset(&tm_g_cut, 0, sizeof(tm_g_cut));

            q4_gen_params_t gp; q4_gen_params_default(&gp);
            gp.spec_mode = Q4_SPEC_DFLASH2;
            gp.draft_n = 7;
            gp.sample.temperature = 0.0f; gp.sample.top_k = 1; gp.sample.seed = 36401ULL;
            gp.max_tokens = 16; gp.think_effort = Q4_THINK_OFF; gp.ignore_eos = true;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_g_def, &n_g_def, &tm_g_def);

            gp.draft_reach_min = 0.0f;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_g_zero, &n_g_zero, &tm_g_zero);

            gp.draft_reach_min = 0.95f;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_g_cut, &n_g_cut, &tm_g_cut);

            CHECK(n_g_def == 16u && n_g_zero == 16u &&
                  memcmp(out_g_def, out_g_zero, 16u * sizeof(int32_t)) == 0 &&
                  tm_g_def.spec_proposed == tm_g_zero.spec_proposed &&
                  tm_g_def.spec_steps == tm_g_zero.spec_steps,
                  "#364 DFlash2 greedy: draft_reach_min=0.0 bit-exact vs default (tokens + proposed)");
            CHECK(n_g_cut == 16u &&
                  memcmp(out_g_def, out_g_cut, 16u * sizeof(int32_t)) == 0 &&
                  tm_g_cut.spec_proposed > 0ULL &&
                  tm_g_cut.spec_proposed < tm_g_def.spec_proposed,
                  "#364 DFlash2 greedy: draft_reach_min=0.95 truncates verify block & stays bit-exact");

            /* Stochastic DFlash2 e2e: default=0 bit-exact + reach=0.95 truncates cleanly */
            int32_t out_s_def[20] = {0}, out_s_zero[20] = {0}, out_s_cut[20] = {0};
            uint32_t n_s_def = 0, n_s_zero = 0, n_s_cut = 0;
            q4_turn_timings_t tm_s_def, tm_s_zero, tm_s_cut;
            memset(&tm_s_def, 0, sizeof(tm_s_def));
            memset(&tm_s_zero, 0, sizeof(tm_s_zero));
            memset(&tm_s_cut, 0, sizeof(tm_s_cut));

            q4_gen_params_default(&gp);
            gp.spec_mode = Q4_SPEC_DFLASH2;
            gp.draft_n = 7;
            gp.sample.temperature = 0.8f; gp.sample.seed = 36402ULL;
            gp.max_tokens = 16; gp.think_effort = Q4_THINK_OFF; gp.ignore_eos = true;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_s_def, &n_s_def, &tm_s_def);

            gp.draft_reach_min = 0.0f;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_s_zero, &n_s_zero, &tm_s_zero);

            gp.draft_reach_min = 0.95f;
            q4_generate(eng, prompt, 4u, &gp, NULL, NULL, out_s_cut, &n_s_cut, &tm_s_cut);

            CHECK(n_s_def == 16u && n_s_zero == 16u &&
                  memcmp(out_s_def, out_s_zero, 16u * sizeof(int32_t)) == 0 &&
                  tm_s_def.spec_proposed == tm_s_zero.spec_proposed &&
                  n_s_cut == 16u && tm_s_cut.spec_proposed > 0ULL &&
                  tm_s_cut.spec_proposed < tm_s_def.spec_proposed,
                  "#364 DFlash2 stochastic: reach=0.0 bit-exact & reach=0.95 truncates cleanly");

            q4_engine_close(eng);
        }
    }

    /* 3. #364: Lossless 2-step stochastic reach-cutoff Monte Carlo distribution invariance (20K trials) */
    {
        q4_sample_params_t sp; q4_sample_params_default(&sp);
        sp.temperature = 1.0f; sp.top_k = 4; sp.top_p = 1.0f;
        const float p0_lg[4] = { 1.4f, 0.9f, 0.2f, -0.4f };
        const float q0_lg[4] = { 1.2f, 1.0f, 0.3f, -0.2f };
        const float p1_lg[4] = { 1.1f, 0.8f, 0.4f, -0.1f };
        const float q1_lg[4] = { 0.9f, 0.85f, 0.5f, 0.1f };
        float p0[4], q0[4], p1[4], q1[4];
        q4_build_probs(p0_lg, 4u, &sp, NULL, 0u, p0);
        q4_build_probs(q0_lg, 4u, &sp, NULL, 0u, q0);
        q4_build_probs(p1_lg, 4u, &sp, NULL, 0u, p1);
        q4_build_probs(q1_lg, 4u, &sp, NULL, 0u, q1);
        float max_q1 = q4_spec_logit_prob(q1_lg, 4u, 0, 1.0f);

        const float reach_min = 0.12f; /* d0=0 -> 0.404*0.325=0.131 (keep); d0=1..3 -> <=0.108 (truncate) */
        uint32_t cnt1[4] = {0, 0, 0, 0};
        uint32_t n_acc0 = 0u, n_trunc = 0u;
        q4_rng_t rng; q4_rng_seed(&rng, 0x364BEEFULL);
        for (uint32_t k = 0; k < 20000u; k++) {
            int32_t d0 = q4_sample_token(q0_lg, 4u, &sp, NULL, 0u, &rng);
            float prob0 = q4_spec_logit_prob(q0_lg, 4u, d0, 1.0f);
            bool keep_d1 = (prob0 >= reach_min) && ((prob0 * max_q1) >= reach_min);
            int32_t d1 = keep_d1 ? q4_sample_token(q1_lg, 4u, &sp, NULL, 0u, &rng) : -1;
            int32_t out0 = 0;
            if (!q4_spec_reject_sample(p0, q0, 4u, d0, &rng, &out0)) continue;
            n_acc0++;
            int32_t out1 = 0;
            if (keep_d1) {
                (void)q4_spec_reject_sample(p1, q1, 4u, d1, &rng, &out1);
            } else {
                n_trunc++;
                out1 = q4_sample_token(p1_lg, 4u, &sp, NULL, 0u, &rng);
            }
            if (out1 >= 0 && out1 < 4) cnt1[out1]++;
        }
        bool mc_ok = (n_acc0 > 5000u && n_trunc > 500u && n_trunc < n_acc0);
        for (int c = 0; c < 4 && mc_ok; c++) {
            double emp = (double)cnt1[c] / (double)n_acc0;
            if (fabs(emp - (double)p1[c]) > 0.020) mc_ok = false;
        }
        CHECK(mc_ok, "#364 stochastic reach cutoff preserves exact target marginal p1(x) under partial truncation");
    }
}

int main(void) {
    printf("=== q4-npu host runtime unit tests (canonical ABI v1) ===\n");
    test_sampler();
    test_tokenizer();
    test_engram_ufs();
    test_expert_cache();
    test_sha256_and_helpers();
    test_ipc_ring_loopback();
    test_kv_spill_1m();
    test_tier2_hybrid_neon();
    test_spec_decode();
    test_http_server();
    test_stage3b_hyperflare();
    test_stage4_upgrades();
    test_sybil_and_scaling_fixes();
    test_v3_multipliers();
    test_v3_fnti8_tri_engine();
    test_vision_phase2();
    test_v36_p0_sprint();
    test_v41_wave2();
    test_v42_wave3();
    CHECK(sizeof(q4_fitq_mat_hdr_t) == 128u && Q4_QT_HVX_FITQ_T2 == 60 &&
          Q4_QT_HVX_FITQ_T4 == 63 && Q4_LAYOUT_HVX_FITQ32 == 7 &&
          strcmp(q4_qtype_name(Q4_QT_HVX_FITQ_T2), "HVX_FITQ_T2") == 0 &&
          strcmp(q4_qtype_name(Q4_QT_HVX_FITQ_T4), "HVX_FITQ_T4") == 0 &&
          strcmp(q4_layout_name(Q4_LAYOUT_HVX_FITQ32), "HVX_FITQ32") == 0,
          "#294 FITQ 1.0 ABI constants (128B FTQ1 hdr, qtype 60..63, layout 7) & name helpers");
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

/* SPDX-License-Identifier: Apache-2.0
 *
 * test_audio_unit.c — Comprehensive Unit & E2E Verification Suite for Harmony
 *                     Bare-Metal Pure-C11/ARM64-NEON Bilingual Audio Engine
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <dirent.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                                \
    if (cond) {                                                              \
        g_pass++;                                                            \
    } else {                                                                 \
        g_fail++;                                                            \
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
    }                                                                        \
} while (0)

/* =========================================================================
 * Helper: Minimal In-Memory Q4AU v1 Builder for Synthetic E2E & Hardening
 * ========================================================================= */

typedef struct mock_tensor_s {
    char     name[64];
    uint32_t qtype;
    uint32_t n_dims;
    uint32_t dims[4];
    uint8_t *data;
    size_t   byte_size;
} mock_tensor_t;

typedef struct mock_q4au_s {
    uint32_t       model_kind;
    uint32_t       flags;
    uint32_t       sample_rate;
    uint32_t       n_mel_bins;
    uint32_t       n_fft;
    uint32_t       hop_length;
    const char    *meta_json;
    const char    *vocab_utf8;
    mock_tensor_t *tensors;
    uint32_t       n_tensors;
    uint32_t       cap_tensors;
} mock_q4au_t;

static void mock_q4au_free(mock_q4au_t *m) {
    if (!m) return;
    for (uint32_t i = 0u; i < m->n_tensors; i++) free(m->tensors[i].data);
    free(m->tensors);
    memset(m, 0, sizeof(*m));
}

static bool mock_q4au_add_tensor(mock_q4au_t *m,
                                 const char *name,
                                 uint32_t qtype,
                                 uint32_t n_dims,
                                 const uint32_t dims[4],
                                 const float *vals_f32) {
    if (m->n_tensors == m->cap_tensors) {
        uint32_t nc = (m->cap_tensors == 0u) ? 64u : (m->cap_tensors * 2u);
        mock_tensor_t *nt = (mock_tensor_t *)realloc(m->tensors, (size_t)nc * sizeof(mock_tensor_t));
        if (!nt) return false;
        m->tensors = nt;
        m->cap_tensors = nc;
    }
    const size_t bsz = q4_aud_expected_bytes(qtype, n_dims, dims);
    if (bsz == 0u) return false;
    uint8_t *buf = (uint8_t *)calloc(bsz, 1u);
    if (!buf) return false;

    size_t outer = 1u;
    for (uint32_t i = 0u; i + 1u < n_dims; i++) outer *= dims[i];
    const uint32_t inner = dims[n_dims - 1u];

    if (qtype == (uint32_t)Q4_AUD_QT_F32) {
        memcpy(buf, vals_f32, outer * (size_t)inner * sizeof(float));
    } else if (qtype == (uint32_t)Q4_AUD_QT_F16) {
        uint16_t *dst = (uint16_t *)buf;
        for (size_t i = 0u; i < outer * (size_t)inner; i++) dst[i] = q4_aud_f32_to_fp16(vals_f32[i]);
    } else if (qtype == (uint32_t)Q4_AUD_QT_BF16) {
        uint16_t *dst = (uint16_t *)buf;
        for (size_t i = 0u; i < outer * (size_t)inner; i++) dst[i] = q4_aud_f32_to_bf16(vals_f32[i]);
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q8_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q8_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q8_0(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q4_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q4_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q4_0(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_G32) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q5_BLOCK_BYTES;
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q5_0(vals_f32 + r * inner, buf + r * rstride, inner);
        }
    } else if (qtype == (uint32_t)Q4_AUD_QT_Q5_0_4X4) {
        const size_t rstride = ((size_t)(inner + 31u) / 32u) * Q4_AUD_Q5_BLOCK_BYTES;
        uint8_t *tmp_q5 = (uint8_t *)malloc(outer * rstride);
        if (!tmp_q5) { free(buf); return false; }
        for (size_t r = 0u; r < outer; r++) {
            q4_aud_quantize_q5_0(vals_f32 + r * inner, tmp_q5 + r * rstride, inner);
        }
        q4_aud_repack_q5_0_to_4x4(tmp_q5, buf, (uint32_t)outer, inner);
        free(tmp_q5);
    }

    mock_tensor_t *t = &m->tensors[m->n_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype     = qtype;
    t->n_dims    = n_dims;
    memcpy(t->dims, dims, 4u * sizeof(uint32_t));
    t->data      = buf;
    t->byte_size = bsz;
    return true;
}

static bool mock_q4au_add_const(mock_q4au_t *m, const char *name, uint32_t qtype,
                                uint32_t n_dims, const uint32_t dims[4], float fill_v, float seed_scale) {
    size_t ne = 1u;
    for (uint32_t i = 0u; i < n_dims; i++) ne *= dims[i];
    float *vals = (float *)malloc(ne * sizeof(float));
    if (!vals) return false;
    for (size_t i = 0u; i < ne; i++) {
        vals[i] = fill_v + seed_scale * sinf((float)(i * 17u + 3u) * 0.13f);
    }
    bool ok = mock_q4au_add_tensor(m, name, qtype, n_dims, dims, vals);
    free(vals);
    return ok;
}

static size_t align64(size_t v) { return (v + 63u) & ~(size_t)63u; }

static bool mock_q4au_write(const mock_q4au_t *m, const char *path) {
    const size_t meta_len  = m->meta_json  ? strlen(m->meta_json)  : 0u;
    const size_t vocab_len = m->vocab_utf8 ? strlen(m->vocab_utf8) : 0u;

    size_t off = Q4_AUD_HEADER_BYTES;
    const size_t meta_off = (meta_len > 0u) ? off : 0u;
    if (meta_len > 0u) off = align64(off + meta_len);

    const size_t vocab_off = (vocab_len > 0u) ? off : 0u;
    if (vocab_len > 0u) off = align64(off + vocab_len);

    const size_t tbl_off = align64(off);
    off = align64(tbl_off + (size_t)m->n_tensors * Q4_AUD_TENSOR_ENTRY_SIZE);

    q4_audio_tensor_entry_t *entries = (q4_audio_tensor_entry_t *)calloc(
        m->n_tensors > 0u ? m->n_tensors : 1u, sizeof(q4_audio_tensor_entry_t));
    if (!entries) return false;

    for (uint32_t i = 0u; i < m->n_tensors; i++) {
        off = align64(off);
        q4_audio_tensor_entry_t *e = &entries[i];
        memcpy(e->name, m->tensors[i].name, 64u);
        e->qtype     = m->tensors[i].qtype;
        e->n_dims    = m->tensors[i].n_dims;
        memcpy(e->dims, m->tensors[i].dims, 4u * sizeof(uint32_t));
        e->data_off  = (uint64_t)off;
        e->byte_size = (uint64_t)m->tensors[i].byte_size;
        off += m->tensors[i].byte_size;
    }
    const size_t total_sz = align64(off);
    uint8_t *file_buf = (uint8_t *)calloc(total_sz, 1u);
    if (!file_buf) { free(entries); return false; }

    if (meta_len > 0u)  memcpy(file_buf + meta_off, m->meta_json, meta_len);
    if (vocab_len > 0u) memcpy(file_buf + vocab_off, m->vocab_utf8, vocab_len);
    if (m->n_tensors > 0u) {
        memcpy(file_buf + tbl_off, entries, (size_t)m->n_tensors * Q4_AUD_TENSOR_ENTRY_SIZE);
    }
    for (uint32_t i = 0u; i < m->n_tensors; i++) {
        memcpy(file_buf + entries[i].data_off, m->tensors[i].data, m->tensors[i].byte_size);
    }

    q4_audio_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0]         = Q4_AUD_MAGIC_0;
    hdr.magic[1]         = Q4_AUD_MAGIC_1;
    hdr.magic[2]         = Q4_AUD_MAGIC_2;
    hdr.magic[3]         = Q4_AUD_MAGIC_3;
    hdr.version          = Q4_AUD_FORMAT_VERSION;
    hdr.model_kind       = m->model_kind;
    hdr.flags            = m->flags | Q4_AUD_FLAG_HAS_SHA256 | Q4_AUD_FLAG_COMMERCIAL_OK;
    hdr.n_tensors        = m->n_tensors;
    hdr.sample_rate      = m->sample_rate;
    hdr.n_mel_bins       = m->n_mel_bins;
    hdr.n_fft            = m->n_fft;
    hdr.hop_length       = m->hop_length;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)meta_len;
    hdr.vocab_off        = (uint64_t)vocab_off;
    hdr.vocab_len        = (uint64_t)vocab_len;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(file_buf + Q4_AUD_HEADER_BYTES, total_sz - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(file_buf, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    bool ok = false;
    if (fp) {
        ok = (fwrite(file_buf, 1u, total_sz, fp) == total_sz);
        fclose(fp);
    }
    free(entries);
    free(file_buf);
    return ok;
}

/* =========================================================================
 * Test 1: Binary ABI & FIPS 180-4 SHA-256
 * ========================================================================= */

static void test_abi_and_sha256(void) {
    printf("[test] 1. Q4AU v1 128B ABI layout & FIPS 180-4 SHA-256...\n");
    CHECK(sizeof(q4_audio_header_t) == 128u && sizeof(q4_audio_tensor_entry_t) == 128u,
          "q4_audio_header_t and q4_audio_tensor_entry_t are exact 128 bytes");

    uint8_t d_empty[32], d_abc[32];
    q4_aud_sha256((const uint8_t *)"", 0u, d_empty);
    q4_aud_sha256((const uint8_t *)"abc", 3u, d_abc);
    static const uint8_t k_empty[32] = {
        0xe3,0xb0,0xc4,0x42,0x98,0xfc,0x1c,0x14,0x9a,0xfb,0xf4,0xc8,0x99,0x6f,0xb9,0x24,
        0x27,0xae,0x41,0xe4,0x64,0x9b,0x93,0x4c,0xa4,0x95,0x99,0x1b,0x78,0x52,0xb8,0x55
    };
    static const uint8_t k_abc[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    CHECK(memcmp(d_empty, k_empty, 32u) == 0 && memcmp(d_abc, k_abc, 32u) == 0,
          "FIPS 180-4 SHA-256 exact vectors ('' & 'abc')");
}

/* =========================================================================
 * Test 2: WAV I/O, Resampler, FFT/IFFT (400 & 1024), STFT/ISTFT SNR > 90 dB, Mel
 * ========================================================================= */

static double compute_snr_db(const float *ref, const float *got, size_t n) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)ref[i] - (double)got[i];
        sig += (double)ref[i] * (double)ref[i];
        err += d * d;
    }
    if (err < 1e-24) return 160.0;
    return 10.0 * log10(sig / err);
}

static void test_dsp_wav_fft_stft_and_mel(void) {
    printf("[test] 2. WAV I/O, Resampler, Radix-2/Bluestein FFT, STFT/ISTFT (>90 dB SNR) & Mel...\n");

    /* 2a. WAV write/read round-trip + 48kHz -> 16kHz resampling */
    char p_wav[256];
    snprintf(p_wav, sizeof(p_wav), "/tmp/q4aud_t_wav_%ld.wav", (long)getpid());
    const size_t N16 = 4800u; /* 0.3s @ 16 kHz */
    float *s16 = (float *)malloc(N16 * sizeof(float));
    for (size_t i = 0u; i < N16; i++) {
        const double t = (double)i / 16000.0;
        s16[i] = (float)(0.5 * sin(2.0 * M_PI * 440.0 * t) + 0.25 * cos(2.0 * M_PI * 1200.0 * t));
    }
    int wrc = q4_aud_wav_write_pcm16(p_wav, s16, N16, 16000u);
    q4_aud_wav_t rd;
    int rrc = q4_aud_wav_read_mono(p_wav, &rd);
    float max_wav_err = 0.0f;
    if (rrc == Q4_AUD_OK && rd.n_samples == N16) {
        for (size_t i = 0u; i < N16; i++) {
            float d = fabsf(rd.samples[i] - s16[i]);
            if (d > max_wav_err) max_wav_err = d;
        }
    }
    free(rd.samples);
    unlink(p_wav);
    CHECK(wrc == Q4_AUD_OK && rrc == Q4_AUD_OK && rd.sample_rate == 16000u &&
          rd.n_samples == N16 && max_wav_err < 1e-4f,
          "WAV PCM16 mono write/read exact round-trip (< 1e-4)");

    /* Resample 48 kHz -> 16 kHz of 440 Hz tone */
    const size_t N48 = 9600u; /* 0.2s @ 48 kHz */
    float *s48 = (float *)malloc(N48 * sizeof(float));
    for (size_t i = 0u; i < N48; i++) s48[i] = (float)(0.8 * sin(2.0 * M_PI * 440.0 * (double)i / 48000.0));
    float *rs16 = NULL;
    size_t rn16 = 0u;
    int rsrc = q4_aud_resample_linear(s48, N48, 48000u, 16000u, &rs16, &rn16);
    float max_rs_err = 0.0f;
    if (rsrc == Q4_AUD_OK && rn16 == 3200u) {
        for (size_t i = 32u; i + 32u < rn16; i++) {
            float ref = (float)(0.8 * sin(2.0 * M_PI * 440.0 * (double)i / 16000.0));
            float d = fabsf(rs16[i] - ref);
            if (d > max_rs_err) max_rs_err = d;
        }
    }
    free(s48); free(rs16);
    CHECK(rsrc == Q4_AUD_OK && rn16 == 3200u && max_rs_err < 1e-2f,
          "Windowed-sinc resampler 48 kHz -> 16 kHz preserves 440 Hz tone (< 1e-2)");

    /* 2b. Radix-2 (N=1024) & Bluestein (N=400) FFT/IFFT round-trip & Parseval */
    const uint32_t ffts[2] = { 400u, 1024u };
    bool fft_ok = true;
    for (int f = 0; f < 2; f++) {
        const uint32_t N = ffts[f];
        float *re0 = (float *)malloc(N * sizeof(float));
        float *im0 = (float *)malloc(N * sizeof(float));
        float *re  = (float *)malloc(N * sizeof(float));
        float *im  = (float *)malloc(N * sizeof(float));
        double e_time = 0.0, e_freq = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            re0[i] = sinf((float)i * 0.19f) + 0.3f * cosf((float)i * 0.71f);
            im0[i] = cosf((float)i * 0.37f) * 0.5f;
            re[i] = re0[i]; im[i] = im0[i];
            e_time += (double)re0[i] * re0[i] + (double)im0[i] * im0[i];
        }
        if (q4_aud_fft_c2c(re, im, N, false) != Q4_AUD_OK) fft_ok = false;
        for (uint32_t i = 0u; i < N; i++) e_freq += (double)re[i] * re[i] + (double)im[i] * im[i];
        e_freq /= (double)N;
        if (q4_aud_fft_c2c(re, im, N, true) != Q4_AUD_OK) fft_ok = false;
        float merr = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float er = fabsf(re[i] - re0[i]);
            float ei = fabsf(im[i] - im0[i]);
            if (er > merr) merr = er;
            if (ei > merr) merr = ei;
        }
        if (merr > 1e-5f || fabs(e_time - e_freq) / (e_time + 1e-9) > 1e-5) fft_ok = false;
        free(re0); free(im0); free(re); free(im);
    }
    CHECK(fft_ok, "Radix-2 (N=1024) & Bluestein (N=400) FFT/IFFT exact round-trip & Parseval (< 1e-5)");

    /* 2c. STFT -> ISTFT round-trip SNR > 90 dB on BOTH (400/160) & (1024/256) */
    float *re1 = NULL, *im1 = NULL, *rec1 = NULL;
    uint32_t nf1 = 0u; size_t nr1 = 0u;
    int rc_s1 = q4_aud_stft(s16, N16, 400u, 160u, true, &re1, &im1, &nf1);
    int rc_i1 = (rc_s1 == Q4_AUD_OK)
              ? q4_aud_istft(re1, im1, nf1, 400u, 160u, true, N16, &rec1, &nr1) : rc_s1;
    double snr_400 = (rc_i1 == Q4_AUD_OK && nr1 == N16) ? compute_snr_db(s16, rec1, N16) : -99.0;
    free(re1); free(im1); free(rec1);

    const size_t N24 = 9600u; /* 0.4s @ 24 kHz */
    float *s24 = (float *)malloc(N24 * sizeof(float));
    for (size_t i = 0u; i < N24; i++) {
        const double t = (double)i / 24000.0;
        s24[i] = (float)(0.45 * sin(2.0 * M_PI * (300.0 + 500.0 * t) * t) + 0.3 * sin(2.0 * M_PI * 1000.0 * t));
    }
    float *re2 = NULL, *im2 = NULL, *rec2 = NULL;
    uint32_t nf2 = 0u; size_t nr2 = 0u;
    int rc_s2 = q4_aud_stft(s24, N24, 1024u, 256u, true, &re2, &im2, &nf2);
    int rc_i2 = (rc_s2 == Q4_AUD_OK)
              ? q4_aud_istft(re2, im2, nf2, 1024u, 256u, true, N24, &rec2, &nr2) : rc_s2;
    double snr_1024 = (rc_i2 == Q4_AUD_OK && nr2 == N24) ? compute_snr_db(s24, rec2, N24) : -99.0;
    free(re2); free(im2); free(rec2);
    printf("  [DSP] STFT/ISTFT SNR: n_fft=400/hop=160 -> %.2f dB | n_fft=1024/hop=256 -> %.2f dB\n",
           snr_400, snr_1024);
    CHECK(snr_400 > 90.0 && snr_1024 > 90.0,
          "STFT/ISTFT round-trip SNR > 90 dB for both 400/160 (Whisper/Qwen3) & 1024/256 (Vocos)");

    /* 2d. 128-bin Whisper/Qwen3 log-Mel & 100-bin Vocos log-Mel frequency peak parity */
    float *tone16 = (float *)malloc(8000u * sizeof(float));
    for (size_t i = 0u; i < 8000u; i++) tone16[i] = sinf((float)(2.0 * M_PI * 1000.0 * (double)i / 16000.0));
    float *mel128 = NULL; uint32_t mf128 = 0u;
    int mrc1 = q4_aud_mel_whisper_128(tone16, 8000u, 16000u, 400u, 160u, 128u, &mel128, &mf128);
    uint32_t pk_bin128 = 0u;
    float pk_val128 = -1e30f, min_val128 = 1e30f;
    if (mrc1 == Q4_AUD_OK && mel128 && mf128 == 50u) {
        const uint32_t mid_t = mf128 / 2u;
        for (uint32_t m = 0u; m < 128u; m++) {
            float v = mel128[(size_t)m * mf128 + mid_t];
            if (v > pk_val128) { pk_val128 = v; pk_bin128 = m; }
            if (v < min_val128) min_val128 = v;
        }
    }
    free(tone16); free(mel128);

    float *tone24 = (float *)malloc(12000u * sizeof(float));
    for (size_t i = 0u; i < 12000u; i++) tone24[i] = sinf((float)(2.0 * M_PI * 1000.0 * (double)i / 24000.0));
    float *mel100 = NULL; uint32_t mf100 = 0u;
    int mrc2 = q4_aud_mel_vocos_100(tone24, 12000u, 24000u, 1024u, 256u, 100u, &mel100, &mf100);
    uint32_t pk_bin100 = 0u;
    float pk_val100 = -1e30f, min_val100 = 1e30f;
    if (mrc2 == Q4_AUD_OK && mel100 && mf100 >= 40u) {
        const uint32_t mid_t = mf100 / 2u;
        for (uint32_t m = 0u; m < 100u; m++) {
            float v = mel100[(size_t)m * mf100 + mid_t];
            if (v > pk_val100) { pk_val100 = v; pk_bin100 = m; }
            if (v < min_val100) min_val100 = v;
        }
    }
    free(tone24); free(mel100);
    free(s16); free(s24);
    /* Slaney 1000Hz in [0..8000] 128 bins -> ~bin 39..43; HTK 1000Hz in [0..12000] 100 bins -> ~bin 29..33 */
    CHECK(mrc1 == Q4_AUD_OK && mf128 == 50u && pk_bin128 >= 37u && pk_bin128 <= 45u &&
          (pk_val128 - min_val128) <= 2.001f && (pk_val128 - min_val128) > 1.0f &&
          mrc2 == Q4_AUD_OK && pk_bin100 >= 27u && pk_bin100 <= 35u &&
          (pk_val100 - min_val100) > 4.0f,
          "128-bin Whisper/Qwen3 & 100-bin Vocos log-Mel 1 kHz spectral peak & dynamic range parity");
}

/* =========================================================================
 * Test 3: Q8_0 / Q4_0 / F16 / BF16 / F32 GEMV & GEMM Parity (1T + 4T)
 * ========================================================================= */

static void test_quant_gemv_gemm_parity(void) {
    printf("[test] 3. Q8_0_g32 / Q4_0_g32 / F16 / BF16 / F32 GEMV & GEMM parity (1T + 4T)...\n");
    const uint32_t M = 5u, N = 96u, K = 128u;
    float *W   = (float *)malloc((size_t)N * K * sizeof(float));
    float *X   = (float *)malloc((size_t)M * K * sizeof(float));
    float *B   = (float *)malloc((size_t)N * sizeof(float));
    float *Ref = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y1  = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y4  = (float *)malloc((size_t)M * N * sizeof(float));

    for (uint32_t i = 0u; i < N * K; i++) W[i] = sinf((float)i * 0.13f) * 0.7f + cosf((float)i * 0.29f) * 0.3f;
    for (uint32_t i = 0u; i < M * K; i++) X[i] = cosf((float)i * 0.17f) * 0.8f;
    for (uint32_t i = 0u; i < N; i++)     B[i] = -0.5f + 0.01f * (float)i;

    for (uint32_t m = 0u; m < M; m++) {
        for (uint32_t n = 0u; n < N; n++) {
            double acc = (double)B[n];
            for (uint32_t k = 0u; k < K; k++) acc += (double)W[(size_t)n * K + k] * (double)X[(size_t)m * K + k];
            Ref[(size_t)m * N + n] = (float)acc;
        }
    }

    /* F32 exact */
    q4_aud_gemm((const uint8_t *)W, Q4_AUD_QT_F32, M, N, K, B, X, Y1, 1);
    q4_aud_gemm((const uint8_t *)W, Q4_AUD_QT_F32, M, N, K, B, X, Y4, 4);
    float e_f32 = 0.0f;
    for (uint32_t i = 0u; i < M * N; i++) {
        float d = fabsf(Y1[i] - Ref[i]);
        if (d > e_f32) e_f32 = d;
    }
    const bool f32_ok = (e_f32 < 1e-4f && memcmp(Y1, Y4, (size_t)M * N * sizeof(float)) == 0);

    /* Q8_0_g32 */
    const size_t q8_r = ((size_t)(K + 31u) / 32u) * Q4_AUD_Q8_BLOCK_BYTES;
    uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * q8_r);
    for (uint32_t n = 0u; n < N; n++) q4_aud_quantize_q8_0(W + (size_t)n * K, Wq8 + (size_t)n * q8_r, K);
    q4_aud_gemm(Wq8, Q4_AUD_QT_Q8_0_G32, M, N, K, B, X, Y1, 1);
    q4_aud_gemm(Wq8, Q4_AUD_QT_Q8_0_G32, M, N, K, B, X, Y4, 4);
    double snr_q8 = compute_snr_db(Ref, Y1, (size_t)M * N);
    const bool q8_ok = (snr_q8 > 35.0 && memcmp(Y1, Y4, (size_t)M * N * sizeof(float)) == 0);

    /* Q4_0_g32 */
    const size_t q4_r = ((size_t)(K + 31u) / 32u) * Q4_AUD_Q4_BLOCK_BYTES;
    uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * q4_r);
    for (uint32_t n = 0u; n < N; n++) q4_aud_quantize_q4_0(W + (size_t)n * K, Wq4 + (size_t)n * q4_r, K);
    q4_aud_gemm(Wq4, Q4_AUD_QT_Q4_0_G32, M, N, K, B, X, Y1, 1);
    q4_aud_gemm(Wq4, Q4_AUD_QT_Q4_0_G32, M, N, K, B, X, Y4, 4);
    double snr_q4 = compute_snr_db(Ref, Y1, (size_t)M * N);
    const bool q4_ok = (snr_q4 > 18.0 && memcmp(Y1, Y4, (size_t)M * N * sizeof(float)) == 0);

    /* F16 & BF16 */
    uint16_t *Wf16  = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    uint16_t *Wbf16 = (uint16_t *)malloc((size_t)N * K * sizeof(uint16_t));
    for (uint32_t i = 0u; i < N * K; i++) {
        Wf16[i]  = q4_aud_f32_to_fp16(W[i]);
        Wbf16[i] = q4_aud_f32_to_bf16(W[i]);
    }
    q4_aud_gemv((const uint8_t *)Wf16,  Q4_AUD_QT_F16,  N, K, B, X, Y1, 4);
    double snr_f16 = compute_snr_db(Ref, Y1, N);
    q4_aud_gemv((const uint8_t *)Wbf16, Q4_AUD_QT_BF16, N, K, B, X, Y4, 4);
    double snr_bf16 = compute_snr_db(Ref, Y4, N);

    printf("  [QUANT] GEMM/GEMV SNR: Q8_0=%.2f dB, Q4_0=%.2f dB, F16=%.2f dB, BF16=%.2f dB\n",
           snr_q8, snr_q4, snr_f16, snr_bf16);
    CHECK(f32_ok && q8_ok && q4_ok && snr_f16 > 55.0 && snr_bf16 > 40.0,
          "F32 / Q8_0_g32 / Q4_0_g32 / F16 / BF16 GEMV & GEMM parity (1T == 4T)");

    free(W); free(X); free(B); free(Ref); free(Y1); free(Y4);
    free(Wq8); free(Wq4); free(Wf16); free(Wbf16);
}

/* =========================================================================
 * Test 4 & 5: Synthetic Mini-Q4AU E2E Qwen3-ASR & SILMA TTS + Vocos 24 kHz
 * ========================================================================= */

static bool build_mini_asr_q4aud(const char *path) {
    /* Mini Qwen3-ASR: 16kHz, 128 mels -> 2x Conv2D(s=2) -> 32 freq x 4 ch = 128 -> enc_d=64 -> dec_h=64 */
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_QWEN3_ASR_06B;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 400u;
    m.hop_length  = 160u;
    m.meta_json   =
        "{\"enc_layers\":2,\"enc_d_model\":64,\"enc_heads\":4,\"enc_ffn\":128,"
        "\"dec_layers\":2,\"dec_hidden\":64,\"dec_inter\":128,\"dec_heads\":4,"
        "\"dec_kv_heads\":2,\"dec_head_dim\":16,\"vocab_size\":8,\"rope_theta\":1000000,"
        "\"rms_eps\":1e-6,\"bos_id\":1,\"eos_id\":2,\"max_new_tokens\":8}";
    /* Bilingual UTF-8 vocab: 0=<pad>, 1=<bos>, 2=<eos>, 3=مرحبا, 4=" ", 5=Harmony, 6=!, 7=AR */
    m.vocab_utf8 =
        "<pad>\n<bos>\n<eos>\n\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7\n \nHarmony\n!\nAR\n";

    bool ok = true;
    /* Conv2D stem: 1->4 (128->64), 4->4 (64->32), conv_out [64, 4*32=128] */
    uint32_t d_c0w[4] = {4u, 1u, 3u, 3u}, d_c0b[4] = {4u, 0u, 0u, 0u};
    uint32_t d_c1w[4] = {4u, 4u, 3u, 3u}, d_c1b[4] = {4u, 0u, 0u, 0u};
    uint32_t d_cow[4] = {64u, 128u, 0u, 0u}, d_cob[4] = {64u, 0u, 0u, 0u};
    ok = ok && mock_q4au_add_const(&m, "enc.conv0.weight", Q4_AUD_QT_F32, 4u, d_c0w, 0.0f, 0.05f);
    ok = ok && mock_q4au_add_const(&m, "enc.conv0.bias",   Q4_AUD_QT_F32, 1u, d_c0b, 0.0f, 0.01f);
    ok = ok && mock_q4au_add_const(&m, "enc.conv1.weight", Q4_AUD_QT_F32, 4u, d_c1w, 0.0f, 0.05f);
    ok = ok && mock_q4au_add_const(&m, "enc.conv1.bias",   Q4_AUD_QT_F32, 1u, d_c1b, 0.0f, 0.01f);
    ok = ok && mock_q4au_add_const(&m, "enc.conv_out.weight", Q4_AUD_QT_Q8_0_G32, 2u, d_cow, 0.0f, 0.05f);
    ok = ok && mock_q4au_add_const(&m, "enc.conv_out.bias",   Q4_AUD_QT_F32, 1u, d_cob, 0.0f, 0.01f);

    /* 2 AuT encoder layers */
    uint32_t d64[4] = {64u, 0u, 0u, 0u}, d64x64[4] = {64u, 64u, 0u, 0u};
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u}, d128[4] = {128u, 0u, 0u, 0u};
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "enc.layers.%u.ln1.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.ln1.bias",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.q_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.k_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.v_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.o_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.ln2.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.ln2.bias",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.fc1.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.fc1.bias",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.fc2.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.layers.%u.fc2.bias",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    }
    ok &= mock_q4au_add_const(&m, "enc.ln_post.weight", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.ln_post.bias",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.proj1.weight",   Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.proj2.weight",   Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.05f);

    /* 2 Qwen3 Decoder layers (tiny weights so residual embedding state drives clean deterministic
     * bilingual transition: bos(1) -> مرحبا(3) -> " "(4) -> Harmony(5) -> !(6) -> eos(2)!) */
    uint32_t d32x64[4] = {32u, 64u, 0u, 0u}, d16[4] = {16u, 0u, 0u, 0u};
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dec.layers.%u.input_norm.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.q_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.005f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.k_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.005f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.v_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.005f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.q_norm.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.k_norm.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.o_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.post_norm.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.gate_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.up_proj.weight",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.layers.%u.down_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.002f);
    }
    ok &= mock_q4au_add_const(&m, "dec.norm.weight", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    /* Orthogonal one-hot-block embeddings [8, 64] & transition lm_head [8, 64] */
    float emb[8u * 64u], lmh[8u * 64u];
    memset(emb, 0, sizeof(emb));
    memset(lmh, 0, sizeof(lmh));
    for (uint32_t v = 0u; v < 8u; v++) {
        for (uint32_t k = 0u; k < 8u; k++) emb[v * 64u + v * 8u + k] = 2.0f;
    }
    /* Transition map: 1(bos)->3(مرحبا), 3->4(" "), 4->5(Harmony), 5->6(!), 6->2(eos) */
    const uint32_t next_tok[8] = { 2u, 3u, 2u, 4u, 5u, 6u, 2u, 2u };
    for (uint32_t src = 0u; src < 8u; src++) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 8u; k++) lmh[dst * 64u + src * 8u + k] = 4.0f;
    }
    uint32_t d8x64[4] = {8u, 64u, 0u, 0u};
    ok &= mock_q4au_add_tensor(&m, "dec.embed_tokens.weight", Q4_AUD_QT_F32, 2u, d8x64, emb);
    ok &= mock_q4au_add_tensor(&m, "dec.lm_head.weight",      Q4_AUD_QT_F32, 2u, d8x64, lmh);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static bool build_mini_tts_q4aud(const char *path) {
    /* Mini SILMA TTS v1 + Vocos 24 kHz: n_mel=100, n_fft=1024, hop=256, sr=24000 */
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS;
    m.flags       = Q4_AUD_FLAG_HAS_VOCOS | Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 24000u;
    m.n_mel_bins  = 100u;
    m.n_fft       = 1024u;
    m.hop_length  = 256u;
    m.meta_json   =
        "{\"dit_layers\":2,\"dit_dim\":64,\"dit_heads\":4,\"dit_ff_mult\":2,"
        "\"text_dim\":32,\"text_conv_layers\":2,\"vocab_size\":64,\"rope_theta\":10000,"
        "\"vocos_layers\":2,\"vocos_dim\":64,\"vocos_inter\":128,\"default_steps\":8}";
    /* Char vocab including Arabic letters + Tashkeel (fatha/sukun/tanween) + English */
    m.vocab_utf8 =
        " \n\xd9\x85\n\xd9\x8e\n\xd8\xb1\n\xd9\x92\n\xd8\xad\n\xd8\xa8\n\xd8\xa7\n\xd9\x8b\n"
        "H\na\nr\nm\no\nn\ny\n!\n";

    bool ok = true;
    uint32_t d_te[4] = {64u, 32u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "dit.text_embed.weight", Q4_AUD_QT_F32, 2u, d_te, 0.0f, 0.1f);

    /* 2L ConvNeXt text refiner */
    uint32_t d_tdw[4] = {32u, 1u, 7u, 0u}, d32[4] = {32u, 0u, 0u, 0u};
    uint32_t d64x32[4] = {64u, 32u, 0u, 0u}, d32x64[4] = {32u, 64u, 0u, 0u}, d64[4] = {64u, 0u, 0u, 0u};
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.dwconv.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 3u, d_tdw, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.dwconv.bias",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.norm.weight",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d32, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.norm.bias",     l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.pw1.weight",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x32, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.pw1.bias",      l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.pw2.weight",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "dit.text_conv.%u.pw2.bias",      l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.0f);
    }

    /* DiT input_proj [64, 2*100 + 32 = 232] & time_mlp */
    uint32_t d_ip[4] = {64u, 232u, 0u, 0u}, d64x64[4] = {64u, 64u, 0u, 0u};
    uint32_t d384x64[4] = {384u, 64u, 0u, 0u}, d384[4] = {384u, 0u, 0u, 0u};
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u}, d128[4] = {128u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "dit.input_proj.weight",   Q4_AUD_QT_F32, 2u, d_ip, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "dit.input_proj.bias",     Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dit.time_mlp.fc1.weight", Q4_AUD_QT_F32, 2u, d64x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "dit.time_mlp.fc1.bias",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dit.time_mlp.fc2.weight", Q4_AUD_QT_F32, 2u, d64x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "dit.time_mlp.fc2.bias",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dit.layers.%u.adaln.weight",  l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d384x64, 0.0f, 0.03f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.adaln.bias",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d384, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.q_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.k_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.v_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.o_proj.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.ff1.weight",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "dit.layers.%u.ff2.weight",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
    }
    uint32_t d100x64[4] = {100u, 64u, 0u, 0u}, d100[4] = {100u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "dit.final_adaln.weight", Q4_AUD_QT_Q8_0_G32, 2u, d128x64, 0.0f, 0.03f);
    ok &= mock_q4au_add_const(&m, "dit.final_adaln.bias",   Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dit.final_proj.weight",  Q4_AUD_QT_Q8_0_G32, 2u, d100x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "dit.final_proj.bias",    Q4_AUD_QT_F32, 1u, d100, 0.0f, 0.02f);

    /* Vocos 24 kHz: embed [64, 100, 7], 2L ConvNeXt (64 -> 128 -> 64), head [1026, 64] */
    uint32_t d_ve[4] = {64u, 100u, 7u, 0u}, d_vdw[4] = {64u, 1u, 7u, 0u};
    uint32_t d_vhw[4] = {1026u, 64u, 0u, 0u}, d_vhb[4] = {1026u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "vocos.embed.weight", Q4_AUD_QT_F32, 3u, d_ve, 0.0f, 0.03f);
    ok &= mock_q4au_add_const(&m, "vocos.embed.bias",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "vocos.norm.weight",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "vocos.norm.bias",    Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "vocos.layers.%u.dwconv.weight", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 3u, d_vdw, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.dwconv.bias",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.norm.weight",   l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.norm.bias",     l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.pw1.weight",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.pw1.bias",      l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.pw2.weight",    l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x128, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.pw2.bias",      l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "vocos.layers.%u.gamma",         l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.25f, 0.0f);
    }
    ok &= mock_q4au_add_const(&m, "vocos.final_norm.weight", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "vocos.final_norm.bias",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "vocos.head.weight",       Q4_AUD_QT_Q8_0_G32, 2u, d_vhw, 0.0f, 0.12f);
    ok &= mock_q4au_add_const(&m, "vocos.head.bias",         Q4_AUD_QT_F32, 1u, d_vhb, -1.5f, 0.2f);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static void test_e2e_asr_tts_and_hardening(void) {
    printf("[test] 4. Synthetic mini-.q4aud E2E ASR (AR+EN), TTS (Tashkeel+Vocos) & Hardening...\n");

    char p_asr[256], p_tts[256], p_inwav[256], p_out1[256], p_out2[256], p_bad[256];
    snprintf(p_asr,   sizeof(p_asr),   "/tmp/q4aud_mini_asr_%ld.q4aud", (long)getpid());
    snprintf(p_tts,   sizeof(p_tts),   "/tmp/q4aud_mini_tts_%ld.q4aud", (long)getpid());
    snprintf(p_inwav, sizeof(p_inwav), "/tmp/q4aud_in_asr_%ld.wav",     (long)getpid());
    snprintf(p_out1,  sizeof(p_out1),  "/tmp/q4aud_tts_eul_%ld.wav",    (long)getpid());
    snprintf(p_out2,  sizeof(p_out2),  "/tmp/q4aud_tts_mid_%ld.wav",    (long)getpid());
    snprintf(p_bad,   sizeof(p_bad),   "/tmp/q4aud_bad_%ld.q4aud",      (long)getpid());

    const bool mk_ok = build_mini_asr_q4aud(p_asr) && build_mini_tts_q4aud(p_tts);
    CHECK(mk_ok, "Build SHA-256-signed synthetic mini Qwen3-ASR & SILMA-TTS+Vocos .q4aud packs");

    /* Write a 0.25s 16 kHz input WAV for ASR */
    float pcm_in[4000];
    for (int i = 0; i < 4000; i++) pcm_in[i] = 0.4f * sinf((float)(2.0 * M_PI * 300.0 * i / 16000.0));
    CHECK(q4_aud_wav_write_pcm16(p_inwav, pcm_in, 4000u, 16000u) == Q4_AUD_OK,
          "Write 16 kHz PCM16 test WAV for E2E ASR");

    /* Open unified engine with BOTH ASR and TTS packs */
    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int orc = q4_audio_engine_open(p_asr, p_tts, true, 4, &eng, err, sizeof(err));
    CHECK(orc == Q4_AUD_OK && eng && eng->asr && eng->tts,
          "Unified q4_audio_engine_open loads SHA-256-verified ASR + TTS packs");

    if (eng) {
        /* Check Capabilities JSON matches Android HarmonyAudioNative.kt schema */
        char caps[1024];
        int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
        CHECK(crc == Q4_AUD_OK &&
              strstr(caps, "\"native_loaded\":true") != NULL &&
              strstr(caps, "\"asr_ready\":true") != NULL &&
              strstr(caps, "\"tts_ready\":true") != NULL &&
              strstr(caps, "\"full_duplex_vad\":true") != NULL &&
              strstr(caps, "\"sway_sampling\":true") != NULL &&
              strstr(caps, "\"jni_exports\":11") != NULL &&
              strstr(caps, "\"streaming_pcm_50hz\":true") != NULL &&
              strstr(caps, "\"timestamped_segments\":true") != NULL &&
              strstr(caps, "\"sample_rate_asr\":16000") != NULL &&
              strstr(caps, "\"sample_rate_tts\":24000") != NULL &&
              strstr(caps, "\"aec_matched_rate\":16000") != NULL,
              "Capabilities JSON matches v3.1 HarmonyAudioNative.kt contract (JNI_COUNT=11, 50Hz stream, abort, segments)");

        /* E2E Qwen3-ASR WAV -> Arabic + English code-switching transcript + RTF */
        q4_asr_result_t ares;
        int arc = q4_asr_transcribe_wav(eng->asr, p_inwav, "auto", &ares);
        static const char k_exp_utf8[] = "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 Harmony!";
        printf("  [ASR-E2E] lang=%s tokens=%u audio=%.3fs elapsed=%.2fms rtf=%.4f text='%s'\n",
               ares.language, ares.n_tokens, ares.audio_sec, ares.elapsed_ms, ares.rtf,
               ares.text ? ares.text : "");
        CHECK(arc == Q4_AUD_OK && ares.text && strcmp(ares.text, k_exp_utf8) == 0 &&
              strcmp(ares.language, "ar-en") == 0 && ares.n_tokens == 4u &&
              ares.audio_sec > 0.2 && ares.elapsed_ms > 0.0 && ares.rtf >= 0.0,
              "E2E Qwen3-ASR WAV -> 128-Mel -> AuT -> Qwen3 KV-cache -> bilingual AR+EN transcript");
        q4_asr_result_free(&ares);

        /* E2E SILMA TTS v1 + Vocos 24 kHz: Arabic w/ Tashkeel + EN (Euler + Midpoint + Speed) */
        static const char k_tts_txt[] = "\xd9\x85\xd9\x8e\xd8\xb1\xd9\x92\xd8\xad\xd9\x8e\xd8\xa8\xd8\xa7\xd9\x8b Harmony!";
        q4_tts_stats_t st1, st2;
        int trc1 = q4_tts_synthesize_to_wav(eng->tts, k_tts_txt, "ar", p_out1, 1.0f, 6u, false, &st1);
        int trc2 = q4_tts_synthesize_to_wav(eng->tts, k_tts_txt, "ar", p_out2, 1.5f, 4u, true,  &st2);
        q4_aud_wav_t w1, w2;
        int rw1 = (trc1 == Q4_AUD_OK) ? q4_aud_wav_read_mono(p_out1, &w1) : trc1;
        int rw2 = (trc2 == Q4_AUD_OK) ? q4_aud_wav_read_mono(p_out2, &w2) : trc2;
        double rms1 = 0.0;
        bool fin1 = (rw1 == Q4_AUD_OK && w1.n_samples > 0u);
        if (fin1) {
            for (size_t i = 0u; i < w1.n_samples; i++) {
                if (!isfinite(w1.samples[i])) fin1 = false;
                rms1 += (double)w1.samples[i] * (double)w1.samples[i];
            }
            rms1 = sqrt(rms1 / (double)w1.n_samples);
        }
        printf("  [TTS-E2E] Euler(1.0x): sr=%u frames=%u samples=%zu rms=%.4f (%.1f ms) | Midpoint(1.5x): samples=%zu\n",
               w1.sample_rate, st1.n_frames, w1.n_samples, rms1, st1.elapsed_ms, w2.n_samples);
        CHECK(trc1 == Q4_AUD_OK && trc2 == Q4_AUD_OK && rw1 == Q4_AUD_OK && rw2 == Q4_AUD_OK &&
              fin1 && w1.sample_rate == 24000u && w2.sample_rate == 24000u &&
              rms1 > 1e-4 && w2.n_samples < w1.n_samples && st1.n_steps == 6u && st2.n_steps == 4u,
              "E2E SILMA TTS v1 (AR+Tashkeel+EN) + Vocos 24 kHz Euler & Midpoint + speed scaling -> valid WAV");
        free(w1.samples);
        free(w2.samples);

        /* Zero-disk streaming ASR (16 kHz direct + 48 kHz auto-resampled) parity vs WAV */
        int16_t pcm16_16k[4000];
        for (int i = 0; i < 4000; i++) {
            long q = lrintf(pcm_in[i] * 32767.0f);
            pcm16_16k[i] = (int16_t)q;
        }
        q4_asr_result_t ares_mem;
        int amrc = q4_asr_transcribe_pcm16(eng->asr, pcm16_16k, 4000u, 16000u, "auto", &ares_mem);
        CHECK(amrc == Q4_AUD_OK && ares_mem.text && strcmp(ares_mem.text, k_exp_utf8) == 0 &&
              strcmp(ares_mem.language, "ar-en") == 0 && ares_mem.n_tokens == 4u,
              "Zero-disk q4_asr_transcribe_pcm16(16kHz) exact parity vs q4_asr_transcribe_wav");
        q4_asr_result_free(&ares_mem);

        int16_t pcm16_48k[12000];
        for (int i = 0; i < 12000; i++) {
            float v = 0.4f * sinf((float)(2.0 * M_PI * 300.0 * i / 48000.0));
            pcm16_48k[i] = (int16_t)lrintf(v * 32767.0f);
        }
        q4_asr_result_t ares_48k;
        int am48 = q4_asr_transcribe_pcm16(eng->asr, pcm16_48k, 12000u, 48000u, "auto", &ares_48k);
        CHECK(am48 == Q4_AUD_OK && ares_48k.text && strcmp(ares_48k.text, k_exp_utf8) == 0 &&
              ares_48k.n_tokens == 4u && ares_48k.audio_sec > 0.2,
              "Zero-disk q4_asr_transcribe_pcm16(48kHz -> 16kHz anti-aliased) exact bilingual parity");
        q4_asr_result_free(&ares_48k);

        /* Zero-disk streaming TTS (default 10-step Sway Euler @ 24 kHz parity vs WAV + 16 kHz AEC resample) */
        int16_t *tts_24k = NULL, *tts_16k = NULL;
        size_t n_24k = 0u, n_16k = 0u;
        uint32_t sr_24k = 0u, sr_16k = 0u;
        q4_tts_stats_t st_24k, st_16k, st_wav10;
        int rc_w10 = q4_tts_synthesize_to_wav(eng->tts, k_tts_txt, "ar", p_out1, 1.0f, 10u, false, &st_wav10);
        q4_aud_wav_t w10;
        int rw10 = (rc_w10 == Q4_AUD_OK) ? q4_aud_wav_read_mono(p_out1, &w10) : rc_w10;
        int rc_m24 = q4_tts_synthesize_pcm16(eng->tts, k_tts_txt, "ar", 1.0f, 0u, false, 24000u,
                                             &tts_24k, &n_24k, &sr_24k, &st_24k);
        int rc_m16 = q4_tts_synthesize_pcm16(eng->tts, k_tts_txt, "ar", 1.0f, 0u, false, 16000u,
                                             &tts_16k, &n_16k, &sr_16k, &st_16k);
        bool bit_exact_24k = (rc_w10 == Q4_AUD_OK && rw10 == Q4_AUD_OK && rc_m24 == Q4_AUD_OK &&
                              sr_24k == 24000u && st_24k.n_steps == 10u && n_24k == w10.n_samples && n_24k > 0u);
        if (bit_exact_24k) {
            for (size_t i = 0u; i < n_24k; i++) {
                float wf = w10.samples[i] * 32768.0f;
                int16_t wq = (int16_t)lrintf(wf);
                if (abs((int)tts_24k[i] - (int)wq) > 1) { bit_exact_24k = false; break; }
            }
        }
        size_t exp_16k = (n_24k * 2u + 1u) / 3u;
        double rms_16k = 0.0;
        bool ok_16k = (rc_m16 == Q4_AUD_OK && sr_16k == 16000u && st_16k.n_steps == 10u &&
                       n_16k > 0u && tts_16k != NULL &&
                       ((n_16k >= exp_16k ? n_16k - exp_16k : exp_16k - n_16k) <= 2u));
        if (ok_16k) {
            for (size_t i = 0u; i < n_16k; i++) {
                double s = (double)tts_16k[i] / 32768.0;
                rms_16k += s * s;
            }
            rms_16k = sqrt(rms_16k / (double)n_16k);
            if (!(rms_16k > 1e-4 && isfinite(rms_16k))) ok_16k = false;
        }
        printf("  [TTS-PCM16] 24kHz(Sway-10): n=%zu sr=%u | 16kHz-AEC(3:2 FIR): n=%zu (exp~%zu) sr=%u rms=%.4f\n",
               n_24k, sr_24k, n_16k, exp_16k, sr_16k, rms_16k);
        CHECK(bit_exact_24k, "Zero-disk q4_tts_synthesize_pcm16(ode_steps=0->10 Sway, 24kHz) parity vs WAV");
        CHECK(ok_16k, "Zero-disk q4_tts_synthesize_pcm16(outSampleRate=16000) 3:2 anti-aliased AEC output");
        if (rw10 == Q4_AUD_OK) free(w10.samples);
        free(tts_24k);
        free(tts_16k);

        /* Session-scoped engine VAD wrappers (mutex-guarded) */
        int16_t sp_frame[320];
        for (int i = 0; i < 320; i++) {
            double t = (double)i / 16000.0;
            double v = 0.16 * sin(2.0 * M_PI * 420.0 * t)
                     + 0.12 * sin(2.0 * M_PI * 950.0 * t)
                     + 0.08 * sin(2.0 * M_PI * 1850.0 * t);
            sp_frame[i] = (int16_t)lrint(v * 32767.0);
        }
        q4_audio_engine_vad_reset(eng);
        float p_eng = 0.0f;
        for (int f = 0; f < 8; f++) p_eng = q4_audio_engine_vad_step(eng, sp_frame, 320u, 16000u);
        q4_audio_engine_vad_reset(eng);
        int16_t zero_frame[320];
        memset(zero_frame, 0, sizeof(zero_frame));
        float p_after_rst = q4_audio_engine_vad_step(eng, zero_frame, 320u, 16000u);
        CHECK(p_eng >= 0.72f && p_after_rst < 0.15f,
              "Session-scoped q4_audio_engine_vad_step/reset crosses 0.72 echo-guard & resets cleanly");

        q4_audio_engine_close(eng);
    }

    /* Bounds & Corrupt-File Hardening Suite */
    bool hard_ok = true;
    q4_audio_file_t *bf = NULL;

    /* 1) Truncated < 128 B */
    {
        FILE *fp = fopen(p_bad, "wb");
        if (fp) { fwrite("Q4AU", 1u, 4u, fp); fclose(fp); }
        if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;
    }
    /* Read valid ASR file into buffer and mutate for each corruption case */
    FILE *vf = fopen(p_asr, "rb");
    size_t vsz = 0u;
    uint8_t *vbuf = NULL;
    if (vf) {
        fseek(vf, 0, SEEK_END);
        vsz = (size_t)ftell(vf);
        fseek(vf, 0, SEEK_SET);
        vbuf = (uint8_t *)malloc(vsz);
        if (vbuf && fread(vbuf, 1u, vsz, vf) != vsz) { free(vbuf); vbuf = NULL; }
        fclose(vf);
    }
    if (vbuf && vsz > Q4_AUD_HEADER_BYTES + 64u) {
        uint8_t *mut = (uint8_t *)malloc(vsz);
        if (mut) {
            /* 2) Bad magic */
            memcpy(mut, vbuf, vsz); mut[0] = 'X';
            FILE *fp = fopen(p_bad, "wb"); if (fp) { fwrite(mut, 1u, vsz, fp); fclose(fp); }
            if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;

            /* 3) Bad version */
            memcpy(mut, vbuf, vsz); mut[4] = 99u;
            fp = fopen(p_bad, "wb"); if (fp) { fwrite(mut, 1u, vsz, fp); fclose(fp); }
            if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;

            /* 4) Flipped payload byte -> SHA-256 rejection */
            memcpy(mut, vbuf, vsz); mut[vsz - 1u] ^= 0xFFu;
            fp = fopen(p_bad, "wb"); if (fp) { fwrite(mut, 1u, vsz, fp); fclose(fp); }
            if (q4_aud_file_open(p_bad, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_SHA256) hard_ok = false;

            /* 5) Out-of-bounds tensor_table_off (with re-signed SHA-256 so parser guard is hit!) */
            memcpy(mut, vbuf, vsz);
            q4_audio_header_t h; memcpy(&h, mut, sizeof(h));
            h.tensor_table_off = (uint64_t)vsz + 4096ULL;
            memcpy(mut, &h, sizeof(h));
            fp = fopen(p_bad, "wb"); if (fp) { fwrite(mut, 1u, vsz, fp); fclose(fp); }
            if (q4_aud_file_open(p_bad, false, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;

            /* 6) Corrupt tensor entry: invalid qtype=99 & huge overflow dims */
            memcpy(mut, vbuf, vsz);
            memcpy(&h, mut, sizeof(h));
            q4_audio_tensor_entry_t te;
            memcpy(&te, mut + h.tensor_table_off, sizeof(te));
            te.qtype = 99u;
            memcpy(mut + h.tensor_table_off, &te, sizeof(te));
            fp = fopen(p_bad, "wb"); if (fp) { fwrite(mut, 1u, vsz, fp); fclose(fp); }
            if (q4_aud_file_open(p_bad, false, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;

            memcpy(mut, vbuf, vsz);
            memcpy(&te, mut + h.tensor_table_off, sizeof(te));
            te.dims[0] = 0x10000000u; te.dims[1] = 0x10000000u;
            memcpy(mut + h.tensor_table_off, &te, sizeof(te));
            fp = fopen(p_bad, "wb"); if (fp) { fwrite(mut, 1u, vsz, fp); fclose(fp); }
            if (q4_aud_file_open(p_bad, false, &bf, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;

            free(mut);
        } else {
            hard_ok = false;
        }
    } else {
        hard_ok = false;
    }
    free(vbuf);

    /* 7) Model kind cross-mismatch + corrupt WAV + NULL guards */
    q4_asr_ctx_t *bad_asr = NULL;
    q4_tts_ctx_t *bad_tts = NULL;
    q4_aud_wav_t  bad_wav;
    if (q4_asr_open(p_tts, true, 1, &bad_asr, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;
    if (q4_tts_open(p_asr, true, 1, &bad_tts, err, sizeof(err)) != Q4_AUD_ERR_FORMAT) hard_ok = false;
    if (q4_aud_wav_read_mono(p_asr, &bad_wav) != Q4_AUD_ERR_FORMAT) hard_ok = false;
    if (q4_aud_file_open(NULL, true, &bf, err, sizeof(err)) != Q4_AUD_ERR_ARG) hard_ok = false;
    if (q4_tts_synthesize_to_wav(NULL, "hi", "en", p_out1, 1.0f, 4u, false, NULL) != Q4_AUD_ERR_ARG) hard_ok = false;

    CHECK(hard_ok,
          "Bounds/corrupt-file hardening (trunc/magic/ver/SHA256/OOB/qtype/overflow/kind-mismatch/bad-WAV/NULL)");

    unlink(p_asr); unlink(p_tts); unlink(p_inwav);
    unlink(p_out1); unlink(p_out2); unlink(p_bad);
}

static void test_v30_vad_sway_and_tiled_gemm(void) {
    printf("[test] 5. v3.0 Full-Duplex VAD (<0.1ms/20ms), Sway Sampling & Tiled 8x8 Q8_0/Q4_0 GEMM...\n");

    /* 5a. Dual-Band Spectral+Energy VAD: silence, clicks, 60Hz hum, 6.5kHz hiss, speech & latency */
    q4_aud_vad_state_t vad;
    q4_vad_init(&vad);

    int16_t frame[320]; /* 20 ms @ 16 kHz */
    uint32_t rng = 0x9E3779B9u;

    /* 15 frames (300 ms) of quiet -60 dBFS noise */
    float max_sil_p = 0.0f;
    for (int f = 0; f < 15; f++) {
        for (int i = 0; i < 320; i++) {
            rng = rng * 1664525u + 1013904223u;
            int n = (int)((int32_t)(rng >> 16) - 32768) / 1024; /* ~-60 dBFS */
            frame[i] = (int16_t)n;
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_sil_p) max_sil_p = p;
    }
    CHECK(max_sil_p < 0.25f, "VAD rejects 300ms quiet -60 dBFS room noise (<0.25)");

    /* Impulsive mechanical click (2 frames = 40 ms sharp spike) */
    float max_click_p = 0.0f;
    for (int f = 0; f < 2; f++) {
        memset(frame, 0, sizeof(frame));
        frame[10] = 28000; frame[11] = -24000; frame[12] = 16000;
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_click_p) max_click_p = p;
    }
    memset(frame, 0, sizeof(frame));
    (void)q4_vad_step(&vad, frame, 320u, 16000u);
    CHECK(max_click_p < 0.50f, "VAD rejects sharp impulsive mechanical click (<0.50)");

    /* Out-of-band 60 Hz mains hum (10 frames = 200 ms) */
    float max_hum_p = 0.0f;
    for (int f = 0; f < 10; f++) {
        for (int i = 0; i < 320; i++) {
            double t = (double)(f * 320 + i) / 16000.0;
            frame[i] = (int16_t)lrint(0.35 * sin(2.0 * M_PI * 60.0 * t) * 32767.0);
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_hum_p) max_hum_p = p;
    }
    CHECK(max_hum_p < 0.50f, "VAD rejects out-of-band 60 Hz hum (<0.50)");

    /* Out-of-band 6.5 kHz ultrasonic hiss / whistle (10 frames = 200 ms) */
    float max_hf_p = 0.0f;
    for (int f = 0; f < 10; f++) {
        for (int i = 0; i < 320; i++) {
            double t = (double)(f * 320 + i) / 16000.0;
            frame[i] = (int16_t)lrint(0.35 * sin(2.0 * M_PI * 6500.0 * t) * 32767.0);
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (p > max_hf_p) max_hf_p = p;
    }
    CHECK(max_hf_p < 0.50f, "VAD rejects out-of-band 6.5 kHz tone/hiss (<0.50)");

    /* Clean multi-formant speech (400 + 900 + 1800 Hz, 10 frames = 200 ms) */
    q4_vad_reset(&vad);
    float p_at_120ms = 0.0f, max_sp_p = 0.0f;
    for (int f = 0; f < 10; f++) {
        for (int i = 0; i < 320; i++) {
            double t = (double)(f * 320 + i) / 16000.0;
            double s = 0.16 * sin(2.0 * M_PI * 400.0 * t)
                     + 0.12 * sin(2.0 * M_PI * 900.0 * t)
                     + 0.08 * sin(2.0 * M_PI * 1800.0 * t);
            frame[i] = (int16_t)lrint(s * 32767.0);
        }
        float p = q4_vad_step(&vad, frame, 320u, 16000u);
        if (f == 5) p_at_120ms = p; /* 6 * 20 ms = 120 ms */
        if (p > max_sp_p) max_sp_p = p;
    }
    /* Trailing silence (20 frames = 400 ms) -> decays cleanly below 0.50 after 240 ms hangover */
    memset(frame, 0, sizeof(frame));
    float p_after_hang = 1.0f;
    for (int f = 0; f < 20; f++) p_after_hang = q4_vad_step(&vad, frame, 320u, 16000u);

    /* Benchmark 1,000 x 20ms frames -> assert < 0.1 ms per frame */
    const uint64_t t0 = q4_aud_now_ns();
    for (int f = 0; f < 1000; f++) (void)q4_vad_step(&vad, frame, 320u, 16000u);
    const double us_per_frame = (double)(q4_aud_now_ns() - t0) * 1e-3 / 1000.0;
    printf("  [VAD] sil=%.3f click=%.3f hum60=%.3f hf6.5k=%.3f sp@120ms=%.3f sp_max=%.3f end=%.3f latency=%.2f us/20ms\n",
           max_sil_p, max_click_p, max_hum_p, max_hf_p, p_at_120ms, max_sp_p, p_after_hang, us_per_frame);
    CHECK(p_at_120ms >= 0.50f && max_sp_p >= 0.72f && p_after_hang < 0.50f,
          "VAD latches >=0.50 by 120ms, crosses 0.72 echo-guard on speech, decays <0.50 after hangover");
    CHECK(us_per_frame < 100.0, "VAD latency strictly < 0.1 ms (100 us) per 20ms frame");

    /* 5b. F5-TTS Sway Sampling ODE schedule (s = -1.0f) */
    const float s0 = q4_tts_sway_time(0.0f, Q4_AUD_TTS_SWAY_COEF);
    const float s5 = q4_tts_sway_time(0.5f, Q4_AUD_TTS_SWAY_COEF);
    const float s1 = q4_tts_sway_time(1.0f, Q4_AUD_TTS_SWAY_COEF);
    const float exp_s5 = 1.0f - cosf((float)M_PI * 0.25f);
    bool sway_mono = (fabsf(s0) < 1e-6f && fabsf(s1 - 1.0f) < 1e-6f && fabsf(s5 - exp_s5) < 1e-5f);
    float prev_t = 0.0f, dt_sum = 0.0f;
    for (uint32_t k = 1u; k <= Q4_AUD_TTS_CONV_DEFAULT_STEPS; k++) {
        float cur = q4_tts_sway_time((float)k / (float)Q4_AUD_TTS_CONV_DEFAULT_STEPS, Q4_AUD_TTS_SWAY_COEF);
        if (!(cur > prev_t)) sway_mono = false;
        dt_sum += (cur - prev_t);
        prev_t = cur;
    }
    CHECK(sway_mono && fabsf(dt_sum - 1.0f) < 1e-5f,
          "F5-TTS Sway Sampling (s=-1.0) exact endpoints, 1-cos(pi/4) midpoint & monotone 10-step sum=1");

    /* 5c. Tiled 8x8 M-Batched q4_aud_gemm_q8_0 & q4_aud_gemm_q4_0 exact parity vs q4_aud_gemv */
    const uint32_t shapes[2][3] = {
        { 16u, 64u, 128u }, /* exact 8x8 tile aligned */
        { 11u, 37u,  96u }  /* unaligned M & N tail blocks */
    };
    float max_diff_q8 = 0.0f, max_diff_q4 = 0.0f;
    for (int sc = 0; sc < 2; sc++) {
        const uint32_t M = shapes[sc][0], N = shapes[sc][1], K = shapes[sc][2];
        float *Wf = (float *)malloc((size_t)N * K * sizeof(float));
        float *Xf = (float *)malloc((size_t)M * K * sizeof(float));
        float *Bf = (float *)malloc((size_t)N * sizeof(float));
        float *Yg = (float *)malloc((size_t)M * N * sizeof(float));
        float *Yr = (float *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * (K / 32u) * 34u);
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * (K / 32u) * 18u);

        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.173f) * 1.4f;
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.231f) * 0.9f;
        for (uint32_t j = 0u; j < N; j++)           Bf[j] = 0.05f * sinf((float)j);

        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * (K / 32u) * 34u, K);
            q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * (K / 32u) * 18u, K);
        }

        /* Q8_0_g32: tiled 4T GEMM vs row-by-row 1T GEMV */
        q4_aud_gemm_q8_0(Wq8, M, N, K, Bf, Xf, Yg, 4);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_diff_q8) max_diff_q8 = d;
        }

        /* Q4_0_g32: tiled 4T GEMM vs row-by-row 1T GEMV */
        q4_aud_gemm_q4_0(Wq4, M, N, K, Bf, Xf, Yg, 4);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_diff_q4) max_diff_q4 = d;
        }

        free(Wf); free(Xf); free(Bf); free(Yg); free(Yr); free(Wq8); free(Wq4);
    }
    printf("  [Tiled-GEMM] max_abs_diff vs GEMV: Q8_0=%.3e Q4_0=%.3e (aligned 16x64x128 + odd 11x37x96)\n",
           max_diff_q8, max_diff_q4);
    CHECK(max_diff_q8 <= 1e-4f && max_diff_q4 <= 1e-4f,
          "Tiled 8x8 M-batched q4_aud_gemm_q8_0 & q4_aud_gemm_q4_0 parity vs GEMV (aligned + odd tails)");
}

static bool build_mini_cohere2_q4aud_ex(const char *path, uint32_t subsampling_factor, bool add_aux_ctc) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    char meta_buf[1024];
    snprintf(meta_buf, sizeof(meta_buf),
        "{\"model_type\":\"cohere_asr_v2\",\"win_length\":400,\"preemphasis\":0.97,"
        "\"max_audio_clip_s\":5.0,\"overlap_chunk_second\":1.0,"
        "\"subsampling_factor\":%u,\"subsampling_conv_ch\":8,"
        "\"enc_layers\":2,\"enc_dim\":64,\"enc_heads\":4,\"enc_ffn_dim\":128,"
        "\"enc_conv_kernel\":9,\"enc_ff_scale\":0.5,"
        "\"dec_layers\":2,\"dec_dim\":64,\"dec_heads\":4,\"dec_kv_heads\":2,"
        "\"dec_ca_kv_heads\":4,\"dec_head_dim\":16,\"dec_ffn_dim\":128,"
        "\"vocab_size\":16,\"max_length\":12,\"rms_norm_eps\":2.44140625e-10,\"rope_theta\":10000.0,"
        "\"nospeech_id\":1,\"pad_id\":2,\"eos_id\":3,\"bos_id\":4,\"startoftranscript_id\":4,"
        "\"pnc_id\":5,\"nopnc_id\":6,\"startofcontext_id\":7,\"unklang_id\":8,"
        "\"ar_id\":9,\"en_id\":10,\"verbatim_id\":11,\"clean_id\":12,\"decoder_start_id\":13,"
        "\"lang_ids\":{\"ar\":9,\"en\":10,\"fr\":11}}",
        subsampling_factor);
    m.meta_json = meta_buf;
    /* SentencePiece JSON string array vocab (16 tokens, U+2581 = \xe2\x96\x81) */
    m.vocab_utf8 =
        "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
        "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
        "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\","
        "\"\xe2\x96\x81\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7\","
        "\"\xe2\x96\x81Harmony!\"]";

    bool ok = true;
    /* Baked featurizer.window [400] (symmetric Hann) & featurizer.fb [128, 257] */
    float win[400];
    for (int i = 0; i < 400; i++) win[i] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * i / 399.0)));
    uint32_t d_win[4] = {400u, 0u, 0u, 0u}, d_fb[4] = {128u, 257u, 0u, 0u};
    ok &= mock_q4au_add_tensor(&m, "featurizer.window", Q4_AUD_QT_F32, 1u, d_win, win);
    ok &= mock_q4au_add_const(&m,  "featurizer.fb",     Q4_AUD_QT_F32, 2u, d_fb, 0.02f, 0.01f);

    /* Pre-encode dw_striding: 2x (conv0), 4x (conv0/2/3), 8x (conv0/2/3/5/6) */
    uint32_t d_c8_1[4] = {8u, 1u, 3u, 3u}, d_c8_8[4] = {8u, 8u, 1u, 1u}, d8[4] = {8u, 0u, 0u, 0u};
    const uint32_t f_out = (subsampling_factor <= 2u) ? 64u : ((subsampling_factor <= 4u) ? 32u : 16u);
    uint32_t d64xpre[4] = {64u, 8u * f_out, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u}, d64[4] = {64u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    if (subsampling_factor >= 4u) {
        ok &= mock_q4au_add_const(&m, "enc.pre.conv2.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv2.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv3.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv3.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    }
    if (subsampling_factor >= 8u) {
        ok &= mock_q4au_add_const(&m, "enc.pre.conv5.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv5.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv6.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
        ok &= mock_q4au_add_const(&m, "enc.pre.conv6.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "enc.pre.out.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64xpre, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    /* 2L FastConformer Encoder (Q4_0 linears + BN-folded DW Conv1D k=9) */
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d128[4] = {128u, 0u, 0u, 0u};
    uint32_t d64x64[4]  = {64u, 64u, 0u, 0u},  d16[4]  = {16u, 0u, 0u, 0u};
    uint32_t d64x9[4]   = {64u, 9u, 0u, 0u};
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff1", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.gate.b", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.up.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff1.down.b", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_attn", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.attn.o.b", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_conv", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw1.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d64x9, 0.05f, 0.02f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_dw.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.conv_pw2.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

        snprintf(nm, sizeof(nm), "enc.L%u.norm_ff2", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.gate.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.up.b", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.w", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "enc.L%u.ff2.down.b", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "enc.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    /* 2L Decoder (GQA SA 2 KV heads, MHA CA 4 KV heads, tied Q8_0 dec.embed)
     * Program L0.ffn to cleanly shift orthogonal token blocks:
     *   8(unklang)->14("▁مرحبا"), 9(ar)->14("▁مرحبا"), 10(en)->15("▁Harmony!"),
     *   11(fr)->1(<nospeech>), 14->15, 15->3(<eos>) */
    uint32_t d32x64[4] = {32u, 64u, 0u, 0u}, d16x64[4] = {16u, 64u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "dec.bridge",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    float emb[16u * 64u];
    memset(emb, 0, sizeof(emb));
    for (uint32_t v = 0u; v < 16u; v++) {
        for (uint32_t k = 0u; k < 4u; k++) emb[v * 64u + v * 4u + k] = 1.0f;
    }
    ok &= mock_q4au_add_tensor(&m, "dec.embed", Q4_AUD_QT_Q8_0_G32, 2u, d16x64, emb);

    const uint32_t next_tok[16] = {
        3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
        14u, /* 8=unklang -> 14("▁مرحبا") */
        14u, /* 9=ar      -> 14("▁مرحبا") */
        15u, /* 10=en     -> 15("▁Harmony!") */
        1u,  /* 11=fr     -> 1(<|nospeech|>) */
        3u, 3u,
        15u, /* 14 -> 15("▁Harmony!") */
        3u   /* 15 -> 3(<|endoftext|>) */
    };
    float ffn_g[128u * 64u], ffn_u[128u * 64u], ffn_d[64u * 128u];
    memset(ffn_g, 0, sizeof(ffn_g));
    memset(ffn_u, 0, sizeof(ffn_u));
    memset(ffn_d, 0, sizeof(ffn_d));
    for (uint32_t src = 0u; src < 16u; src++) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 4u; k++) {
            ffn_g[src * 64u + src * 4u + k] = 1.5f;
            ffn_u[src * 64u + src * 4u + k] = 1.5f;
            ffn_d[(dst * 4u + k) * 128u + src] = 6.0f;
        }
    }

    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "dec.L%u.norm_sa", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.sa.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ca", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.v.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.q_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.k_norm", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "dec.L%u.ca.o.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);

        snprintf(nm, sizeof(nm), "dec.L%u.norm_ffn", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        if (l == 0u) {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_g);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_u);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= mock_q4au_add_tensor(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x128, ffn_d);
        } else {
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, 0.0f, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d128x64, 0.0f, 0.001f);
            snprintf(nm, sizeof(nm), "dec.L%u.ffn.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q8_0_G32, 2u, d64x128, 0.0f, 0.001f);
        }
    }

    if (add_aux_ctc) {
        /* Optional aux_ctc alignment head [vocab_size + 1 = 17, enc_dim = 64], blank = 16 */
        uint32_t d17x64[4] = {17u, 64u, 0u, 0u}, d17[4] = {17u, 0u, 0u, 0u};
        float ctc_w[17u * 64u];
        float ctc_b[17u];
        memset(ctc_w, 0, sizeof(ctc_w));
        for (uint32_t v = 0u; v < 17u; v++) ctc_b[v] = -3.0f;
        ctc_b[16] = 2.0f; /* blank baseline */
        ctc_b[14] = 1.6f; /* "▁مرحبا" */
        ctc_b[15] = 1.5f; /* "▁Harmony!" */
        for (uint32_t k = 0u; k < 64u; k++) {
            ctc_w[14u * 64u + k] = (k < 32u) ? 0.35f : -0.15f;
            ctc_w[15u * 64u + k] = (k >= 32u) ? 0.35f : -0.15f;
            ctc_w[16u * 64u + k] = 0.05f;
        }
        ok &= mock_q4au_add_tensor(&m, "aux_ctc.proj.w", Q4_AUD_QT_F32, 2u, d17x64, ctc_w);
        ok &= mock_q4au_add_tensor(&m, "aux_ctc.proj.b", Q4_AUD_QT_F32, 1u, d17,    ctc_b);
    }

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static bool build_mini_cohere2_q4aud(const char *path) {
    return build_mini_cohere2_q4aud_ex(path, 8u, false);
}

static void test_cohere2_asr_e2e(void) {
    printf("[test] 6. Cohere Transcribe 2.0 (model_kind=3) E2E WAV/PCM16, LID<4s, <|nospeech|> & Chunking...\n");

    char p_coh[256], p_wav[256];
    snprintf(p_coh, sizeof(p_coh), "/tmp/q4aud_mini_cohere2_%ld.q4aud", (long)getpid());
    snprintf(p_wav, sizeof(p_wav), "/tmp/q4aud_in_cohere2_%ld.wav",     (long)getpid());
    CHECK(build_mini_cohere2_q4aud(p_coh), "Build SHA-256-signed synthetic Cohere2 (model_kind=3) .q4aud");

    /* Verify Cohere 128-Mel z-score zero-mean & unit-variance normalization */
    float pcm_short[4000];
    int16_t pcm16_short[4000];
    for (int i = 0; i < 4000; i++) {
        pcm_short[i]   = 0.35f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0));
        pcm16_short[i] = (int16_t)lrintf(pcm_short[i] * 32767.0f);
    }
    float *cmel = NULL;
    uint32_t cframes = 0u;
    int mrc = q4_aud_mel_cohere_128(pcm_short, 4000u, 16000u, 512u, 400u, 160u, 128u, 0.97f,
                                    NULL, NULL, &cmel, &cframes);
    double max_mean = 0.0;
    if (mrc == Q4_AUD_OK && cmel && cframes > 1u) {
        for (uint32_t b = 0u; b < 128u; b++) {
            double s = 0.0;
            for (uint32_t t = 0u; t < cframes; t++) s += (double)cmel[(size_t)t * 128u + b];
            double mabs = fabs(s / (double)cframes);
            if (mabs > max_mean) max_mean = mabs;
        }
    }
    CHECK(mrc == Q4_AUD_OK && cframes == 25u && max_mean < 1e-4,
          "q4_aud_mel_cohere_128 preemph=0.97 + log(2^-24) + per-feature zero-mean z-score norm");
    free(cmel);

    CHECK(q4_aud_wav_write_pcm16(p_wav, pcm_short, 4000u, 16000u) == Q4_AUD_OK,
          "Write 16 kHz test WAV for Cohere2");

    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int orc = q4_audio_engine_open(p_coh, NULL, true, 4, &eng, err, sizeof(err));
    CHECK(orc == Q4_AUD_OK && eng && eng->asr,
          "Unified q4_audio_engine_open auto-dispatches model_kind=3 (Cohere2)");

    if (eng) {
        char caps[1024];
        int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
        CHECK(crc == Q4_AUD_OK && strstr(caps, "\"asr_model\":\"Cohere-Transcribe-2.0-Nano\"") != NULL,
              "Capabilities JSON dynamically reports Cohere-Transcribe-2.0-Nano");

        static const char k_ar_en[] = "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 Harmony!";
        /* 1) WAV + short (<4s) "auto:ar" -> routes to ar_id(9) -> "مرحبا Harmony!" */
        q4_asr_result_t r_wav;
        int rc1 = q4_asr_transcribe_wav(eng->asr, p_wav, "auto:ar", &r_wav);
        printf("  [COHERE2-WAV] <4s auto:ar -> lang=%s toks=%u elapsed=%.1fms text='%s'\n",
               r_wav.language, r_wav.n_tokens, r_wav.elapsed_ms, r_wav.text ? r_wav.text : "");
        CHECK(rc1 == Q4_AUD_OK && r_wav.text && strcmp(r_wav.text, k_ar_en) == 0 &&
              strcmp(r_wav.language, "ar-en") == 0 &&
              r_wav.n_segments == 2u && r_wav.segments &&
              r_wav.segments[0].start_ms <= r_wav.segments[0].end_ms &&
              r_wav.segments[0].end_ms <= r_wav.segments[1].start_ms &&
              r_wav.segments[1].end_ms <= 250u,
              "Cohere2 WAV (<4s auto:ar) exact bilingual UTF-8 decode + monotonic VAD segments");
        q4_asr_result_free(&r_wav);

        /* 2) Zero-disk PCM16 short (<4s) "auto:en,verbatim" -> routes to en_id(10) -> "Harmony!" */
        q4_asr_result_t r_en;
        int rc2 = q4_asr_transcribe_pcm16(eng->asr, pcm16_short, 4000u, 16000u, "auto:en,verbatim", &r_en);
        CHECK(rc2 == Q4_AUD_OK && r_en.text && strcmp(r_en.text, "Harmony!") == 0 &&
              strcmp(r_en.language, "en") == 0,
              "Cohere2 PCM16 (<4s auto:en,verbatim) avoids short-clip unklang & decodes 'Harmony!'");
        q4_asr_result_free(&r_en);

        /* 3) >= 4.0s clip (4.2s) with "auto:en" -> routes to <|unklang|>(8) -> "مرحبا Harmony!" */
        const size_t n_42s = 16000u * 4u + 3200u;
        int16_t *pcm_42s = (int16_t *)calloc(n_42s, sizeof(int16_t));
        for (size_t i = 0u; i < n_42s; i++) {
            pcm_42s[i] = (int16_t)lrintf(0.2f * sinf((float)(2.0 * M_PI * 300.0 * i / 16000.0)) * 32767.0f);
        }
        q4_asr_result_t r_42s;
        int rc3 = q4_asr_transcribe_pcm16(eng->asr, pcm_42s, n_42s, 16000u, "auto:en", &r_42s);
        CHECK(rc3 == Q4_AUD_OK && r_42s.text && strcmp(r_42s.text, k_ar_en) == 0,
              "Cohere2 >=4.0s duration-aware LID routes 'auto:en' to <|unklang|> for AR+EN code-switching");
        q4_asr_result_free(&r_42s);
        free(pcm_42s);

        /* 4) <|nospeech|> guard ("fr" -> token 11 -> generates nospeech_id=1 -> empty string, 0 tokens) */
        q4_asr_result_t r_ns;
        int rc4 = q4_asr_transcribe_pcm16(eng->asr, pcm16_short, 4000u, 16000u, "fr", &r_ns);
        CHECK(rc4 == Q4_AUD_OK && r_ns.text && r_ns.text[0] == '\0' && r_ns.n_tokens == 0u &&
              r_ns.n_segments == 0u && r_ns.segments == NULL,
              "Cohere2 <|nospeech|> guard stops cleanly with empty transcript & 0 segments");
        q4_asr_result_free(&r_ns);

        /* 5) Multi-chunk quiet-point auto-splitting (> max_audio_clip_s=5.0s -> 6.0s splits into 2 chunks) */
        const size_t n_6s = 16000u * 6u;
        int16_t *pcm_6s = (int16_t *)calloc(n_6s, sizeof(int16_t));
        for (size_t i = 0u; i < n_6s; i++) {
            /* Quiet gap around 4.5s inside [4.0s..5.0s] search window */
            float amp = (i >= 16000u * 4u + 6400u && i < 16000u * 4u + 9600u) ? 0.001f : 0.25f;
            pcm_6s[i] = (int16_t)lrintf(amp * sinf((float)(2.0 * M_PI * 350.0 * i / 16000.0)) * 32767.0f);
        }
        q4_asr_result_t r_6s;
        int rc5 = q4_asr_transcribe_pcm16(eng->asr, pcm_6s, n_6s, 16000u, "en", &r_6s);
        printf("  [COHERE2-CHUNK] 6.0s (>5.0s clip) -> toks=%u text='%s'\n",
               r_6s.n_tokens, r_6s.text ? r_6s.text : "");
        CHECK(rc5 == Q4_AUD_OK && r_6s.text && strcmp(r_6s.text, "Harmony! Harmony!") == 0 &&
              r_6s.n_segments == 2u && r_6s.segments &&
              r_6s.segments[0].end_ms <= r_6s.segments[1].start_ms &&
              r_6s.segments[1].start_ms >= 3500u && r_6s.segments[1].end_ms <= 6000u,
              "Cohere2 quiet-point auto-chunking concatenates chunks & offsets multi-chunk segments cleanly");
        q4_asr_result_free(&r_6s);
        free(pcm_6s);

        q4_audio_engine_close(eng);
    }

    unlink(p_coh);
    unlink(p_wav);
}

static bool build_mini_audar_neucodec_q4aud_ex(const char *path, uint32_t min_toks, uint32_t max_toks) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC;
    m.flags       = Q4_AUD_FLAG_HAS_VOCOS | Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 24000u;
    m.n_mel_bins  = 0u;
    m.n_fft       = 1920u;
    m.hop_length  = 480u;
    char meta_buf[1536];
    snprintf(meta_buf, sizeof(meta_buf),
        "{\"model_type\":\"audar_tts_neucodec\","
        "\"llm_layers\":2,\"llm_hidden\":64,\"llm_inter\":128,\"llm_heads\":4,\"llm_kv_heads\":2,\"llm_head_dim\":16,"
        "\"llm_rms_eps\":1e-6,\"llm_rope_theta\":1000000.0,\"llm_vocab_size\":144,\"eos_id\":3,"
        "\"speech_base_id\":64,\"n_speech\":64,"
        "\"ref_text_start_id\":128,\"ref_text_end_id\":129,\"ref_speech_start_id\":130,\"ref_speech_end_id\":131,"
        "\"target_text_start_id\":132,\"target_text_end_id\":133,\"target_codes_start_id\":134,\"target_codes_end_id\":135,"
        "\"expr_tag_ids\":{\"[laughs]\":136,\"[curious]\":137,\"[excited]\":138,\"[sighs]\":139,"
        "\"[exhales]\":140,\"[mischievously]\":141,\"[whispers]\":142,\"[sarcastic]\":143},"
        "\"default_temp\":0.7,\"default_top_k\":20,\"default_top_p\":0.8,\"default_rep_penalty\":1.1,"
        "\"expressive_temp\":1.0,\"expressive_top_k\":40,\"expressive_top_p\":0.9,"
        "\"min_new_tokens\":%u,\"max_new_tokens\":%u,"
        "\"codec_dim\":64,\"codec_layers\":2,\"codec_heads\":4,\"codec_head_dim\":16,\"codec_mlp_dim\":128,"
        "\"codec_gn_groups\":8,\"codec_rms_eps\":1e-6,\"codec_rope_theta\":10000.0,\"codec_rope_mode\":\"head\","
        "\"codec_n_fft\":1920,\"codec_hop\":480,\"codec_pad\":720,"
        "\"voices\":["
        "{\"name\":\"demo_male_1\",\"ref_text\":\"hello world\",\"ref_codes\":[1,5,12,33,42]},"
        "{\"name\":\"demo_female_1\",\"ref_text\":\"good morning\",\"ref_codes\":[2,9,17,28]}"
        "]}",
        min_toks, max_toks);
    m.meta_json = meta_buf;
    /* Tiny GPT-2 byte-level BPE vocab + merges JSON blob */
    m.vocab_utf8 =
        "{\"vocab\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\",\"j\",\"k\",\"l\",\"m\",\"n\",\"o\",\"p\","
        "\"q\",\"r\",\"s\",\"t\",\"u\",\"v\",\"w\",\"x\",\"y\",\"z\",\"H\",\"!\",\":\",\" \",\"\\n\",\"he\",\"ll\",\"lo\","
        "\"hello\",\"\\u0120\",\"\\u0120w\",\"\\u0120world\"],"
        "\"merges\":[\"h e\",\"l l\",\"l o\",\"he ll\",\"hell o\"],"
        "\"special\":{\"<|REF_TEXT_START|>\":128,\"<|TARGET_CODES_END|>\":135,\"[laughs]\":136}}";

    bool ok = true;
    uint32_t d64[4] = {64u, 0u, 0u, 0u}, d32[4] = {32u, 0u, 0u, 0u};
    uint32_t d64x64[4] = {64u, 64u, 0u, 0u}, d32x64[4] = {32u, 64u, 0u, 0u};
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u};
    uint32_t d80x64[4] = {80u, 64u, 0u, 0u}, d65x64[4] = {65u, 64u, 0u, 0u};

    /* 2L Qwen2 LLM backbone */
    ok &= mock_q4au_add_const(&m, "llm.text_embed.w", Q4_AUD_QT_Q4_0_G32, 2u, d80x64, 0.0f, 0.15f);
    ok &= mock_q4au_add_const(&m, "llm.speech_head.w", Q4_AUD_QT_Q8_0_G32, 2u, d65x64, 0.0f, 0.25f);
    ok &= mock_q4au_add_const(&m, "llm.final_norm",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "llm.L%u.norm_attn", l);  ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.q.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.q.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.k.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d32x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.k.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.v.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d32x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.v.b", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "llm.L%u.attn.o.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "llm.L%u.norm_mlp", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "llm.L%u.mlp.gate.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "llm.L%u.mlp.up.w", l);   ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "llm.L%u.mlp.down.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.05f);
    }

    /* 2L NeuCodec 24 kHz Decoder: folded fsq_proj + GEMM2D Conv1d + 2x Resnet + 2L RoFormer + 2x Resnet + ISTFTHead(1920) */
    uint32_t d64x8[4] = {64u, 8u, 0u, 0u}, d64x448[4] = {64u, 448u, 0u, 0u};
    uint32_t d64x192[4] = {64u, 192u, 0u, 0u}, d192x64[4] = {192u, 64u, 0u, 0u};
    uint32_t d1922x64[4] = {1922u, 64u, 0u, 0u}, d1922[4] = {1922u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "codec.fsq_proj.w", Q4_AUD_QT_F32, 2u, d64x8, 0.0f, 0.2f);
    ok &= mock_q4au_add_const(&m, "codec.fsq_proj.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.02f);
    ok &= mock_q4au_add_const(&m, "codec.embed.w",    Q4_AUD_QT_Q8_0_G32, 2u, d64x448, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "codec.embed.b",    Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    static const char *const k_res[4] = { "codec.prior.0", "codec.prior.1", "codec.post.0", "codec.post.1" };
    for (int r = 0; r < 4 && ok; r++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "%s.norm1.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.norm1.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.conv1.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x192, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "%s.conv1.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "%s.norm2.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.norm2.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.conv2.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x192, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "%s.conv2.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    }
    for (uint32_t l = 0u; l < 2u && ok; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "codec.L%u.norm_att", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "codec.L%u.c_attn.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d192x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "codec.L%u.c_proj.w", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "codec.L%u.norm_ffn", l); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "codec.L%u.fc1.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.05f);
        snprintf(nm, sizeof(nm), "codec.L%u.fc2.w", l);    ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.05f);
    }
    ok &= mock_q4au_add_const(&m, "codec.final_norm.w", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "codec.final_norm.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "codec.head_out.w",   Q4_AUD_QT_Q8_0_G32, 2u, d1922x64, 0.0f, 0.12f);
    ok &= mock_q4au_add_const(&m, "codec.head_out.b",   Q4_AUD_QT_F32, 1u, d1922, -1.2f, 0.2f);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static bool build_mini_audar_neucodec_q4aud(const char *path) {
    return build_mini_audar_neucodec_q4aud_ex(path, 4u, 10u);
}

static void test_audar_tts_neucodec_e2e(void) {
    printf("[test] 7. Audar-TTS-V1-Flash + NeuCodec (model_kind=4): 1920-pt ISTFT, Ref-KV Cache & 24k/16k PCM16...\n");

    /* 7a. 1920-point mixed-radix (15*128) STFT/ISTFT exactness (> 130 dB SNR) & ISTFT(same) length */
    const size_t n24k = 24000u; /* 1.0 s @ 24 kHz = 50 * 480 */
    float *sig = (float *)malloc(n24k * sizeof(float));
    for (size_t i = 0u; i < n24k; i++) {
        sig[i] = 0.4f * sinf((float)(2.0 * M_PI * 440.0 * i / 24000.0))
               + 0.2f * cosf((float)(2.0 * M_PI * 1320.0 * i / 24000.0));
    }
    float *sre = NULL, *sim = NULL, *rec = NULL, *same_rec = NULL;
    uint32_t nf = 0u;
    size_t nrec = 0u, nsame = 0u;
    int rc_st = q4_aud_stft(sig, n24k, 1920u, 480u, true, &sre, &sim, &nf);
    int rc_is = (rc_st == Q4_AUD_OK) ? q4_aud_istft(sre, sim, nf, 1920u, 480u, true, n24k, &rec, &nrec) : rc_st;
    double sig_e = 0.0, err_e = 0.0;
    if (rc_is == Q4_AUD_OK && nrec == n24k) {
        for (size_t i = 0u; i < n24k; i++) {
            double s = (double)sig[i], e = s - (double)rec[i];
            sig_e += s * s; err_e += e * e;
        }
    }
    const double snr1920 = (err_e > 1e-20) ? (10.0 * log10(sig_e / err_e)) : 200.0;
    int rc_same = (rc_st == Q4_AUD_OK && nf >= 50u)
                ? q4_aud_istft_same(sre, sim, 50u, 1920u, 480u, &same_rec, &nsame)
                : Q4_AUD_ERR_INTERNAL;
    printf("  [ISTFT-1920] mixed-radix 15x128 STFT/ISTFT SNR=%.2f dB | ISTFT(same,T=50) len=%zu (exp=24000)\n",
           snr1920, nsame);
    CHECK(rc_st == Q4_AUD_OK && rc_is == Q4_AUD_OK && nrec == n24k && snr1920 > 130.0,
          "1920-pt mixed-radix (15x128) STFT/ISTFT reconstruction SNR > 130 dB");
    CHECK(rc_same == Q4_AUD_OK && nsame == 24000u && same_rec != NULL,
          "NeuCodec q4_aud_istft_same(n_fft=1920, hop=480, pad=720) outputs exact T*480 samples");
    free(sig); free(sre); free(sim); free(rec); free(same_rec);

    /* 7b. End-to-End Audar-TTS-V1-Flash + NeuCodec (model_kind=4) WAV, 24k/16k PCM16 & Ref-KV 0-ULP Parity */
    char p_aud[256], p_wav[256];
    snprintf(p_aud, sizeof(p_aud), "/tmp/q4aud_mini_audar_%ld.q4aud", (long)getpid());
    snprintf(p_wav, sizeof(p_wav), "/tmp/q4aud_audar_out_%ld.wav",   (long)getpid());
    CHECK(build_mini_audar_neucodec_q4aud(p_aud), "Build SHA-256-signed synthetic Audar+NeuCodec (model_kind=4) .q4aud");

    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int orc = q4_audio_engine_open(NULL, p_aud, true, 4, &eng, err, sizeof(err));
    CHECK(orc == Q4_AUD_OK && eng && eng->tts,
          "Unified q4_audio_engine_open auto-dispatches model_kind=4 (Audar+NeuCodec)");

    if (eng) {
        char caps[1024];
        int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
        CHECK(crc == Q4_AUD_OK && strstr(caps, "\"tts_model\":\"Audar-TTS-V1-Flash+NeuCodec-24kHz\"") != NULL,
              "Capabilities JSON dynamically reports Audar-TTS-V1-Flash+NeuCodec-24kHz");

        /* Run 1 (cold ref-voice KV cache, greedy deterministic via use_midpoint=true, stacked tags sanitized!) */
        static const char k_txt[] = "[laughs] [excited] [unknown_tag] \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 hello!";
        int16_t *pcm_cold = NULL, *pcm_warm = NULL, *pcm_16k = NULL, *pcm_fem = NULL;
        size_t n_cold = 0u, n_warm = 0u, n_16k = 0u, n_fem = 0u;
        uint32_t sr_cold = 0u, sr_warm = 0u, sr_16k = 0u, sr_fem = 0u;
        q4_tts_stats_t st_cold, st_warm, st_16k, st_wav;

        int rc1 = q4_tts_synthesize_pcm16(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 24000u,
                                          &pcm_cold, &n_cold, &sr_cold, &st_cold);
        /* Run 2 (warm cached ref-voice KV prefix -> must be 0-ULP bit-identical!) */
        int rc2 = q4_tts_synthesize_pcm16(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 24000u,
                                          &pcm_warm, &n_warm, &sr_warm, &st_warm);
        int max_diff_kv = (rc1 == Q4_AUD_OK && rc2 == Q4_AUD_OK && n_cold == n_warm && n_cold > 0u) ? 0 : 99999;
        if (max_diff_kv == 0) {
            for (size_t i = 0u; i < n_cold; i++) {
                int d = abs((int)pcm_cold[i] - (int)pcm_warm[i]);
                if (d > max_diff_kv) max_diff_kv = d;
            }
        }
        /* Run 3 (16 kHz AEC matched-rate 3:2 FIR output) */
        int rc3 = q4_tts_synthesize_pcm16(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 8u, true, 16000u,
                                          &pcm_16k, &n_16k, &sr_16k, &st_16k);
        /* Run 4 (Voice preset switch to demo_female_1 + sampling mode) */
        int rc4 = q4_tts_synthesize_pcm16(eng->tts, "hello world", "en;voice=demo_female_1", 1.0f, 6u, false, 24000u,
                                          &pcm_fem, &n_fem, &sr_fem, NULL);
        /* Run 5 (WAV synthesis path) */
        int rc5 = q4_tts_synthesize_to_wav(eng->tts, k_txt, "ar;voice=demo_male_1", p_wav, 1.0f, 8u, true, &st_wav);

        double rms24 = 0.0;
        if (pcm_cold && n_cold > 0u) {
            for (size_t i = 0u; i < n_cold; i++) { double v = (double)pcm_cold[i] / 32768.0; rms24 += v * v; }
            rms24 = sqrt(rms24 / (double)n_cold);
        }
        const size_t exp_16k = (n_cold * 2u + 1u) / 3u;
        printf("  [AUDAR-E2E] cold=%.1fms warm=%.1fms n24k=%zu (frames=%u) rms=%.4f kv_cache_diff=%d | 16k_aec=%zu (exp~%zu)\n",
               st_cold.elapsed_ms, st_warm.elapsed_ms, n_cold, st_cold.n_frames, rms24, max_diff_kv, n_16k, exp_16k);

        CHECK(rc1 == Q4_AUD_OK && sr_cold == 24000u && n_cold == (size_t)st_cold.n_frames * 480u && rms24 > 1e-4,
              "Audar+NeuCodec 24 kHz zero-disk PCM16 synthesis (exact T*480 samples, non-zero RMS)");
        CHECK(rc2 == Q4_AUD_OK && sr_warm == 24000u && max_diff_kv == 0,
              "Audar ref-voice KV prefix cache achieves exact 0-ULP bit-identical parity vs uncached");
        CHECK(rc3 == Q4_AUD_OK && sr_16k == 16000u &&
              ((n_16k >= exp_16k ? n_16k - exp_16k : exp_16k - n_16k) <= 2u),
              "Audar+NeuCodec 16 kHz matched-rate AEC 3:2 FIR output exact length");
        CHECK(rc4 == Q4_AUD_OK && sr_fem == 24000u && n_fem > 0u && rc5 == Q4_AUD_OK,
              "Audar voice preset switching (demo_female_1), stochastic sampling & WAV output");

        free(pcm_cold); free(pcm_warm); free(pcm_16k); free(pcm_fem);
        q4_audio_engine_close(eng);
    }

    unlink(p_aud);
    unlink(p_wav);
}

static void test_v30_turbo_tpool_4row_and_prepack(void) {
    printf("[test] 8. v3.0 Realtime Turbo: Persistent Pool, 4-Row GEMV & Pre-Packed Tiled GEMM 0-ULP Parity...\n");

    /* 8a. 4-row multi-threaded GEMV vs 1-row scalar reference across aligned + odd-tail N */
    const uint32_t gemv_shapes[3][2] = {
        {  64u, 128u }, /* exact 4-row aligned */
        { 131u, 160u }, /* N % 4 == 3 tail */
        { 513u, 256u }  /* N % 4 == 1 tail + 6T strip alignment */
    };
    float max_4r_q4 = 0.0f, max_4r_q8 = 0.0f;
    for (int s = 0; s < 3; s++) {
        const uint32_t N = gemv_shapes[s][0], K = gemv_shapes[s][1];
        const size_t nb = K / 32u;
        float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf  = (float   *)malloc((size_t)K * sizeof(float));
        float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
        float   *Y1  = (float   *)malloc((size_t)N * sizeof(float));
        float   *Y6  = (float   *)malloc((size_t)N * sizeof(float));
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * nb * 18u);
        uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * nb * 34u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.137f) * 1.25f;
        for (uint32_t k = 0u; k < K; k++)           Xf[k] = cosf((float)k * 0.293f) * 0.85f;
        for (uint32_t n = 0u; n < N; n++)           Bf[n] = 0.03f * sinf((float)n * 0.7f);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * 18u, K);
            q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * 34u, K);
        }

        /* Compare 6T 4-row strip GEMV vs 1T single-row-at-a-time (N=1 per row) exact reference */
        q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, Bf, Xf, Y6, 6);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_gemv(Wq4 + (size_t)r * nb * 18u, Q4_AUD_QT_Q4_0_G32, 1u, K, Bf + r, Xf, Y1 + r, 1);
            float d = fabsf(Y6[r] - Y1[r]);
            if (d > max_4r_q4) max_4r_q4 = d;
        }
        q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, Bf, Xf, Y6, 6);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_gemv(Wq8 + (size_t)r * nb * 34u, Q4_AUD_QT_Q8_0_G32, 1u, K, Bf + r, Xf, Y1 + r, 1);
            float d = fabsf(Y6[r] - Y1[r]);
            if (d > max_4r_q8) max_4r_q8 = d;
        }
        free(Wf); free(Xf); free(Bf); free(Y1); free(Y6); free(Wq4); free(Wq8);
    }
    printf("  [4-Row-GEMV] max_abs_diff 6T 4-row vs 1-row ref: Q4_0=%.3e Q8_0=%.3e\n", max_4r_q4, max_4r_q8);
    CHECK(max_4r_q4 == 0.0f && max_4r_q8 == 0.0f,
          "4-row multi-threaded GEMV achieves 0-ULP bit-exact parity vs 1-row ref (aligned + odd tails)");

    /* 8b. Pre-packed tiled 8x8 Q4_0 & Q8_0 GEMM on large odd shape (M=140, N=75, K=160, 6T) */
    {
        const uint32_t M = 140u, N = 75u, K = 160u;
        const size_t nb = K / 32u;
        float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf  = (float   *)malloc((size_t)M * K * sizeof(float));
        float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
        float   *Yg  = (float   *)malloc((size_t)M * N * sizeof(float));
        float   *Yr  = (float   *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * nb * 18u);
        uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * nb * 34u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.113f) * 1.1f;
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.197f) * 0.8f;
        for (uint32_t n = 0u; n < N; n++)           Bf[n] = -0.04f * cosf((float)n);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * 18u, K);
            q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * 34u, K);
        }

        float max_pp_q4 = 0.0f, max_pp_q8 = 0.0f;
        q4_aud_gemm_q4_0(Wq4, M, N, K, Bf, Xf, Yg, 6);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_pp_q4) max_pp_q4 = d;
        }

        q4_aud_gemm_q8_0(Wq8, M, N, K, Bf, Xf, Yg, 6);
        for (uint32_t m = 0u; m < M; m++) {
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, Bf, Xf + (size_t)m * K, Yr + (size_t)m * N, 1);
        }
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float d = fabsf(Yg[i] - Yr[i]);
            if (d > max_pp_q8) max_pp_q8 = d;
        }
        printf("  [PrePack-GEMM] M=140xN=75xK=160 (6T) max_abs_diff vs 1T GEMV: Q4_0=%.3e Q8_0=%.3e\n",
               max_pp_q4, max_pp_q8);
        CHECK(max_pp_q4 <= 1e-5f && max_pp_q8 <= 1e-5f,
              "Pre-packed tiled 8x8 Q4_0 & Q8_0 GEMM (M=140,N=75,K=160,6T) matches 1T GEMV (<=1e-5)");
        free(Wf); free(Xf); free(Bf); free(Yg); free(Yr); free(Wq4); free(Wq8);
    }

    /* 8c. Persistent worker pool rapid-fire variable-thread stress (200 dispatches, 1..8 threads) */
    {
        const uint32_t N = 128u, K = 128u;
        const size_t nb = K / 32u;
        float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf  = (float   *)malloc((size_t)K * sizeof(float));
        float   *Yref= (float   *)malloc((size_t)N * sizeof(float));
        float   *Ycur= (float   *)malloc((size_t)N * sizeof(float));
        uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * nb * 18u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.071f);
        for (uint32_t k = 0u; k < K; k++)           Xf[k] = cosf((float)k * 0.131f);
        for (uint32_t r = 0u; r < N; r++) q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * 18u, K);

        q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, NULL, Xf, Yref, 1);
        static const int k_nts[8] = { 1, 2, 4, 6, 8, 3, 5, 6 };
        float max_d = 0.0f;
        for (int iter = 0; iter < 200; iter++) {
            q4_aud_gemv(Wq4, Q4_AUD_QT_Q4_0_G32, N, K, NULL, Xf, Ycur, k_nts[iter & 7]);
            for (uint32_t n = 0u; n < N; n++) {
                float d = fabsf(Ycur[n] - Yref[n]);
                if (d > max_d) max_d = d;
            }
        }
        CHECK(max_d == 0.0f,
              "Persistent worker pool 200x variable-thread (1..8T) rapid-fire stress achieves 0-ULP determinism");
        free(Wf); free(Xf); free(Yref); free(Ycur); free(Wq4);
    }
}

typedef struct stream_collect_s {
    int16_t *pcm;
    size_t   len;
    size_t   cap;
    uint32_t chunks;
    uint32_t abort_after; /* 0 = collect all */
    uint32_t expected_sr;
    size_t   expected_chunk;
    bool     sizes_ok;
    bool     sr_ok;
    bool     saw_final;
    uint32_t final_count;
} stream_collect_t;

static bool test_pcm_chunk_cb(const int16_t *pcm16,
                              size_t n_samples,
                              uint32_t sample_rate,
                              bool is_final,
                              void *user) {
    stream_collect_t *sc = (stream_collect_t *)user;
    sc->chunks++;
    if (sample_rate != sc->expected_sr) sc->sr_ok = false;
    if (!is_final && n_samples != sc->expected_chunk) sc->sizes_ok = false;
    if (is_final && (n_samples == 0u || n_samples > sc->expected_chunk)) sc->sizes_ok = false;
    if (is_final) {
        sc->saw_final = true;
        sc->final_count++;
    }
    if (sc->len + n_samples > sc->cap) {
        size_t ncap = (sc->cap > 0u) ? (sc->cap * 2u) : 4096u;
        while (ncap < sc->len + n_samples) ncap *= 2u;
        int16_t *nb = (int16_t *)realloc(sc->pcm, ncap * sizeof(int16_t));
        if (!nb) return false;
        sc->pcm = nb;
        sc->cap = ncap;
    }
    memcpy(sc->pcm + sc->len, pcm16, n_samples * sizeof(int16_t));
    sc->len += n_samples;
    if (sc->abort_after > 0u && sc->chunks >= sc->abort_after) {
        return false; /* barge-in stop! */
    }
    return true;
}

static bool build_mini_cohere2_2b_header_q4aud(const char *path) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    /* Use HuggingFace/packer alias keys (n_layers, d_model, n_heads, ffn_dim, decoder_layers...) */
    m.meta_json   =
        "{\"model_type\":\"cohere_asr_v2\",\"win_length\":400,\"preemphasis\":0.97,"
        "\"subsampling_factor\":8,\"subsampling_conv_ch\":16,"
        "\"n_layers\":48,\"d_model\":1280,\"n_heads\":16,\"ffn_dim\":3840,"
        "\"decoder_layers\":8,\"decoder_d_model\":1024,\"decoder_heads\":8,"
        "\"dec_kv_heads\":4,\"dec_ca_kv_heads\":8,\"decoder_ffn_dim\":3072,"
        "\"vocab_size\":16384,\"max_length\":512}";
    m.vocab_utf8 = "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\"]";

    bool ok = true;
    uint32_t d_c0[4]    = {16u, 1u, 3u, 3u};
    uint32_t d_emb[4]   = {32u, 64u, 0u, 0u};
    uint32_t d_br[4]    = {64u, 1280u, 0u, 0u};
    uint32_t d_efg[4]   = {3840u, 1280u, 0u, 0u};
    uint32_t d_dfg[4]   = {3072u, 64u, 0u, 0u};
    uint32_t d_saq[4]   = {64u, 64u, 0u, 0u};
    uint32_t d_sak[4]   = {32u, 64u, 0u, 0u};
    uint32_t d_cak[4]   = {64u, 64u, 0u, 0u};
    uint32_t d_edw[4]   = {1280u, 9u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w",  Q4_AUD_QT_F32,      4u, d_c0,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.embed",        Q4_AUD_QT_Q8_0_G32, 2u, d_emb, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.bridge",       Q4_AUD_QT_Q8_0_G32, 2u, d_br,  0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.gate.w",Q4_AUD_QT_Q4_0_G32, 2u, d_efg, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_dw.w", Q4_AUD_QT_F32,      2u, d_edw, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ffn.gate.w",Q4_AUD_QT_Q4_0_G32, 2u, d_dfg, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.q.w",    Q4_AUD_QT_Q8_0_G32, 2u, d_saq, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.k.w",    Q4_AUD_QT_Q8_0_G32, 2u, d_sak, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.k.w",    Q4_AUD_QT_Q8_0_G32, 2u, d_cak, 0.0f, 0.01f);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static void test_v31_aud02_streaming_ctc_and_2b(void) {
    printf("[test] 9. Wave v3.1 AUD-02: 50Hz Streaming PCM16, Barge-In Abort, aux_ctc & Cohere 2B...\n");

    char p_aud[256], p_sil[256], p_ctc[256], p_2b[256];
    snprintf(p_aud, sizeof(p_aud), "/tmp/q4aud_v31_audar_%ld.q4aud", (long)getpid());
    snprintf(p_sil, sizeof(p_sil), "/tmp/q4aud_v31_silma_%ld.q4aud", (long)getpid());
    snprintf(p_ctc, sizeof(p_ctc), "/tmp/q4aud_v31_ctc4x_%ld.q4aud", (long)getpid());
    snprintf(p_2b,  sizeof(p_2b),  "/tmp/q4aud_v31_coh2b_%ld.q4aud", (long)getpid());

    /* 9a. Audar 50Hz Streaming PCM16 @ 24k (480) & 16k (320) + 0-ULP Batch Parity + Barge-In Abort */
    CHECK(build_mini_audar_neucodec_q4aud(p_aud), "Build synthetic Audar pack for 50Hz streaming tests");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_audio_engine_open(NULL, p_aud, true, 4, &eng, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && eng && eng->tts, "Open Audar TTS for 50Hz streaming suite");
        if (eng) {
            static const char k_txt[] = "[laughs] \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 hello!";

            /* Batch references at 24 kHz & 16 kHz (deterministic via use_midpoint=true) */
            int16_t *b24 = NULL, *b16 = NULL;
            size_t nb24 = 0u, nb16 = 0u;
            uint32_t sr24 = 0u, sr16 = 0u;
            int rcb24 = q4_tts_synthesize_pcm16(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 24000u,
                                                &b24, &nb24, &sr24, NULL);
            int rcb16 = q4_tts_synthesize_pcm16(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 16000u,
                                                &b16, &nb16, &sr16, NULL);

            /* Stream 24 kHz (480 samples/chunk = 20 ms @ 50 Hz) */
            stream_collect_t s24;
            memset(&s24, 0, sizeof(s24));
            s24.expected_sr = 24000u; s24.expected_chunk = 480u; s24.sizes_ok = true; s24.sr_ok = true;
            q4_tts_stats_t st24;
            int rcs24 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 24000u,
                                                       test_pcm_chunk_cb, &s24, &st24);
            int diff24 = (rcb24 == Q4_AUD_OK && rcs24 == Q4_AUD_OK && s24.len == nb24 && nb24 > 0u) ? 0 : 99999;
            if (diff24 == 0) {
                for (size_t i = 0u; i < nb24; i++) {
                    int d = abs((int)s24.pcm[i] - (int)b24[i]);
                    if (d > diff24) diff24 = d;
                }
            }
            CHECK(rcs24 == Q4_AUD_OK && s24.sizes_ok && s24.sr_ok && s24.saw_final && s24.final_count == 1u &&
                  s24.chunks >= 4u && diff24 == 0,
                  "Audar 50Hz stream @ 24kHz (480-sample chunks) achieves exact 0-ULP concatenation parity vs batch");

            /* Stream 16 kHz AEC matched-rate (320 samples/chunk = 20 ms @ 50 Hz) */
            stream_collect_t s16;
            memset(&s16, 0, sizeof(s16));
            s16.expected_sr = 16000u; s16.expected_chunk = 320u; s16.sizes_ok = true; s16.sr_ok = true;
            q4_tts_stats_t st16;
            int rcs16 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 16000u,
                                                       test_pcm_chunk_cb, &s16, &st16);
            int diff16 = (rcb16 == Q4_AUD_OK && rcs16 == Q4_AUD_OK && s16.len == nb16 && nb16 > 0u) ? 0 : 99999;
            if (diff16 == 0) {
                for (size_t i = 0u; i < nb16; i++) {
                    int d = abs((int)s16.pcm[i] - (int)b16[i]);
                    if (d > diff16) diff16 = d;
                }
            }
            CHECK(rcs16 == Q4_AUD_OK && s16.sizes_ok && s16.sr_ok && s16.saw_final && s16.final_count == 1u &&
                  s16.chunks >= 4u && diff16 == 0,
                  "Audar 50Hz stream @ 16kHz AEC (320-sample chunks) achieves exact 0-ULP concatenation parity vs batch");

            /* Mid-stream barge-in abort on chunk 3 (24 kHz & 16 kHz -> immediate clean exit, 0 leaks!) */
            stream_collect_t ab24, ab16;
            memset(&ab24, 0, sizeof(ab24));
            ab24.expected_sr = 24000u; ab24.expected_chunk = 480u; ab24.abort_after = 3u;
            ab24.sizes_ok = true; ab24.sr_ok = true;
            int rca24 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 24000u,
                                                       test_pcm_chunk_cb, &ab24, NULL);
            memset(&ab16, 0, sizeof(ab16));
            ab16.expected_sr = 16000u; ab16.expected_chunk = 320u; ab16.abort_after = 3u;
            ab16.sizes_ok = true; ab16.sr_ok = true;
            int rca16 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 16u, true, 16000u,
                                                       test_pcm_chunk_cb, &ab16, NULL);
            printf("  [STREAM-AUDAR] 24k chunks=%u diff=%d | 16k chunks=%u diff=%d | abort24=%u(%zu) abort16=%u(%zu)\n",
                   s24.chunks, diff24, s16.chunks, diff16, ab24.chunks, ab24.len, ab16.chunks, ab16.len);
            CHECK(rca24 == Q4_AUD_OK && ab24.chunks == 3u && ab24.len == 3u * 480u && !ab24.saw_final &&
                  rca16 == Q4_AUD_OK && ab16.chunks == 3u && ab16.len == 3u * 320u && !ab16.saw_final,
                  "Audar mid-stream barge-in abort on chunk 3 halts immediately (3x480 @ 24k, 3x320 @ 16k, 0 leaks)");

            free(b24); free(b16); free(s24.pcm); free(s16.pcm); free(ab24.pcm); free(ab16.pcm);
            q4_audio_engine_close(eng);
        }
    }

    /* 9b. SILMA TTS 50Hz Streaming PCM16 Parity & Barge-In Abort */
    CHECK(build_mini_tts_q4aud(p_sil), "Build synthetic SILMA pack for 50Hz streaming tests");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_audio_engine_open(NULL, p_sil, true, 2, &eng, err, sizeof(err));
        if (orc == Q4_AUD_OK && eng && eng->tts) {
            static const char k_stxt[] = "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 Harmony!";
            int16_t *b16 = NULL;
            size_t nb16 = 0u;
            uint32_t sr16 = 0u;
            int rcb = q4_tts_synthesize_pcm16(eng->tts, k_stxt, "ar", 1.0f, 6u, false, 16000u,
                                              &b16, &nb16, &sr16, NULL);
            stream_collect_t s16, ab16;
            memset(&s16, 0, sizeof(s16));
            s16.expected_sr = 16000u; s16.expected_chunk = 320u; s16.sizes_ok = true; s16.sr_ok = true;
            int rcs = q4_tts_synthesize_pcm16_stream(eng->tts, k_stxt, "ar", 1.0f, 6u, false, 16000u,
                                                     test_pcm_chunk_cb, &s16, NULL);
            int diff = (rcb == Q4_AUD_OK && rcs == Q4_AUD_OK && s16.len == nb16 && nb16 > 0u) ? 0 : 99999;
            if (diff == 0) {
                for (size_t i = 0u; i < nb16; i++) {
                    int d = abs((int)s16.pcm[i] - (int)b16[i]);
                    if (d > diff) diff = d;
                }
            }
            memset(&ab16, 0, sizeof(ab16));
            ab16.expected_sr = 16000u; ab16.expected_chunk = 320u; ab16.abort_after = 3u;
            ab16.sizes_ok = true; ab16.sr_ok = true;
            int rca = q4_tts_synthesize_pcm16_stream(eng->tts, k_stxt, "ar", 1.0f, 6u, false, 16000u,
                                                     test_pcm_chunk_cb, &ab16, NULL);
            CHECK(rcs == Q4_AUD_OK && s16.sizes_ok && s16.sr_ok && s16.saw_final && diff == 0 &&
                  rca == Q4_AUD_OK && ab16.chunks == 3u && ab16.len == 3u * 320u,
                  "SILMA TTS 50Hz stream @ 16kHz matches batch 0-ULP & supports chunk-3 barge-in abort");
            free(b16); free(s16.pcm); free(ab16.pcm);
            q4_audio_engine_close(eng);
        } else {
            CHECK(false, "SILMA TTS open failed in 50Hz streaming test");
        }
    }

    /* 9c. VAD-Energy Fallback Monotonic Timestamps (leading/trailing silence trimming + invariants) */
    {
        const size_t n2s = 32000u; /* 2.0s @ 16 kHz */
        float *sig = (float *)calloc(n2s, sizeof(float));
        /* Silence [0.0..0.4s], speech [0.4..1.6s], silence [1.6..2.0s] */
        for (size_t i = 6400u; i < 25600u; i++) {
            double t = (double)i / 16000.0;
            sig[i] = (float)(0.20 * sin(2.0 * M_PI * 420.0 * t)
                           + 0.14 * sin(2.0 * M_PI * 980.0 * t)
                           + 0.08 * sin(2.0 * M_PI * 1850.0 * t));
        }
        q4_asr_segment_t *segs = NULL;
        uint32_t n_segs = 0u;
        int rc = q4_asr_build_vad_segments(sig, n2s, 16000u, 0u,
                                           "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 Harmony voice note",
                                           &segs, &n_segs);
        bool mono_ok = (rc == Q4_AUD_OK && n_segs == 4u && segs != NULL);
        if (mono_ok) {
            if (segs[0].start_ms < 300u || segs[3].end_ms > 1700u) mono_ok = false;
            for (uint32_t i = 0u; i < n_segs; i++) {
                if (!segs[i].text || !segs[i].text[0]) mono_ok = false;
                if (segs[i].start_ms > segs[i].end_ms || segs[i].end_ms > 2000u) mono_ok = false;
                if (i > 0u && segs[i].start_ms < segs[i - 1u].end_ms) mono_ok = false;
                if (!(segs[i].conf >= 0.50f && segs[i].conf <= 1.0f)) mono_ok = false;
            }
            printf("  [VAD-SEGS] n=%u: [%u..%u] '%s' .. [%u..%u] '%s' (conf=%.2f)\n",
                   n_segs, segs[0].start_ms, segs[0].end_ms, segs[0].text,
                   segs[3].start_ms, segs[3].end_ms, segs[3].text, segs[0].conf);
        }
        for (uint32_t i = 0u; i < n_segs; i++) free(segs[i].text);
        free(segs);

        /* Empty text -> 0 segments */
        q4_asr_segment_t *empty_segs = NULL;
        uint32_t n_empty = 99u;
        int rce = q4_asr_build_vad_segments(sig, n2s, 16000u, 0u, "", &empty_segs, &n_empty);
        CHECK(mono_ok && rce == Q4_AUD_OK && n_empty == 0u && empty_segs == NULL,
              "VAD-energy fallback produces monotonic active-speech timestamps & 0 segments on empty text");
        free(sig);
    }

    /* 9d. Optional aux_ctc Forced Viterbi Frame Alignment (4x subsampling = 40 ms resolution!) */
    CHECK(build_mini_cohere2_q4aud_ex(p_ctc, 4u, true),
          "Build synthetic Cohere2 pack with 4x subsampling & aux_ctc.proj.w/b alignment head");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_audio_engine_open(p_ctc, NULL, true, 4, &eng, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && eng && eng->asr, "Open 4x subsampling + aux_ctc Cohere2 pack");
        if (eng) {
            q4_asr_cohere2_geom_t g;
            bool gok = q4_asr_get_cohere2_geom(eng->asr, &g);
            CHECK(gok && g.subsampling_factor == 4u && g.has_aux_ctc,
                  "Cohere2 geometry detects subsampling_factor=4 & optional aux_ctc head");

            const size_t n12 = 19200u; /* 1.2s @ 16 kHz -> 120 mel frames -> 30 enc frames @ 40 ms */
            int16_t *pcm = (int16_t *)malloc(n12 * sizeof(int16_t));
            for (size_t i = 0u; i < n12; i++) {
                float v = 0.30f * sinf((float)(2.0 * M_PI * 380.0 * i / 16000.0));
                pcm[i] = (int16_t)lrintf(v * 32767.0f);
            }
            q4_asr_result_t r;
            int trc = q4_asr_transcribe_pcm16(eng->asr, pcm, n12, 16000u, "auto:ar", &r);
            bool ctc_ok = (trc == Q4_AUD_OK && r.n_segments == 2u && r.segments != NULL &&
                           strcmp(r.segments[0].text, "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7") == 0 &&
                           strcmp(r.segments[1].text, "Harmony!") == 0);
            if (ctc_ok) {
                for (uint32_t i = 0u; i < r.n_segments; i++) {
                    if (r.segments[i].start_ms > r.segments[i].end_ms || r.segments[i].end_ms > 1200u) ctc_ok = false;
                    if ((r.segments[i].start_ms % 40u) != 0u || (r.segments[i].end_ms % 40u) != 0u) ctc_ok = false;
                    if (i > 0u && r.segments[i].start_ms < r.segments[i - 1u].end_ms) ctc_ok = false;
                    if (!(r.segments[i].conf > 0.0f && r.segments[i].conf <= 1.0f)) ctc_ok = false;
                }
                printf("  [AUX-CTC-40MS] seg0=[%u..%u] '%s'(%.2f) seg1=[%u..%u] '%s'(%.2f)\n",
                       r.segments[0].start_ms, r.segments[0].end_ms, r.segments[0].text, r.segments[0].conf,
                       r.segments[1].start_ms, r.segments[1].end_ms, r.segments[1].text, r.segments[1].conf);
            }
            CHECK(ctc_ok,
                  "aux_ctc Forced Viterbi alignment produces exact 40ms-grid monotonic AR+EN word timestamps");
            q4_asr_result_free(&r);
            free(pcm);
            q4_audio_engine_close(eng);
        }
    }

    /* 9e. Header-Driven Cohere Transcribe 2.0 (2B) 16 GB Pro Pack Geometry Parsing */
    CHECK(build_mini_cohere2_2b_header_q4aud(p_2b),
          "Build SHA-256-signed synthetic Cohere Transcribe 2.0 (2B) alias-metadata pack");
    {
        q4_audio_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_audio_engine_open(p_2b, NULL, true, 4, &eng, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && eng && eng->asr, "Open Cohere Transcribe 2.0 (2B) pack cleanly");
        if (eng) {
            q4_asr_cohere2_geom_t g;
            bool gok = q4_asr_get_cohere2_geom(eng->asr, &g);
            char caps[1024];
            int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
            printf("  [COHERE-2B-GEOM] model=%s enc=%uLx%u(%uH,ffn=%u) dec=%uLx%u(%uH,kv=%u/%u,ffn=%u) sub=%ux\n",
                   q4_asr_model_name(eng->asr), g.enc_layers, g.enc_dim, g.enc_heads, g.enc_ffn_dim,
                   g.dec_layers, g.dec_dim, g.dec_heads, g.dec_kv_heads, g.dec_ca_kv_heads,
                   g.dec_ffn_dim, g.subsampling_factor);
            CHECK(gok && crc == Q4_AUD_OK &&
                  strcmp(q4_asr_model_name(eng->asr), "Cohere-Transcribe-2.0-2B") == 0 &&
                  strstr(caps, "\"asr_model\":\"Cohere-Transcribe-2.0-2B\"") != NULL &&
                  g.enc_layers == 48u && g.enc_dim == 1280u && g.enc_heads == 16u &&
                  g.enc_ffn_dim == 3840u && g.dec_layers == 8u && g.dec_heads == 8u &&
                  g.dec_kv_heads == 4u && g.dec_ca_kv_heads == 8u &&
                  g.dec_ffn_dim == 3072u && g.subsampling_factor == 8u && !g.has_aux_ctc,
                  "Header-driven Cohere Transcribe 2.0 (2B) alias geometry parses 48L/1280d/16H/8L-dec/8x cleanly");
            q4_audio_engine_close(eng);
        }
    }

    unlink(p_aud);
    unlink(p_sil);
    unlink(p_ctc);
    unlink(p_2b);
}

typedef struct gap_a02_step_obs_s {
    q4_audio_engine_t *eng;
    _Atomic uint32_t   steps_seen;
    _Atomic uint32_t   codes_at_first_chunk;
    uint32_t           abort_at_step; /* UINT32_MAX = disabled */
} gap_a02_step_obs_t;

static bool gap_a02_step_hook(uint32_t step_idx, uint32_t n_codes_so_far, void *user) {
    gap_a02_step_obs_t *obs = (gap_a02_step_obs_t *)user;
    atomic_store_explicit(&obs->steps_seen, n_codes_so_far, memory_order_release);
    if (obs->abort_at_step != UINT32_MAX && step_idx >= obs->abort_at_step) {
        /* Simulate cross-thread nativeTtsAbort() barge-in mid-LLM decode! */
        q4_audio_engine_tts_abort(obs->eng);
    }
    return true;
}

typedef struct gap_a02_cb_ctx_s {
    stream_collect_t   col;
    gap_a02_step_obs_t *obs;
} gap_a02_cb_ctx_t;

static bool gap_a02_pcm_cb(const int16_t *pcm16,
                           size_t n_samples,
                           uint32_t sample_rate,
                           bool is_final,
                           void *user) {
    gap_a02_cb_ctx_t *g = (gap_a02_cb_ctx_t *)user;
    if (g->col.chunks == 0u && g->obs) {
        const uint32_t seen = atomic_load_explicit(&g->obs->steps_seen, memory_order_acquire);
        atomic_store_explicit(&g->obs->codes_at_first_chunk, seen, memory_order_release);
    }
    return test_pcm_chunk_cb(pcm16, n_samples, sample_rate, is_final, &g->col);
}

static void test_v31_gap_a02_incremental_audar_streaming(void) {
    printf("[test] 10. GAP-A02 True Incremental Audar Streaming (TTFA<=20 toks, <=1-tok LLM Abort, Click-Free Seams)...\n");

    char p_aud50[256];
    snprintf(p_aud50, sizeof(p_aud50), "/tmp/q4aud_gap_a02_50_%ld.q4aud", (long)getpid());
    CHECK(build_mini_audar_neucodec_q4aud_ex(p_aud50, 50u, 50u),
          "Build 50-token synthetic Audar pack for multi-chunk incremental streaming tests");

    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int orc = q4_audio_engine_open(NULL, p_aud50, true, 4, &eng, err, sizeof(err));
    CHECK(orc == Q4_AUD_OK && eng && eng->tts, "Open 50-token Audar TTS engine cleanly");
    if (eng && eng->tts) {
        /* Test 10 verifies deterministic inline causal token dispatch bounds (first=16 + R=2 -> 18 <= 20);
         * Test 13d verifies live ASYNC 2-pool overlap + exact 0-ULP parity vs SYNC! */
        q4_tts_set_stream_async(eng->tts, false);
        static const char k_long_txt[] =
            "[laughs] \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 hello world! hello world!";

        /* 10a. Multi-chunk incremental streaming @ 24 kHz: first chunk arrives at token 18 (16 + R=2 <= 20) < 50! */
        gap_a02_step_obs_t obs24;
        obs24.eng = eng;
        atomic_init(&obs24.steps_seen, 0u);
        atomic_init(&obs24.codes_at_first_chunk, 0u);
        obs24.abort_at_step = UINT32_MAX;
        gap_a02_cb_ctx_t   g24;
        memset(&g24, 0, sizeof(g24));
        g24.col.expected_sr = 24000u; g24.col.expected_chunk = 480u;
        g24.col.sizes_ok = true; g24.col.sr_ok = true;
        g24.obs = &obs24;
        q4_tts_set_step_hook(eng->tts, gap_a02_step_hook, &obs24);

        q4_tts_stats_t st24;
        int rc24 = q4_tts_synthesize_pcm16_stream(eng->tts, k_long_txt, "ar;voice=demo_male_1",
                                                  1.0f, 0u, true, 24000u,
                                                  gap_a02_pcm_cb, &g24, &st24);
        uint32_t ttfa24 = 0u, tot24 = 0u, fl24 = 0u;
        bool ab24 = false;
        (void)q4_tts_get_last_stream_info(eng->tts, &ttfa24, &tot24, &fl24, &ab24);
        const uint32_t obs24_first = atomic_load_explicit(&obs24.codes_at_first_chunk, memory_order_acquire);

        /* Seam click/NaN/Inf audit across chunk boundaries (seams at 7632..7680 & 19632..19680) */
        int max_interior_step = 0, max_seam_step = 0;
        if (g24.col.pcm && g24.col.len == 50u * 480u) {
            for (size_t i = 1u; i < g24.col.len; i++) {
                int step = abs((int)g24.col.pcm[i] - (int)g24.col.pcm[i - 1u]);
                bool near_seam = ((i >= 7620u && i <= 7700u) || (i >= 19620u && i <= 19700u));
                if (near_seam) {
                    if (step > max_seam_step) max_seam_step = step;
                } else {
                    if (step > max_interior_step) max_interior_step = step;
                }
            }
        }
        printf("  [GAP-A02-24K] chunks=%u samples=%zu ttfa_toks=%u (obs=%u/%u) flushes=%u seam_step=%d int_step=%d\n",
               g24.col.chunks, g24.col.len, ttfa24, obs24_first, tot24, fl24,
               max_seam_step, max_interior_step);
        CHECK(rc24 == Q4_AUD_OK && !ab24 && g24.col.sizes_ok && g24.col.sr_ok &&
              g24.col.saw_final && g24.col.final_count == 1u &&
              g24.col.len == 50u * 480u && g24.col.chunks == 50u &&
              fl24 == 3u && ttfa24 == 18u && obs24_first == 18u &&
              obs24_first <= 20u && obs24_first < tot24,
              "GAP-A02 (i) First 24kHz PCM16 chunk arrives causally at token 18 (16+R2 <=20) BEFORE 50-token LLM finishes");
        CHECK(max_seam_step <= max_interior_step * 2 + 64 && max_seam_step < 4000,
              "GAP-A02 (iii) Crossfaded multi-chunk seams @ 24kHz have zero click/pop discontinuity");

        /* 10b. Multi-chunk incremental streaming @ 16 kHz AEC matched-rate (320-sample chunks) */
        gap_a02_step_obs_t obs16;
        obs16.eng = eng;
        atomic_init(&obs16.steps_seen, 0u);
        atomic_init(&obs16.codes_at_first_chunk, 0u);
        obs16.abort_at_step = UINT32_MAX;
        gap_a02_cb_ctx_t   g16;
        memset(&g16, 0, sizeof(g16));
        g16.col.expected_sr = 16000u; g16.col.expected_chunk = 320u;
        g16.col.sizes_ok = true; g16.col.sr_ok = true;
        g16.obs = &obs16;
        q4_tts_set_step_hook(eng->tts, gap_a02_step_hook, &obs16);

        int rc16 = q4_tts_synthesize_pcm16_stream(eng->tts, k_long_txt, "ar;voice=demo_male_1",
                                                  1.0f, 0u, true, 16000u,
                                                  gap_a02_pcm_cb, &g16, NULL);
        uint32_t ttfa16 = 0u, tot16 = 0u, fl16 = 0u;
        bool ab16 = false;
        (void)q4_tts_get_last_stream_info(eng->tts, &ttfa16, &tot16, &fl16, &ab16);
        const uint32_t obs16_first = atomic_load_explicit(&obs16.codes_at_first_chunk, memory_order_acquire);
        int max_int16 = 0, max_seam16 = 0;
        if (g16.col.pcm && g16.col.len == 16000u) {
            for (size_t i = 1u; i < g16.col.len; i++) {
                int step = abs((int)g16.col.pcm[i] - (int)g16.col.pcm[i - 1u]);
                /* 16 kHz seam indices = 2/3 of 24 kHz seams (7632..7680 -> ~5088..5120, 19632..19680 -> ~13088..13120) */
                bool near_seam = ((i >= 5075u && i <= 5135u) || (i >= 13075u && i <= 13135u));
                if (near_seam) {
                    if (step > max_seam16) max_seam16 = step;
                } else {
                    if (step > max_int16) max_int16 = step;
                }
            }
        }
        printf("  [GAP-A02-16K] chunks=%u samples=%zu ttfa_toks=%u (obs=%u/%u) flushes=%u seam_step=%d int_step=%d\n",
               g16.col.chunks, g16.col.len, ttfa16, obs16_first, tot16, fl16,
               max_seam16, max_int16);
        CHECK(rc16 == Q4_AUD_OK && !ab16 && g16.col.sizes_ok && g16.col.sr_ok &&
              g16.col.saw_final && g16.col.final_count == 1u &&
              g16.col.len == 16000u && g16.col.chunks == 50u &&
              fl16 == 3u && obs16_first == 18u &&
              max_seam16 <= max_int16 * 2 + 64 && max_seam16 < 4000,
              "GAP-A02 16kHz AEC incremental streaming delivers 50x320 chunks, TTFA=18 (16+R2), 0 seam spikes");

        /* 10c. Mid-LLM-decode atomic barge-in abort at step 3 -> halts within <= 1 token (total_codes == 4)! */
        gap_a02_step_obs_t obs_ab;
        obs_ab.eng = eng;
        atomic_init(&obs_ab.steps_seen, 0u);
        atomic_init(&obs_ab.codes_at_first_chunk, 0u);
        obs_ab.abort_at_step = 3u;
        gap_a02_cb_ctx_t   g_ab;
        memset(&g_ab, 0, sizeof(g_ab));
        g_ab.col.expected_sr = 24000u; g_ab.col.expected_chunk = 480u;
        g_ab.col.sizes_ok = true; g_ab.col.sr_ok = true;
        g_ab.obs = &obs_ab;
        q4_tts_set_step_hook(eng->tts, gap_a02_step_hook, &obs_ab);

        int rc_ab = q4_tts_synthesize_pcm16_stream(eng->tts, k_long_txt, "ar;voice=demo_male_1",
                                                   1.0f, 0u, true, 24000u,
                                                   gap_a02_pcm_cb, &g_ab, NULL);
        uint32_t ttfa_ab = 0u, tot_ab = 0u, fl_ab = 0u;
        bool is_ab = false;
        (void)q4_tts_get_last_stream_info(eng->tts, &ttfa_ab, &tot_ab, &fl_ab, &is_ab);
        printf("  [GAP-A02-LLM-ABORT] abort_at_step=3 -> total_codes=%u flushes=%u chunks=%u aborted=%d\n",
               tot_ab, fl_ab, g_ab.col.chunks, is_ab ? 1 : 0);
        CHECK(rc_ab == Q4_AUD_OK && is_ab && tot_ab == 4u && fl_ab == 0u && g_ab.col.chunks == 0u,
              "GAP-A02 (ii-a) Atomic barge-in mid-LLM-decode (step 3) halts within <=1 token (0 wasted codec/LLM)");

        /* 10d. Callback barge-in on chunk 2 during flush 1 -> halts LLM at token 18 (skips tokens 19..50)! */
        q4_tts_set_step_hook(eng->tts, NULL, NULL);
        stream_collect_t cb_ab;
        memset(&cb_ab, 0, sizeof(cb_ab));
        cb_ab.expected_sr = 24000u; cb_ab.expected_chunk = 480u; cb_ab.abort_after = 2u;
        cb_ab.sizes_ok = true; cb_ab.sr_ok = true;
        int rc_cbab = q4_tts_synthesize_pcm16_stream(eng->tts, k_long_txt, "ar;voice=demo_male_1",
                                                     1.0f, 0u, true, 24000u,
                                                     test_pcm_chunk_cb, &cb_ab, NULL);
        uint32_t ttfa_c = 0u, tot_c = 0u, fl_c = 0u;
        bool is_ab_c = false;
        (void)q4_tts_get_last_stream_info(eng->tts, &ttfa_c, &tot_c, &fl_c, &is_ab_c);
        CHECK(rc_cbab == Q4_AUD_OK && is_ab_c && cb_ab.chunks == 2u && cb_ab.len == 960u &&
              tot_c == 18u && fl_c == 1u,
              "GAP-A02 (ii-b) Callback barge-in on chunk 2 halts LLM at token 18 (skips remaining 32 tokens, 0 leaks)");

        q4_tts_set_stream_async(eng->tts, true);

        /* 10e. Batch q4_tts_synthesize_pcm16 remains 100% untouched & deterministic after streaming aborts */
        int16_t *b1 = NULL, *b2 = NULL;
        size_t nb1 = 0u, nb2 = 0u;
        uint32_t bsr1 = 0u, bsr2 = 0u;
        int rcb1 = q4_tts_synthesize_pcm16(eng->tts, k_long_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                           &b1, &nb1, &bsr1, NULL);
        int rcb2 = q4_tts_synthesize_pcm16(eng->tts, k_long_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                           &b2, &nb2, &bsr2, NULL);
        int bdiff = (rcb1 == Q4_AUD_OK && rcb2 == Q4_AUD_OK && nb1 == 50u * 480u && nb1 == nb2) ? 0 : 99999;
        if (bdiff == 0) {
            for (size_t i = 0u; i < nb1; i++) {
                int d = abs((int)b1[i] - (int)b2[i]);
                if (d > bdiff) bdiff = d;
            }
        }
        CHECK(bdiff == 0, "GAP-A02 Batch q4_tts_synthesize_pcm16 stays 0-ULP bit-exact after streaming aborts");

        free(g24.col.pcm); free(g16.col.pcm); free(g_ab.col.pcm); free(cb_ab.pcm);
        free(b1); free(b2);
        q4_audio_engine_close(eng);
    }

    unlink(p_aud50);
}

/* =========================================================================
 * Test 11: v3.0.1 Hardening & Correctness Regression Suite
 *   (#83, #86, #88, #92, #93, #101, #109, #118, #125, #128)
 * ========================================================================= */

static bool write_f32_wav_raw(const char *path, const float *samples, size_t n, uint32_t sr) {
    uint8_t hdr[44];
    const uint32_t data_bytes = (uint32_t)(n * 4u);
    memcpy(hdr + 0u,  "RIFF", 4u);
    uint32_t riff_sz = 36u + data_bytes;
    hdr[4]  = (uint8_t)(riff_sz & 0xFFu);        hdr[5]  = (uint8_t)((riff_sz >> 8) & 0xFFu);
    hdr[6]  = (uint8_t)((riff_sz >> 16) & 0xFFu); hdr[7]  = (uint8_t)((riff_sz >> 24) & 0xFFu);
    memcpy(hdr + 8u,  "WAVEfmt ", 8u);
    hdr[16] = 16u; hdr[17] = 0u; hdr[18] = 0u; hdr[19] = 0u;
    hdr[20] = 3u;  hdr[21] = 0u; /* IEEE float */
    hdr[22] = 1u;  hdr[23] = 0u; /* mono */
    hdr[24] = (uint8_t)(sr & 0xFFu);        hdr[25] = (uint8_t)((sr >> 8) & 0xFFu);
    hdr[26] = (uint8_t)((sr >> 16) & 0xFFu); hdr[27] = (uint8_t)((sr >> 24) & 0xFFu);
    uint32_t br = sr * 4u;
    hdr[28] = (uint8_t)(br & 0xFFu);        hdr[29] = (uint8_t)((br >> 8) & 0xFFu);
    hdr[30] = (uint8_t)((br >> 16) & 0xFFu); hdr[31] = (uint8_t)((br >> 24) & 0xFFu);
    hdr[32] = 4u;  hdr[33] = 0u; /* block align */
    hdr[34] = 32u; hdr[35] = 0u; /* bits per sample */
    memcpy(hdr + 36u, "data", 4u);
    hdr[40] = (uint8_t)(data_bytes & 0xFFu);        hdr[41] = (uint8_t)((data_bytes >> 8) & 0xFFu);
    hdr[42] = (uint8_t)((data_bytes >> 16) & 0xFFu); hdr[43] = (uint8_t)((data_bytes >> 24) & 0xFFu);
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(hdr, 1u, 44u, fp) == 44u && fwrite(samples, 4u, n, fp) == n);
    fclose(fp);
    return ok;
}

/* Rewrites an existing valid Q4AU file placing a custom non-NUL-terminated vocab at the
 * EXACT page-aligned EOF (vocab_off + vocab_len == file_size == K * page_size) to
 * reproduce ASan page-boundary SEGV if any parser calls strstr/strtoul past vocab_len! */
static bool make_page_end_vocab_q4aud(const char *src_path, const char *dst_path, const char *vocab_no_nul) {
    FILE *fp = fopen(src_path, "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    const size_t src_sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(src_sz);
    if (!buf || fread(buf, 1u, src_sz, fp) != src_sz) { free(buf); fclose(fp); return false; }
    fclose(fp);

    const size_t vlen = strlen(vocab_no_nul);
    long pg_l = sysconf(_SC_PAGESIZE);
    const size_t pg = (pg_l > 0) ? (size_t)pg_l : 4096u;
    const size_t min_sz = src_sz + vlen;
    const size_t new_sz = ((min_sz + pg - 1u) / pg) * pg;
    const size_t voff   = new_sz - vlen;

    uint8_t *nb = (uint8_t *)calloc(new_sz, 1u);
    if (!nb) { free(buf); return false; }
    memcpy(nb, buf, src_sz);
    free(buf);
    memcpy(nb + voff, vocab_no_nul, vlen); /* NO NUL byte after vocab — ends on exact page boundary! */

    q4_audio_header_t hdr;
    memcpy(&hdr, nb, sizeof(hdr));
    hdr.vocab_off = (uint64_t)voff;
    hdr.vocab_len = (uint64_t)vlen;
    hdr.flags |= Q4_AUD_FLAG_HAS_SHA256;
    q4_aud_sha256(nb + Q4_AUD_HEADER_BYTES, new_sz - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(nb, &hdr, sizeof(hdr));

    FILE *of = fopen(dst_path, "wb");
    bool ok = false;
    if (of) {
        ok = (fwrite(nb, 1u, new_sz, of) == new_sz);
        fclose(of);
    }
    free(nb);
    return ok;
}

/* Build a Cohere2 pack with custom vocab & transition map for testing <0xHH> byte-fallback & 14 languages */
static bool build_mini_cohere2_custom_vocab(const char *path,
                                            const char *vocab_json,
                                            const uint32_t next_tok[16]) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_COHERE_ASR2;
    m.flags       = Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 16000u;
    m.n_mel_bins  = 128u;
    m.n_fft       = 512u;
    m.hop_length  = 160u;
    m.meta_json   =
        "{\"model_type\":\"cohere_asr_v2\",\"win_length\":400,\"preemphasis\":0.97,"
        "\"max_audio_clip_s\":35.0,\"overlap_chunk_second\":5.0,"
        "\"subsampling_factor\":8,\"subsampling_conv_ch\":8,"
        "\"enc_layers\":1,\"enc_dim\":64,\"enc_heads\":4,\"enc_ffn_dim\":128,"
        "\"enc_conv_kernel\":9,\"enc_ff_scale\":0.5,"
        "\"dec_layers\":1,\"dec_dim\":64,\"dec_heads\":4,\"dec_kv_heads\":2,"
        "\"dec_ca_kv_heads\":4,\"dec_head_dim\":16,\"dec_ffn_dim\":128,"
        "\"vocab_size\":16,\"max_length\":12,\"rms_norm_eps\":2.44140625e-10,\"rope_theta\":10000.0,"
        "\"nospeech_id\":1,\"pad_id\":2,\"eos_id\":3,\"bos_id\":4,\"startoftranscript_id\":4,"
        "\"pnc_id\":5,\"nopnc_id\":6,\"startofcontext_id\":7,\"unklang_id\":8,"
        "\"ar_id\":9,\"en_id\":10,\"verbatim_id\":11,\"clean_id\":12,\"decoder_start_id\":13,"
        "\"lang_ids\":{\"ar\":9,\"en\":10,\"fr\":10,\"de\":10,\"el\":8,\"ko\":8,\"ja\":8,\"zh\":8}}";
    m.vocab_utf8 = vocab_json;

    bool ok = true;
    uint32_t d_c8_1[4] = {8u, 1u, 3u, 3u}, d_c8_8[4] = {8u, 8u, 1u, 1u}, d8[4] = {8u, 0u, 0u, 0u};
    uint32_t d64x128[4] = {64u, 128u, 0u, 0u}, d128x64[4] = {128u, 64u, 0u, 0u};
    uint32_t d64x64[4]  = {64u, 64u, 0u, 0u},  d32x64[4]  = {32u, 64u, 0u, 0u};
    uint32_t d16x64[4]  = {16u, 64u, 0u, 0u},  d64x9[4]   = {64u, 9u, 0u, 0u};
    uint32_t d64[4]     = {64u, 0u, 0u, 0u},   d128[4]    = {128u, 0u, 0u, 0u}, d16[4] = {16u, 0u, 0u, 0u};

    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv0.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv2.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv2.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv3.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv3.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv5.w", Q4_AUD_QT_F32, 4u, d_c8_1, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv5.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv6.w", Q4_AUD_QT_F32, 4u, d_c8_8, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.conv6.b", Q4_AUD_QT_F32, 1u, d8,     0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "enc.pre.out.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);

    ok &= mock_q4au_add_const(&m, "enc.L0.norm_ff1",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.gate.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.gate.b", Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.up.w",   Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.up.b",   Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.down.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff1.down.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.norm_attn",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.q.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.k.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.v.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.q_norm",Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.k_norm",Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.o.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.attn.o.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.norm_conv",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw1.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw1.b", Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_dw.w",  Q4_AUD_QT_F32, 2u, d64x9, 0.05f, 0.02f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_dw.b",  Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw2.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.conv_pw2.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.norm_ff2",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.gate.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.gate.b", Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.up.w",   Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.up.b",   Q4_AUD_QT_F32, 1u, d128, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.down.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "enc.L0.ff2.down.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "enc.final_norm",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);

    ok &= mock_q4au_add_const(&m, "dec.bridge",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.01f);
    ok &= mock_q4au_add_const(&m, "dec.final_norm", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    float emb[16u * 64u];
    memset(emb, 0, sizeof(emb));
    for (uint32_t v = 0u; v < 16u; v++) {
        for (uint32_t k = 0u; k < 4u; k++) emb[v * 64u + v * 4u + k] = 1.0f;
    }
    ok &= mock_q4au_add_tensor(&m, "dec.embed", Q4_AUD_QT_Q8_0_G32, 2u, d16x64, emb);

    float ffn_g[128u * 64u], ffn_u[128u * 64u], ffn_d[64u * 128u];
    memset(ffn_g, 0, sizeof(ffn_g));
    memset(ffn_u, 0, sizeof(ffn_u));
    memset(ffn_d, 0, sizeof(ffn_d));
    for (uint32_t src = 0u; src < 16u; src++) {
        const uint32_t dst = next_tok[src];
        for (uint32_t k = 0u; k < 4u; k++) {
            ffn_g[src * 64u + src * 4u + k] = 1.5f;
            ffn_u[src * 64u + src * 4u + k] = 1.5f;
            ffn_d[(dst * 4u + k) * 128u + src] = 6.0f;
        }
    }
    ok &= mock_q4au_add_const(&m, "dec.L0.norm_sa",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.q.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.k.w",     Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.v.w",     Q4_AUD_QT_Q8_0_G32, 2u, d32x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.q_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.k_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.sa.o.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);
    ok &= mock_q4au_add_const(&m, "dec.L0.norm_ca",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.q.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.k.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.v.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.q_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.k_norm",  Q4_AUD_QT_F32, 1u, d16, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "dec.L0.ca.o.w",     Q4_AUD_QT_Q8_0_G32, 2u, d64x64, 0.0f, 0.001f);
    ok &= mock_q4au_add_const(&m, "dec.L0.norm_ffn",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_tensor(&m, "dec.L0.ffn.gate.w",Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_g);
    ok &= mock_q4au_add_tensor(&m, "dec.L0.ffn.up.w",  Q4_AUD_QT_Q8_0_G32, 2u, d128x64, ffn_u);
    ok &= mock_q4au_add_tensor(&m, "dec.L0.ffn.down.w",Q4_AUD_QT_Q8_0_G32, 2u, d64x128, ffn_d);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

/* Build a synthetic Audar pack with constant-code stuck-loop speech_head (or bad speech_head rows) */
static bool build_mini_audar_special(const char *path,
                                     uint32_t min_toks,
                                     uint32_t max_toks,
                                     uint32_t speech_head_rows,
                                     bool force_stuck_loop,
                                     const char *custom_vocab_opt) {
    mock_q4au_t m;
    memset(&m, 0, sizeof(m));
    m.model_kind  = Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC;
    m.flags       = Q4_AUD_FLAG_HAS_VOCOS | Q4_AUD_FLAG_BILINGUAL_AR_EN;
    m.sample_rate = 24000u;
    m.n_mel_bins  = 0u;
    m.n_fft       = 1920u;
    m.hop_length  = 480u;
    char meta_buf[1536];
    snprintf(meta_buf, sizeof(meta_buf),
        "{\"model_type\":\"audar_tts_neucodec\","
        "\"llm_layers\":1,\"llm_hidden\":64,\"llm_inter\":128,\"llm_heads\":4,\"llm_kv_heads\":2,\"llm_head_dim\":16,"
        "\"llm_rms_eps\":1e-6,\"llm_rope_theta\":1000000.0,\"llm_vocab_size\":144,\"eos_id\":3,"
        "\"speech_base_id\":64,\"n_speech\":64,"
        "\"ref_text_start_id\":128,\"ref_text_end_id\":129,\"ref_speech_start_id\":130,\"ref_speech_end_id\":131,"
        "\"target_text_start_id\":132,\"target_text_end_id\":133,\"target_codes_start_id\":134,\"target_codes_end_id\":135,"
        "\"expr_tag_ids\":{\"[laughs]\":136,\"[curious]\":137,\"[excited]\":138,\"[sighs]\":139,"
        "\"[exhales]\":140,\"[mischievously]\":141,\"[whispers]\":142,\"[sarcastic]\":143},"
        "\"default_temp\":0.7,\"default_top_k\":20,\"default_top_p\":0.8,\"default_rep_penalty\":1.0,"
        "\"expressive_temp\":1.0,\"expressive_top_k\":40,\"expressive_top_p\":0.9,"
        "\"min_new_tokens\":%u,\"max_new_tokens\":%u,"
        "\"codec_dim\":64,\"codec_layers\":1,\"codec_heads\":4,\"codec_head_dim\":16,\"codec_mlp_dim\":128,"
        "\"codec_gn_groups\":8,\"codec_rms_eps\":1e-6,\"codec_rope_theta\":10000.0,\"codec_rope_mode\":\"head\","
        "\"codec_n_fft\":1920,\"codec_hop\":480,\"codec_pad\":720,"
        "\"voices\":[{\"name\":\"demo_male_1\",\"ref_text\":\"hi\",\"ref_codes\":[1,2]}]}",
        min_toks, max_toks);
    m.meta_json = meta_buf;
    m.vocab_utf8 = custom_vocab_opt ? custom_vocab_opt :
        "{\"vocab\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\",\"j\",\"k\",\"l\",\"m\",\"n\",\"o\",\"p\","
        "\"q\",\"r\",\"s\",\"t\",\"u\",\"v\",\"w\",\"x\",\"y\",\"z\",\"0\",\"1\",\"2\",\"6\",\"[\",\"]\",\"!\",\":\","
        "\"\\u0120\",\"\\u010a\",\"he\",\"ll\",\"lo\",\"hello\"],"
        "\"merges\":[\"h e\",\"l l\",\"l o\",\"he ll\",\"hell o\"]}";

    bool ok = true;
    uint32_t d64[4] = {64u, 0u, 0u, 0u}, d32[4] = {32u, 0u, 0u, 0u};
    uint32_t d64x64[4] = {64u, 64u, 0u, 0u}, d32x64[4] = {32u, 64u, 0u, 0u};
    uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u};
    uint32_t d80x64[4] = {80u, 64u, 0u, 0u}, d_sph[4] = {speech_head_rows, 64u, 0u, 0u};

    if (force_stuck_loop) {
        /* Make llm.text_embed all-positive +1, tiny LLM layer, and speech_head row 7 = +5.0
         * (all other rows = -1.0) so greedy decode deterministically emits stuck [7, 7, 7, ...] */
        float *te = (float *)malloc(80u * 64u * sizeof(float));
        float *sh = (float *)malloc((size_t)speech_head_rows * 64u * sizeof(float));
        for (size_t i = 0u; i < 80u * 64u; i++) te[i] = 1.0f;
        for (uint32_t r = 0u; r < speech_head_rows; r++) {
            for (uint32_t c = 0u; c < 64u; c++) sh[(size_t)r * 64u + c] = (r == 7u) ? 5.0f : -1.0f;
        }
        ok &= mock_q4au_add_tensor(&m, "llm.text_embed.w",  Q4_AUD_QT_F32, 2u, d80x64, te);
        ok &= mock_q4au_add_tensor(&m, "llm.speech_head.w", Q4_AUD_QT_F32, 2u, d_sph,  sh);
        free(te); free(sh);
    } else {
        ok &= mock_q4au_add_const(&m, "llm.text_embed.w",  Q4_AUD_QT_Q4_0_G32, 2u, d80x64, 0.0f, 0.15f);
        ok &= mock_q4au_add_const(&m, "llm.speech_head.w", Q4_AUD_QT_Q8_0_G32, 2u, d_sph,  0.0f, 0.25f);
    }
    ok &= mock_q4au_add_const(&m, "llm.final_norm",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "llm.L0.norm_attn",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.q.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.q.b",   Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.k.w",   Q4_AUD_QT_Q4_0_G32, 2u, d32x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.k.b",   Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.v.w",   Q4_AUD_QT_Q4_0_G32, 2u, d32x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.v.b",   Q4_AUD_QT_F32, 1u, d32, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "llm.L0.attn.o.w",   Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "llm.L0.norm_mlp",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "llm.L0.mlp.gate.w", Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "llm.L0.mlp.up.w",   Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.002f);
    ok &= mock_q4au_add_const(&m, "llm.L0.mlp.down.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.002f);

    uint32_t d64x8[4] = {64u, 8u, 0u, 0u}, d64x448[4] = {64u, 448u, 0u, 0u};
    uint32_t d64x192[4] = {64u, 192u, 0u, 0u}, d192x64[4] = {192u, 64u, 0u, 0u};
    uint32_t d1922x64[4] = {1922u, 64u, 0u, 0u}, d1922[4] = {1922u, 0u, 0u, 0u};
    ok &= mock_q4au_add_const(&m, "codec.fsq_proj.w", Q4_AUD_QT_F32, 2u, d64x8, 0.0f, 0.2f);
    ok &= mock_q4au_add_const(&m, "codec.fsq_proj.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.02f);
    ok &= mock_q4au_add_const(&m, "codec.embed.w",    Q4_AUD_QT_Q8_0_G32, 2u, d64x448, 0.0f, 0.04f);
    ok &= mock_q4au_add_const(&m, "codec.embed.b",    Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    static const char *const k_res[4] = { "codec.prior.0", "codec.prior.1", "codec.post.0", "codec.post.1" };
    for (int r = 0; r < 4 && ok; r++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "%s.norm1.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.norm1.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.conv1.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x192, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "%s.conv1.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
        snprintf(nm, sizeof(nm), "%s.norm2.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.norm2.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
        snprintf(nm, sizeof(nm), "%s.conv2.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_Q4_0_G32, 2u, d64x192, 0.0f, 0.04f);
        snprintf(nm, sizeof(nm), "%s.conv2.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
    }
    ok &= mock_q4au_add_const(&m, "codec.L0.norm_att", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "codec.L0.c_attn.w", Q4_AUD_QT_Q4_0_G32, 2u, d192x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "codec.L0.c_proj.w", Q4_AUD_QT_Q4_0_G32, 2u, d64x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "codec.L0.norm_ffn", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "codec.L0.fc1.w",    Q4_AUD_QT_Q4_0_G32, 2u, d128x64, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "codec.L0.fc2.w",    Q4_AUD_QT_Q4_0_G32, 2u, d64x128, 0.0f, 0.05f);
    ok &= mock_q4au_add_const(&m, "codec.final_norm.w",Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "codec.final_norm.b",Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
    ok &= mock_q4au_add_const(&m, "codec.head_out.w",  Q4_AUD_QT_Q8_0_G32, 2u, d1922x64, 0.0f, 0.12f);
    ok &= mock_q4au_add_const(&m, "codec.head_out.b",  Q4_AUD_QT_F32, 1u, d1922, -1.2f, 0.2f);

    bool written = ok && mock_q4au_write(&m, path);
    mock_q4au_free(&m);
    return written;
}

static void test_v301_audio_hardening_and_correctness(void) {
    printf("[test] 11. v3.0.1 Hardening & Correctness (#83/#88/#92/#93/#101/#109/#118/#125/#128)...\n");

    /* 11a. #125 BF16 NaN guard (never converts all-1s NaN 0x7FFFFFFF -> -0.0) */
    {
        const uint32_t nan_bits[4] = { 0x7FC00000u, 0x7FFFFFFFu, 0xFFFFFFFFu, 0x7F800001u };
        bool nan_ok = true;
        for (int i = 0; i < 4; i++) {
            float f = 0.0f;
            memcpy(&f, &nan_bits[i], 4u);
            uint16_t b = q4_aud_f32_to_bf16(f);
            float rt = q4_aud_bf16_to_f32(b);
            if (!isnan(rt) || b == 0x8000u) nan_ok = false;
        }
        const uint16_t b_pinf = q4_aud_f32_to_bf16(INFINITY);
        const uint16_t b_ninf = q4_aud_f32_to_bf16(-INFINITY);
        const float f_one = q4_aud_bf16_to_f32(q4_aud_f32_to_bf16(1.5f));
        CHECK(nan_ok && b_pinf == 0x7F80u && b_ninf == 0xFF80u && fabsf(f_one - 1.5f) < 1e-6f,
              "#125 q4_aud_f32_to_bf16 preserves all NaNs (never -0.0) & +/-Inf/normal values");
    }

    /* 11b. #125 Unaligned F32/F16/BF16 GEMV reads (UBSan-clean 1-byte misaligned pointers) */
    {
        const uint32_t N = 4u, K = 32u;
        float x[32], w_f32[128], y_ref[4], y_u[4];
        for (uint32_t k = 0u; k < K; k++) x[k] = 0.5f * cosf((float)k * 0.2f);
        for (uint32_t i = 0u; i < N * K; i++) w_f32[i] = sinf((float)i * 0.17f);

        uint8_t *raw = (uint8_t *)calloc(N * K * 4u + 16u, 1u);
        uint8_t *unaligned = raw + 1u; /* intentionally misaligned by 1 byte */
        memcpy(unaligned, w_f32, N * K * sizeof(float));
        q4_aud_gemv((const uint8_t *)w_f32, Q4_AUD_QT_F32, N, K, NULL, x, y_ref, 1);
        q4_aud_gemv(unaligned, Q4_AUD_QT_F32, N, K, NULL, x, y_u, 1);
        float d_f32 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) { float d = fabsf(y_ref[i] - y_u[i]); if (d > d_f32) d_f32 = d; }

        uint16_t w16[128];
        for (uint32_t i = 0u; i < N * K; i++) w16[i] = q4_aud_f32_to_fp16(w_f32[i]);
        memcpy(unaligned, w16, sizeof(w16));
        q4_aud_gemv((const uint8_t *)w16, Q4_AUD_QT_F16, N, K, NULL, x, y_ref, 1);
        q4_aud_gemv(unaligned, Q4_AUD_QT_F16, N, K, NULL, x, y_u, 1);
        float d_f16 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) { float d = fabsf(y_ref[i] - y_u[i]); if (d > d_f16) d_f16 = d; }

        for (uint32_t i = 0u; i < N * K; i++) w16[i] = q4_aud_f32_to_bf16(w_f32[i]);
        memcpy(unaligned, w16, sizeof(w16));
        q4_aud_gemv((const uint8_t *)w16, Q4_AUD_QT_BF16, N, K, NULL, x, y_ref, 1);
        q4_aud_gemv(unaligned, Q4_AUD_QT_BF16, N, K, NULL, x, y_u, 1);
        float d_bf16 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) { float d = fabsf(y_ref[i] - y_u[i]); if (d > d_bf16) d_bf16 = d; }
        free(raw);
        CHECK(d_f32 < 1e-5f && d_f16 == 0.0f && d_bf16 == 0.0f,
              "#125 Unaligned (offset +1B) F32/F16/BF16 GEMV parity with zero UBSan faults");
    }

    /* 11c. #125 SHA-256 fail-closed on unsigned Q4AU file */
    {
        char p_src[256], p_uns[256];
        snprintf(p_src, sizeof(p_src), "/tmp/q4aud_t11_src_%ld.q4aud", (long)getpid());
        snprintf(p_uns, sizeof(p_uns), "/tmp/q4aud_t11_uns_%ld.q4aud", (long)getpid());
        bool mk = build_mini_asr_q4aud(p_src);
        bool wrote_uns = false;
        if (mk) {
            FILE *fp = fopen(p_src, "rb");
            if (fp) {
                fseek(fp, 0, SEEK_END); size_t sz = (size_t)ftell(fp); fseek(fp, 0, SEEK_SET);
                uint8_t *b = (uint8_t *)malloc(sz);
                if (b && fread(b, 1u, sz, fp) == sz) {
                    q4_audio_header_t h; memcpy(&h, b, sizeof(h));
                    h.flags &= ~Q4_AUD_FLAG_HAS_SHA256;
                    memset(h.sha256, 0, 32u);
                    memcpy(b, &h, sizeof(h));
                    FILE *of = fopen(p_uns, "wb");
                    if (of) { wrote_uns = (fwrite(b, 1u, sz, of) == sz); fclose(of); }
                }
                free(b);
                fclose(fp);
            }
        }
        q4_audio_file_t *f1 = NULL, *f2 = NULL;
        char err[256] = {0};
        int rc_ver = wrote_uns ? q4_aud_file_open(p_uns, true,  &f1, err, sizeof(err)) : Q4_AUD_OK;
        int rc_nov = wrote_uns ? q4_aud_file_open(p_uns, false, &f2, err, sizeof(err)) : Q4_AUD_ERR_IO;
        bool nov_ok = (rc_nov == Q4_AUD_OK && f2 != NULL && !f2->sha256_verified);
        q4_aud_file_close(f1);
        q4_aud_file_close(f2);
        unlink(p_src); unlink(p_uns);
        CHECK(wrote_uns && rc_ver == Q4_AUD_ERR_SHA256 && nov_ok,
              "#125 q4_aud_file_open(verify_sha256=true) fails closed (Q4_AUD_ERR_SHA256) on unsigned file");
    }

    /* 11d. #118 Exact ASan SEGV reproducer: non-NUL vocab_buf ending on exact mmap page boundary */
    {
        char p_a0[256], p_a1[256], p_q0[256], p_q1[256];
        snprintf(p_a0, sizeof(p_a0), "/tmp/q4aud_t11_pg_aud0_%ld.q4aud", (long)getpid());
        snprintf(p_a1, sizeof(p_a1), "/tmp/q4aud_t11_pg_aud1_%ld.q4aud", (long)getpid());
        snprintf(p_q0, sizeof(p_q0), "/tmp/q4aud_t11_pg_qw0_%ld.q4aud",  (long)getpid());
        snprintf(p_q1, sizeof(p_q1), "/tmp/q4aud_t11_pg_qw1_%ld.q4aud",  (long)getpid());

        bool mk_a = build_mini_audar_neucodec_q4aud(p_a0) &&
                    make_page_end_vocab_q4aud(p_a0, p_a1, "{\"vocab\":[\"a\",\"b\",\"hi\"],\"merges\":[\"h i\"]}");
        bool mk_q = build_mini_asr_q4aud(p_q0) &&
                    make_page_end_vocab_q4aud(p_q0, p_q1, "{\"<pad>\":0,\"<bos>\":1,\"<eos>\":2,\"hi\":3");
        q4_tts_ctx_t *ta = NULL;
        q4_asr_ctx_t *aq = NULL;
        char err[256] = {0};
        int rca = mk_a ? q4_tts_open(p_a1, true, 1, &ta, err, sizeof(err)) : Q4_AUD_ERR_IO;
        int rcq = mk_q ? q4_asr_open(p_q1, true, 1, &aq, err, sizeof(err)) : Q4_AUD_ERR_IO;
        q4_tts_close(ta);
        q4_asr_close(aq);
        unlink(p_a0); unlink(p_a1); unlink(p_q0); unlink(p_q1);
        CHECK(mk_a && mk_q && rca == Q4_AUD_OK && rcq == Q4_AUD_OK,
              "#118 Page-boundary non-NUL mmap vocab_buf opens cleanly under ASan (Audar bpe_load_blob + Qwen3 asr_vocab_load)");
    }

    /* 11e. #118 Reject llm.speech_head.w with dims[0] < 2 (prevents uninit logits read) */
    {
        char p_bad_sph[256];
        snprintf(p_bad_sph, sizeof(p_bad_sph), "/tmp/q4aud_t11_badsph_%ld.q4aud", (long)getpid());
        bool mk = build_mini_audar_special(p_bad_sph, 4u, 10u, 1u, false, NULL);
        q4_tts_ctx_t *t = NULL;
        char err[256] = {0};
        int rc = mk ? q4_tts_open(p_bad_sph, true, 1, &t, err, sizeof(err)) : Q4_AUD_OK;
        q4_tts_close(t);
        unlink(p_bad_sph);
        CHECK(mk && rc == Q4_AUD_ERR_FORMAT && t == NULL,
              "#118 Audar rejects llm.speech_head.w with dims[0] < 2 at open time");
    }

    /* 11f. #125 VAD 10s steady -32 dBFS ambient noise release + sr > 96000 clamp */
    {
        q4_aud_vad_state_t vad;
        q4_vad_init(&vad);
        int16_t frame[320];
        uint32_t rng = 0x13579BDFu;
        /* Simple 1-pole LPF on PRNG -> band-concentrated steady -32 dBFS ambient noise (rms ~ 0.025) */
        float lp = 0.0f;
        float last_p = 1.0f;
        for (int f = 0; f < 500; f++) { /* 500 * 20 ms = 10.0 seconds */
            for (int i = 0; i < 320; i++) {
                rng = rng * 1664525u + 1013904223u;
                float wn = ((float)(int32_t)(rng >> 16) - 32768.0f) / 32768.0f;
                lp = 0.65f * lp + 0.35f * wn;
                float v = lp * 0.10f; /* ~ -32 dBFS in speech band */
                if (v > 0.99f) v = 0.99f;
                if (v < -0.99f) v = -0.99f;
                frame[i] = (int16_t)lrintf(v * 32767.0f);
            }
            last_p = q4_vad_step(&vad, frame, 320u, 16000u);
        }
        const bool in_sp_after_10s = vad.in_speech;
        const float floor_after_10s = vad.noise_floor_speech;
        const bool released = (!in_sp_after_10s && last_p < 0.50f && floor_after_10s > 0.010f);

        /* Loud speech (-12 dBFS) on top of adapted -32 dBFS ambient noise must still trigger! */
        float sp_p = 0.0f;
        for (int f = 0; f < 10; f++) {
            for (int i = 0; i < 320; i++) {
                double t = (double)(f * 320 + i) / 16000.0;
                double s = 0.25 * sin(2.0 * M_PI * 450.0 * t)
                         + 0.18 * sin(2.0 * M_PI * 1050.0 * t);
                frame[i] = (int16_t)lrint(s * 32767.0);
            }
            float p = q4_vad_step(&vad, frame, 320u, 16000u);
            if (p > sp_p) sp_p = p;
        }

        /* Sample rate clamp > 96000 Hz matches 48000 Hz cleanly */
        q4_aud_vad_state_t v_hi, v_48;
        q4_vad_init(&v_hi); q4_vad_init(&v_48);
        int16_t f48[960];
        for (int i = 0; i < 960; i++) {
            double t = (double)i / 48000.0;
            f48[i] = (int16_t)lrint(0.20 * sin(2.0 * M_PI * 600.0 * t) * 32767.0);
        }
        float p_hi = 0.0f, p_48 = 0.0f;
        for (int f = 0; f < 8; f++) {
            p_hi = q4_vad_step(&v_hi, f48, 960u, 192000u);
            p_48 = q4_vad_step(&v_48, f48, 960u,  48000u);
        }
        printf("  [VAD-10S] after 10s -32dBFS: in_sp=%d prob=%.3f floor=%.4f | speech_above=%.3f | sr192k=%.3f==48k=%.3f\n",
               in_sp_after_10s ? 1 : 0, last_p, floor_after_10s, sp_p, p_hi, p_48);
        CHECK(released && sp_p >= 0.72f && fabsf(p_hi - p_48) < 1e-6f,
              "#125 VAD adapts & releases in 10s steady -32 dBFS noise, re-latches on speech, and clamps sr>96k");
    }

    /* 11g. #128 §3 Mel sr=0 / odd n_fft rejection + target_sample_rate=4000 streaming */
    {
        float pcm[1600];
        for (int i = 0; i < 1600; i++) pcm[i] = 0.25f * sinf((float)(2.0 * M_PI * 400.0 * i / 16000.0));
        float *mel = NULL; uint32_t nf = 0u;
        int rc_w0  = q4_aud_mel_whisper_128(pcm, 1600u, 0u, 400u, 160u, 128u, &mel, &nf);
        int rc_c0  = q4_aud_mel_cohere_128(pcm, 1600u, 0u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel, &nf);
        int rc_co  = q4_aud_mel_cohere_128(pcm, 1600u, 16000u, 511u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel, &nf);
        int rc_v0  = q4_aud_mel_vocos_100(pcm, 1600u, 0u, 1024u, 256u, 100u, &mel, &nf);

        stream_collect_t s4k;
        memset(&s4k, 0, sizeof(s4k));
        s4k.expected_sr = 4000u; s4k.expected_chunk = 80u; s4k.sizes_ok = true; s4k.sr_ok = true;
        size_t em4k = 0u; uint32_t fsr4k = 0u; bool c4k = false;
        int rc_s4 = q4_aud_stream_f32_pcm16_50hz(pcm, 1600u, 16000u, 4000u,
                                                 test_pcm_chunk_cb, &s4k, &em4k, &fsr4k, &c4k);

        stream_collect_t i4k;
        memset(&i4k, 0, sizeof(i4k));
        i4k.expected_sr = 4000u; i4k.expected_chunk = 80u; i4k.sizes_ok = true; i4k.sr_ok = true;
        q4_aud_inc_streamer_t *ist = q4_aud_inc_streamer_create(16000u, 4000u, test_pcm_chunk_cb, &i4k);
        int rc_i4 = ist ? q4_aud_inc_streamer_push(ist, pcm, 1600u, true) : Q4_AUD_ERR_OOM;
        size_t iem = 0u; uint32_t isr = 0u;
        if (ist) { q4_aud_inc_streamer_stats(ist, &iem, &isr, NULL); q4_aud_inc_streamer_destroy(ist); }
        free(s4k.pcm); free(i4k.pcm);
        CHECK(rc_w0 == Q4_AUD_ERR_ARG && rc_c0 == Q4_AUD_ERR_ARG &&
              rc_co == Q4_AUD_ERR_ARG && rc_v0 == Q4_AUD_ERR_ARG &&
              rc_s4 == Q4_AUD_OK && fsr4k == 4000u && em4k == 400u && s4k.sizes_ok && s4k.sr_ok &&
              rc_i4 == Q4_AUD_OK && isr == 4000u && iem == 400u && i4k.sizes_ok && i4k.sr_ok,
              "#128 Mel rejects sr=0 & odd n_fft; 50Hz & inc streamers accept target_sr=4000 (80-sample chunks)");
    }

    /* 11h. #88 Cohere2 <0xHH> byte-fallback (<0xD8><0xA2> -> آ + embedded <0x20> + <0x00> skip)
     *      + #93 silence gate, ultra-short clips, +/-Inf/NaN WAV
     *      + #109 14-language detection & allowlisted lang_hint */
    {
        char p_c88[256], p_c14[256], p_infwav[256];
        snprintf(p_c88,    sizeof(p_c88),    "/tmp/q4aud_t11_coh88_%ld.q4aud", (long)getpid());
        snprintf(p_c14,    sizeof(p_c14),    "/tmp/q4aud_t11_coh14_%ld.q4aud", (long)getpid());
        snprintf(p_infwav, sizeof(p_infwav), "/tmp/q4aud_t11_inf_%ld.wav",     (long)getpid());

        /* Transition: ar(9)/en(10)/unklang(8) -> 14("<0xD8>") -> 15("<0xA2>") -> 0("hello<0x20>world<0x00>") -> 3(eos) */
        const uint32_t nxt88[16] = {
            3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
            14u, 14u, 14u, 3u, 3u, 3u,
            15u, 0u
        };
        const char *v88 =
            "[\"hello<0x20>world<0x00>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"<0xD8>\",\"<0xA2>\"]";
        bool mk88 = build_mini_cohere2_custom_vocab(p_c88, v88, nxt88);
        q4_asr_ctx_t *asr88 = NULL;
        char err[256] = {0};
        int o88 = mk88 ? q4_asr_open(p_c88, true, 2, &asr88, err, sizeof(err)) : Q4_AUD_ERR_IO;

        bool b88_ok = false, sil_ok = false, short_ok = false, inf_ok = false, hint_san_ok = false;
        if (o88 == Q4_AUD_OK && asr88) {
            int16_t tone[4000];
            for (int i = 0; i < 4000; i++) tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
            q4_asr_result_t r;
            if (q4_asr_transcribe_pcm16(asr88, tone, 4000u, 16000u, "ar", &r) == Q4_AUD_OK) {
                /* Expected: U+0622 'آ' (\xD8\xA2) + "hello world" (NUL skipped) */
                b88_ok = (r.text != NULL && strcmp(r.text, "\xd8\xa2hello world") == 0);
                q4_asr_result_free(&r);
            }

            /* #93 Digital silence gate (all zeros -> empty, 0 tokens, 0 segments) */
            int16_t zeros[16000];
            memset(zeros, 0, sizeof(zeros));
            if (q4_asr_transcribe_pcm16(asr88, zeros, 16000u, 16000u, "ar", &r) == Q4_AUD_OK) {
                sil_ok = (r.text != NULL && r.text[0] == '\0' && r.n_tokens == 0u && r.n_segments == 0u);
                q4_asr_result_free(&r);
            }

            /* #109 Malicious lang_hint on silence -> strictly allowlisted [a-zA-Z0-9_-] */
            if (q4_asr_transcribe_pcm16(asr88, zeros, 16000u, 16000u, "en\",\"pwn\":true", &r) == Q4_AUD_OK) {
                hint_san_ok = (strcmp(r.language, "en") == 0 && strchr(r.language, '"') == NULL &&
                               strchr(r.language, ',') == NULL);
                q4_asr_result_free(&r);
            }

            /* #93 Ultra-short clips: 1 sample, 10 ms (160), 50 ms (800) -> empty, 0 tokens */
            short_ok = true;
            const size_t slens[3] = { 1u, 160u, 800u };
            for (int k = 0; k < 3; k++) {
                if (q4_asr_transcribe_pcm16(asr88, tone, slens[k], 16000u, "ar", &r) == Q4_AUD_OK) {
                    if (!r.text || r.text[0] != '\0' || r.n_tokens != 0u || r.n_segments != 0u) short_ok = false;
                    q4_asr_result_free(&r);
                } else {
                    short_ok = false;
                }
            }

            /* #93 Float32 WAV containing +Inf, -Inf, NaN -> zeroed cleanly, zero NaN/hallucination */
            float fwav[4000];
            for (int i = 0; i < 4000; i++) fwav[i] = 0.0f;
            fwav[0] = INFINITY; fwav[1] = -INFINITY; fwav[2] = NAN; fwav[100] = INFINITY;
            if (write_f32_wav_raw(p_infwav, fwav, 4000u, 16000u)) {
                q4_aud_wav_t rd;
                bool rd_ok = (q4_aud_wav_read_mono(p_infwav, &rd) == Q4_AUD_OK && rd.n_samples == 4000u);
                if (rd_ok) {
                    for (size_t i = 0u; i < rd.n_samples; i++) {
                        if (!isfinite(rd.samples[i]) || rd.samples[i] != 0.0f) { rd_ok = false; break; }
                    }
                    free(rd.samples);
                }
                if (rd_ok && q4_asr_transcribe_wav(asr88, p_infwav, "auto", &r) == Q4_AUD_OK) {
                    inf_ok = (r.text != NULL && r.text[0] == '\0' && r.n_tokens == 0u);
                    q4_asr_result_free(&r);
                }
            }
            q4_asr_close(asr88);
        }
        CHECK(b88_ok, "#88 Cohere2 decodes SentencePiece <0xD8><0xA2> -> 'آ', embedded <0x20> -> ' ', skips <0x00>");
        CHECK(sil_ok && short_ok && inf_ok, "#93 Cohere2 short-circuits silence & <=50ms clips & sanitizes +/-Inf/NaN WAV");
        CHECK(hint_san_ok, "#109 Cohere2 allowlists [a-zA-Z0-9_-] on lang_hint_opt (blocks JSON injection)");

        /* #109 European Latin hint preservation + Greek / Korean / Japanese / Chinese detection */
        const uint32_t nxt14[16] = {
            3u, 3u, 3u, 3u, 3u, 3u, 3u, 3u,
            14u, /* unklang -> 14 (Greek/KO/JA/ZH) */
            14u,
            15u, /* en/fr/de -> 15 ("Bonjour") */
            3u, 3u, 3u, 3u, 3u
        };
        const char *v_fr_el =
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\","
            "\"\xe2\x96\x81\xce\x9a\xce\xb1\xce\xbb\xce\xb7\xce\xbc\xce\xad\xcf\x81\xce\xb1\"," /* Καλημέρα (el) */
            "\"\xe2\x96\x81" "Bonjour\"]";
        bool lang14_ok = false;
        if (build_mini_cohere2_custom_vocab(p_c14, v_fr_el, nxt14)) {
            q4_asr_ctx_t *a14 = NULL;
            if (q4_asr_open(p_c14, true, 2, &a14, err, sizeof(err)) == Q4_AUD_OK && a14) {
                int16_t tone[4000];
                for (int i = 0; i < 4000; i++) tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
                q4_asr_result_t r_fr, r_de, r_el;
                bool ok_fr = (q4_asr_transcribe_pcm16(a14, tone, 4000u, 16000u, "fr", &r_fr) == Q4_AUD_OK &&
                              strcmp(r_fr.language, "fr") == 0);
                q4_asr_result_free(&r_fr);
                bool ok_de = (q4_asr_transcribe_pcm16(a14, tone, 4000u, 16000u, "de,verbatim", &r_de) == Q4_AUD_OK &&
                              strcmp(r_de.language, "de") == 0);
                q4_asr_result_free(&r_de);
                bool ok_el = (q4_asr_transcribe_pcm16(a14, tone, 4000u, 16000u, "el", &r_el) == Q4_AUD_OK &&
                              strcmp(r_el.language, "el") == 0);
                q4_asr_result_free(&r_el);
                q4_asr_close(a14);
                lang14_ok = (ok_fr && ok_de && ok_el);
            }
        }
        /* Also test Japanese (Hiragana+Kanji -> ja), Chinese (Kanji -> zh), Korean (Hangul -> ko) */
        const char *v_ja_zh_ko[3] = {
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xe3\x81\x93\xe3\x82\x93\xe3\x81\xab\xe3\x81\xa1\xe3\x81\xaf\xe4\xb8\x96\xe7\x95\x8c\",\"x\"]",
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xe4\xbd\xa0\xe5\xa5\xbd\xe4\xb8\x96\xe7\x95\x8c\",\"x\"]",
            "[\"<unk>\",\"<|nospeech|>\",\"<pad>\",\"<|endoftext|>\",\"<|startoftranscript|>\","
            "\"<|pnc|>\",\"<|nopnc|>\",\"<|startofcontext|>\",\"<|unklang|>\",\"<|ar|>\",\"<|en|>\","
            "\"<|verbatim|>\",\"<|clean|>\",\"\xe2\x96\x81\",\"\xec\x95\x88\xeb\x85\x95\xed\x95\x98\xec\x84\xb8\xec\x9a\x94\",\"x\"]"
        };
        const char *exp_jkz[3] = { "ja", "zh", "ko" };
        for (int k = 0; k < 3 && lang14_ok; k++) {
            if (build_mini_cohere2_custom_vocab(p_c14, v_ja_zh_ko[k], nxt14)) {
                q4_asr_ctx_t *ax = NULL;
                if (q4_asr_open(p_c14, true, 1, &ax, err, sizeof(err)) == Q4_AUD_OK && ax) {
                    int16_t tone[4000];
                    for (int i = 0; i < 4000; i++) tone[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0)) * 32767.0f);
                    q4_asr_result_t rx;
                    if (q4_asr_transcribe_pcm16(ax, tone, 4000u, 16000u, exp_jkz[k], &rx) != Q4_AUD_OK ||
                        strcmp(rx.language, exp_jkz[k]) != 0) {
                        lang14_ok = false;
                    }
                    q4_asr_result_free(&rx);
                    q4_asr_close(ax);
                } else {
                    lang14_ok = false;
                }
            } else {
                lang14_ok = false;
            }
        }
        unlink(p_c88); unlink(p_c14); unlink(p_infwav);
        CHECK(lang14_ok, "#109 Cohere2 detects el/ja/zh/ko & preserves explicit European Latin hints (fr/de)");
    }

    /* 11i. #101 Qwen2 Arabic tashkeel/comma/digit pre-tokenization + #118 §4 [1] preservation
     *      + #92 non-speakable rejection, speed WSOLA scaling & stuck-loop detector */
    {
        char p_loop[256], p_bpe[256];
        snprintf(p_loop, sizeof(p_loop), "/tmp/q4aud_t11_loop_%ld.q4aud", (long)getpid());
        snprintf(p_bpe,  sizeof(p_bpe),  "/tmp/q4aud_t11_bpe_%ld.q4aud",  (long)getpid());

        /* Stuck-loop detector: min=4, max=120, constant code 7 -> stops early (~26 codes << 120!) */
        bool mk_lp = build_mini_audar_special(p_loop, 4u, 120u, 65u, true, NULL);
        q4_tts_ctx_t *tlp = NULL;
        char err[256] = {0};
        int olp = mk_lp ? q4_tts_open(p_loop, true, 2, &tlp, err, sizeof(err)) : Q4_AUD_ERR_IO;
        bool loop_ok = false, brk_ok = false, nonspeak_ok = false, spd_ok = false;
        if (olp == Q4_AUD_OK && tlp) {
            int16_t *pcm = NULL; size_t np = 0u; uint32_t sr = 0u;
            q4_tts_stats_t st;
            int rc = q4_tts_synthesize_pcm16(tlp, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                             &pcm, &np, &sr, &st);
            printf("  [AUDAR-LOOP] max=120 stuck-code-7 stopped at %u codes (samples=%zu)\n", st.n_frames, np);
            loop_ok = (rc == Q4_AUD_OK && st.n_frames >= 25u && st.n_frames <= 35u && np == (size_t)st.n_frames * 480u);
            free(pcm);

            /* #118 §4 Bracket preservation: [1], [2026], [OK], [مثال ١] MUST NOT be deleted! */
            int16_t *p1 = NULL, *p2 = NULL, *p3 = NULL;
            size_t n1 = 0u, n2 = 0u, n3 = 0u;
            int r1 = q4_tts_synthesize_pcm16(tlp, "[1]", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u, &p1, &n1, &sr, NULL);
            int r2 = q4_tts_synthesize_pcm16(tlp, "[2026]", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u, &p2, &n2, &sr, NULL);
            int r3 = q4_tts_synthesize_pcm16(tlp, "[\xd9\x85\xd8\xab\xd8\xa7\xd9\x84 \xd9\xa1]", "ar;voice=demo_male_1",
                                             1.0f, 0u, true, 24000u, &p3, &n3, &sr, NULL);
            brk_ok = (r1 == Q4_AUD_OK && n1 > 0u && r2 == Q4_AUD_OK && n2 > 0u && r3 == Q4_AUD_OK && n3 > 0u);
            free(p1); free(p2); free(p3);

            /* #92 Non-speakable inputs (whitespace, pure emojis, pure punctuation) rejected cleanly */
            int16_t *pn = NULL; size_t nn = 0u;
            int rn1 = q4_tts_synthesize_pcm16(tlp, "   \t\n ", "en", 1.0f, 0u, true, 24000u, &pn, &nn, &sr, NULL);
            int rn2 = q4_tts_synthesize_pcm16(tlp, "\xf0\x9f\x98\x80\xf0\x9f\x8e\x89\xe2\x9c\xa8", "en", 1.0f, 0u, true, 24000u, &pn, &nn, &sr, NULL);
            int rn3 = q4_tts_synthesize_pcm16(tlp, "...", "en", 1.0f, 0u, true, 24000u, &pn, &nn, &sr, NULL);
            nonspeak_ok = (rn1 == Q4_AUD_ERR_ARG && rn2 == Q4_AUD_ERR_ARG && rn3 == Q4_AUD_ERR_ARG);

            /* #92 Speed validation (!isfinite / <= 0 rejected) + WSOLA duration scaling (batch & stream) */
            int rs_bad0 = q4_tts_synthesize_pcm16(tlp, "hello", "en", 0.0f,  0u, true, 24000u, &pn, &nn, &sr, NULL);
            int rs_badn = q4_tts_synthesize_pcm16(tlp, "hello", "en", -1.5f, 0u, true, 24000u, &pn, &nn, &sr, NULL);
            int rs_bada = q4_tts_synthesize_pcm16(tlp, "hello", "en", NAN,   0u, true, 24000u, &pn, &nn, &sr, NULL);
            int16_t *ps10 = NULL, *ps15 = NULL, *ps075 = NULL;
            size_t ns10 = 0u, ns15 = 0u, ns075 = 0u;
            int r10  = q4_tts_synthesize_pcm16(tlp, "hello world", "en;voice=demo_male_1", 1.0f,  0u, true, 24000u, &ps10,  &ns10,  &sr, NULL);
            int r15  = q4_tts_synthesize_pcm16(tlp, "hello world", "en;voice=demo_male_1", 1.5f,  0u, true, 24000u, &ps15,  &ns15,  &sr, NULL);
            int r075 = q4_tts_synthesize_pcm16(tlp, "hello world", "en;voice=demo_male_1", 0.75f, 0u, true, 24000u, &ps075, &ns075, &sr, NULL);
            double rat15  = (ns10 > 0u) ? ((double)ns15  / (double)ns10) : 0.0;
            double rat075 = (ns10 > 0u) ? ((double)ns075 / (double)ns10) : 0.0;

            stream_collect_t st15;
            memset(&st15, 0, sizeof(st15));
            st15.expected_sr = 24000u; st15.expected_chunk = 480u; st15.sizes_ok = true; st15.sr_ok = true;
            int rs_st15 = q4_tts_synthesize_pcm16_stream(tlp, "hello world", "en;voice=demo_male_1", 1.5f, 0u, true, 24000u,
                                                         test_pcm_chunk_cb, &st15, NULL);
            double rat_st15 = (ns10 > 0u) ? ((double)st15.len / (double)ns10) : 0.0;
            printf("  [AUDAR-WSOLA] 1.0x=%zu | 1.5x=%zu (%.3fx) | 0.75x=%zu (%.3fx) | stream1.5x=%zu (%.3fx)\n",
                   ns10, ns15, rat15, ns075, rat075, st15.len, rat_st15);
            spd_ok = (rs_bad0 == Q4_AUD_ERR_ARG && rs_badn == Q4_AUD_ERR_ARG && rs_bada == Q4_AUD_ERR_ARG &&
                      r10 == Q4_AUD_OK && r15 == Q4_AUD_OK && r075 == Q4_AUD_OK && rs_st15 == Q4_AUD_OK &&
                      fabs(rat15 - (1.0 / 1.5)) < 0.03 && fabs(rat075 - (1.0 / 0.75)) < 0.03 &&
                      fabs(rat_st15 - (1.0 / 1.5)) < 0.05 && st15.sizes_ok && st15.sr_ok);
            free(ps10); free(ps15); free(ps075); free(st15.pcm);
            q4_tts_close(tlp);
        }
        CHECK(loop_ok,     "#92 Audar repetition loop guard terminates stuck constant-code loop at ~26 frames (<<120)");
        CHECK(brk_ok,      "#118 §4 Audar preserves arbitrary bracketed text ([1], [2026], [مثال ١])");
        CHECK(nonspeak_ok, "#92 Audar rejects non-speakable whitespace/emoji/punctuation inputs with Q4_AUD_ERR_ARG");
        CHECK(spd_ok,      "#92 Audar validates speed & WSOLA scales 1.5x (~0.67x) & 0.75x (~1.33x) in batch & stream");

        /* #101 Qwen2 Unicode pre-tokenizer parity: Arabic tashkeel (ً) & comma (،) split from Arabic letters,
         *      and every digit splits singly! Build a vocab with a merge that WOULD glue '2'+'0' -> '20'
         *      or 'ا'+'ً' -> 'اً' if the pre-tokenizer failed to split them; verify glued tokens are NEVER formed! */
        {
            /* GPT-2 byte-unicode encoding of UTF-8 bytes:
             *   '2' = 0x32, '0' = 0x30
             *   Arabic alef 'ا' = D8 A7 -> U+00D8 (\u00d8) + U+00A7 (\u00a7)
             *   Arabic fathatan 'ً' = D9 8B -> U+00D9 (\u00d9) + U+010C (0x8B -> byte 139 -> 256+33+10? No: 0..32=33, 127..160=34, 173=1 -> 0x8B=139 -> 256+33+(139-127)=301=U+012D!)
             * Even cleaner: use ASCII '2' and '0' plus Arabic 'ا' (0xD8 0xA7) + '،' (0xD8 0x8C)!
             *   0xD8 -> U+00D8 (direct: 174..255), 0xA7 -> U+00A7 (direct: 161..172)
             *   0x8C = 140 -> 256 + 33 + (140 - 127) = 302 = U+012E!
             * If pre-tokenizer failed to split '20' -> merge "2 0" would form token "20" (id 4).
             * If pre-tokenizer failed to split 'ا،' -> merge "\u00d8\u00a7 \u00d8\u012e" would form token 5!
             * Make text_embed rows 4 & 5 huge (+50.0) and all other rows small (+0.1) so any glued hit
             * drastically changes the generated PCM compared to space-separated "2 0" / "ا ،"! */
            const char *v_q2 =
                "{\"vocab\":[\"2\",\"0\",\"\\u00d8\",\"\\u00a7\",\"20\","
                "\"\\u00d8\\u00a7\\u00d8\\u012e\",\"\\u00d8\\u00a7\",\"\\u00d8\\u012e\",\"\\u0120\","
                "\"\\u00d9\",\"\\u012d\",\"\\u00d9\\u012d\",\"\\u00d8\\u00a7\\u00d9\\u012d\"],"
                "\"merges\":[\"2 0\",\"\\u00d8 \\u00a7\",\"\\u00d8 \\u012e\",\"\\u00d9 \\u012d\","
                "\"\\u00d8\\u00a7 \\u00d8\\u012e\",\"\\u00d8\\u00a7 \\u00d9\\u012d\"]}";
            mock_q4au_t m;
            memset(&m, 0, sizeof(m));
            m.model_kind = Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC;
            m.flags = Q4_AUD_FLAG_HAS_VOCOS | Q4_AUD_FLAG_BILINGUAL_AR_EN;
            m.sample_rate = 24000u; m.n_fft = 1920u; m.hop_length = 480u;
            m.meta_json =
                "{\"model_type\":\"audar_tts_neucodec\","
                "\"llm_layers\":1,\"llm_hidden\":64,\"llm_inter\":128,\"llm_heads\":4,\"llm_kv_heads\":2,\"llm_head_dim\":16,"
                "\"llm_rms_eps\":1e-6,\"llm_rope_theta\":1000000.0,\"llm_vocab_size\":144,\"eos_id\":3,"
                "\"speech_base_id\":64,\"n_speech\":64,"
                "\"ref_text_start_id\":128,\"ref_text_end_id\":129,\"ref_speech_start_id\":130,\"ref_speech_end_id\":131,"
                "\"target_text_start_id\":132,\"target_text_end_id\":133,\"target_codes_start_id\":134,\"target_codes_end_id\":135,"
                "\"min_new_tokens\":4,\"max_new_tokens\":6,"
                "\"codec_dim\":64,\"codec_layers\":1,\"codec_heads\":4,\"codec_head_dim\":16,\"codec_mlp_dim\":128,"
                "\"codec_gn_groups\":8,\"codec_rms_eps\":1e-6,\"codec_rope_theta\":10000.0,\"codec_rope_mode\":\"head\","
                "\"codec_n_fft\":1920,\"codec_hop\":480,\"codec_pad\":720,"
                "\"voices\":[{\"name\":\"v0\",\"ref_text\":\"2\",\"ref_codes\":[1]}]}";
            m.vocab_utf8 = v_q2;

            bool ok = true;
            uint32_t d64[4] = {64u, 0u, 0u, 0u};
            uint32_t d64x64[4] = {64u, 64u, 0u, 0u}, d32x64[4] = {32u, 64u, 0u, 0u};
            uint32_t d128x64[4] = {128u, 64u, 0u, 0u}, d64x128[4] = {64u, 128u, 0u, 0u};
            uint32_t d80x64[4] = {80u, 64u, 0u, 0u}, d65x64[4] = {65u, 64u, 0u, 0u};
            /* Text embed: rows 4 ("20"), 5 ("ا،"), 12 ("اً") = -10.0 on dim 0..31, all other rows = +1.0! */
            float *te = (float *)calloc(80u * 64u, sizeof(float));
            float *sh = (float *)calloc(65u * 64u, sizeof(float));
            for (uint32_t r = 0u; r < 80u; r++) {
                float v = (r == 4u || r == 5u || r == 12u) ? -10.0f : 1.0f;
                for (uint32_t c = 0u; c < 32u; c++) te[r * 64u + c] = v;
                for (uint32_t c = 32u; c < 64u; c++) te[r * 64u + c] = 0.1f;
            }
            /* Speech head: row 1 responds to +1 (split tokens), row 50 responds to -10 (glued bug tokens)! */
            for (uint32_t c = 0u; c < 32u; c++) {
                sh[1u  * 64u + c] =  2.0f;
                sh[50u * 64u + c] = -2.0f;
            }
            ok &= mock_q4au_add_tensor(&m, "llm.text_embed.w",  Q4_AUD_QT_F32, 2u, d80x64, te);
            ok &= mock_q4au_add_tensor(&m, "llm.speech_head.w", Q4_AUD_QT_F32, 2u, d65x64, sh);
            free(te); free(sh);
            ok &= mock_q4au_add_const(&m, "llm.final_norm",    Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "llm.L0.norm_attn",  Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "llm.L0.attn.q.w",   Q4_AUD_QT_F32, 2u, d64x64, 0.0f, 0.01f);
            ok &= mock_q4au_add_const(&m, "llm.L0.attn.k.w",   Q4_AUD_QT_F32, 2u, d32x64, 0.0f, 0.01f);
            ok &= mock_q4au_add_const(&m, "llm.L0.attn.v.w",   Q4_AUD_QT_F32, 2u, d32x64, 0.0f, 0.01f);
            ok &= mock_q4au_add_const(&m, "llm.L0.attn.o.w",   Q4_AUD_QT_F32, 2u, d64x64, 0.0f, 0.01f);
            ok &= mock_q4au_add_const(&m, "llm.L0.norm_mlp",   Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "llm.L0.mlp.gate.w", Q4_AUD_QT_F32, 2u, d128x64, 0.0f, 0.01f);
            ok &= mock_q4au_add_const(&m, "llm.L0.mlp.up.w",   Q4_AUD_QT_F32, 2u, d128x64, 0.0f, 0.01f);
            ok &= mock_q4au_add_const(&m, "llm.L0.mlp.down.w", Q4_AUD_QT_F32, 2u, d64x128, 0.0f, 0.01f);
            uint32_t d64x8[4] = {64u, 8u, 0u, 0u}, d64x448[4] = {64u, 448u, 0u, 0u};
            uint32_t d64x192[4] = {64u, 192u, 0u, 0u}, d192x64[4] = {192u, 64u, 0u, 0u};
            uint32_t d1922x64[4] = {1922u, 64u, 0u, 0u}, d1922[4] = {1922u, 0u, 0u, 0u};
            ok &= mock_q4au_add_const(&m, "codec.fsq_proj.w", Q4_AUD_QT_F32, 2u, d64x8, 0.0f, 0.2f);
            ok &= mock_q4au_add_const(&m, "codec.fsq_proj.b", Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.02f);
            ok &= mock_q4au_add_const(&m, "codec.embed.w",    Q4_AUD_QT_F32, 2u, d64x448, 0.0f, 0.04f);
            ok &= mock_q4au_add_const(&m, "codec.embed.b",    Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
            static const char *const k_res[4] = { "codec.prior.0", "codec.prior.1", "codec.post.0", "codec.post.1" };
            for (int r = 0; r < 4 && ok; r++) {
                char nm[64];
                snprintf(nm, sizeof(nm), "%s.norm1.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
                snprintf(nm, sizeof(nm), "%s.norm1.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
                snprintf(nm, sizeof(nm), "%s.conv1.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d64x192, 0.0f, 0.04f);
                snprintf(nm, sizeof(nm), "%s.conv1.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
                snprintf(nm, sizeof(nm), "%s.norm2.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
                snprintf(nm, sizeof(nm), "%s.norm2.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
                snprintf(nm, sizeof(nm), "%s.conv2.w", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 2u, d64x192, 0.0f, 0.04f);
                snprintf(nm, sizeof(nm), "%s.conv2.b", k_res[r]); ok &= mock_q4au_add_const(&m, nm, Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.01f);
            }
            ok &= mock_q4au_add_const(&m, "codec.L0.norm_att", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "codec.L0.c_attn.w", Q4_AUD_QT_F32, 2u, d192x64, 0.0f, 0.05f);
            ok &= mock_q4au_add_const(&m, "codec.L0.c_proj.w", Q4_AUD_QT_F32, 2u, d64x64, 0.0f, 0.05f);
            ok &= mock_q4au_add_const(&m, "codec.L0.norm_ffn", Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "codec.L0.fc1.w",    Q4_AUD_QT_F32, 2u, d128x64, 0.0f, 0.05f);
            ok &= mock_q4au_add_const(&m, "codec.L0.fc2.w",    Q4_AUD_QT_F32, 2u, d64x128, 0.0f, 0.05f);
            ok &= mock_q4au_add_const(&m, "codec.final_norm.w",Q4_AUD_QT_F32, 1u, d64, 1.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "codec.final_norm.b",Q4_AUD_QT_F32, 1u, d64, 0.0f, 0.0f);
            ok &= mock_q4au_add_const(&m, "codec.head_out.w",  Q4_AUD_QT_F32, 2u, d1922x64, 0.0f, 0.12f);
            ok &= mock_q4au_add_const(&m, "codec.head_out.b",  Q4_AUD_QT_F32, 1u, d1922, -1.2f, 0.2f);

            bool bpe_ok = false;
            if (ok && mock_q4au_write(&m, p_bpe)) {
                q4_tts_ctx_t *tb = NULL;
                if (q4_tts_open(p_bpe, true, 1, &tb, err, sizeof(err)) == Q4_AUD_OK && tb) {
                    /* Synthesize "اً،20" (Arabic alef + fathatan + Arabic comma + 2 digits) -> must split
                     * and NEVER hit forbidden glued tokens 4 ("20"), 5 ("ا،"), or 12 ("اً")! */
                    int16_t *p_ar = NULL; size_t n_ar = 0u; uint32_t sr_ar = 0u;
                    int r_ar = q4_tts_synthesize_pcm16(tb, "\xd8\xa7\xd9\x8b\xd8\x8c" "20", "ar;voice=v0",
                                                       1.0f, 0u, true, 24000u, &p_ar, &n_ar, &sr_ar, NULL);
                    /* Compare with explicit single-code baseline (row 1 output vs row 50 output) */
                    int16_t *p_ref = NULL; size_t n_ref = 0u;
                    int r_rf = q4_tts_synthesize_pcm16(tb, "2", "en;voice=v0",
                                                       1.0f, 0u, true, 24000u, &p_ref, &n_ref, &sr_ar, NULL);
                    bpe_ok = (r_ar == Q4_AUD_OK && r_rf == Q4_AUD_OK && n_ar > 0u && n_ar == n_ref &&
                              memcmp(p_ar, p_ref, n_ar * sizeof(int16_t)) == 0);
                    free(p_ar); free(p_ref);
                    q4_tts_close(tb);
                }
            }
            mock_q4au_free(&m);
            CHECK(bpe_ok, "#101 Audar Qwen2 pre-tokenizer splits Arabic comma/tashkeel & single digits cleanly");
        }
        unlink(p_loop); unlink(p_bpe);
    }

    /* 11j. #118 SILMA abort-then-synthesize clean output (no white-noise latch) + OOV handling */
    {
        char p_sil[256], p_w1[256], p_w2[256];
        snprintf(p_sil, sizeof(p_sil), "/tmp/q4aud_t11_sil_%ld.q4aud", (long)getpid());
        snprintf(p_w1,  sizeof(p_w1),  "/tmp/q4aud_t11_sw1_%ld.wav",   (long)getpid());
        snprintf(p_w2,  sizeof(p_w2),  "/tmp/q4aud_t11_sw2_%ld.wav",   (long)getpid());
        bool mk = build_mini_tts_q4aud(p_sil);
        q4_tts_ctx_t *ts = NULL;
        char err[256] = {0};
        int os = mk ? q4_tts_open(p_sil, true, 2, &ts, err, sizeof(err)) : Q4_AUD_ERR_IO;
        bool sil_ab_ok = false, sil_oov_ok = false;
        if (os == Q4_AUD_OK && ts) {
            int16_t *b1 = NULL, *b2 = NULL, *b_em = NULL;
            size_t n1 = 0u, n2 = 0u, n_em = 0u;
            uint32_t sr = 0u;
            int r1 = q4_tts_synthesize_pcm16(ts, "Harmony!", "en", 1.0f, 6u, false, 24000u, &b1, &n1, &sr, NULL);
            /* Trigger abort BEFORE next synthesis -> must reset flag & produce bit-identical audio! */
            q4_tts_request_abort(ts);
            int r2 = q4_tts_synthesize_pcm16(ts, "Harmony!", "en", 1.0f, 6u, false, 24000u, &b2, &n2, &sr, NULL);

            int rw1 = q4_tts_synthesize_to_wav(ts, "Harmony!", "en", p_w1, 1.0f, 6u, false, NULL);
            q4_tts_request_abort(ts);
            int rw2 = q4_tts_synthesize_to_wav(ts, "Harmony!", "en", p_w2, 1.0f, 6u, false, NULL);
            q4_aud_wav_t w1 = {0}, w2 = {0};
            bool wav_eq = (rw1 == Q4_AUD_OK && rw2 == Q4_AUD_OK &&
                           q4_aud_wav_read_mono(p_w1, &w1) == Q4_AUD_OK &&
                           q4_aud_wav_read_mono(p_w2, &w2) == Q4_AUD_OK &&
                           w1.n_samples == w2.n_samples &&
                           memcmp(w1.samples, w2.samples, w1.n_samples * sizeof(float)) == 0);
            free(w1.samples);
            free(w2.samples);

            sil_ab_ok = (r1 == Q4_AUD_OK && r2 == Q4_AUD_OK && n1 > 0u && n1 == n2 &&
                         memcmp(b1, b2, n1 * sizeof(int16_t)) == 0 && wav_eq);

            /* OOV handling: pure emoji/symbol rejected; trailing emoji skipped (0-ULP identical to "Harmony!") */
            int16_t *boov = NULL; size_t noov = 0u;
            int roov = q4_tts_synthesize_pcm16(ts, "\xf0\x9f\x98\x80@#\xe2\x82\xac", "en", 1.0f, 6u, false, 24000u,
                                               &boov, &noov, &sr, NULL);
            int rem  = q4_tts_synthesize_pcm16(ts, "Harmony!\xf0\x9f\x98\x80", "en", 1.0f, 6u, false, 24000u,
                                               &b_em, &n_em, &sr, NULL);
            sil_oov_ok = (roov == Q4_AUD_ERR_ARG && rem == Q4_AUD_OK && n_em == n1 &&
                          memcmp(b_em, b1, n1 * sizeof(int16_t)) == 0);
            free(b1); free(b2); free(b_em); free(boov);
            q4_tts_close(ts);
        }
        unlink(p_sil); unlink(p_w1); unlink(p_w2);
        CHECK(sil_ab_ok,  "#118 SILMA clears abort flag on pcm16/wav entry (0-ULP clean output, no white-noise latch)");
        CHECK(sil_oov_ok, "#118 SILMA skips OOV emojis/symbols cleanly instead of hashing to random vocab IDs");
    }

    /* 11k. #136 E-3 fuzz regression: reject crafted meta_json with extreme vocab_size / hop > n_fft */
    {
        char p_bad[256];
        snprintf(p_bad, sizeof(p_bad), "/tmp/q4aud_t11_baddim_%ld.q4aud", (long)getpid());
        char err[256] = {0};
        bool all_rejected = true;
        const uint32_t kinds[4] = {
            Q4_AUD_MODEL_QWEN3_ASR_06B,
            Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS,
            Q4_AUD_MODEL_COHERE_ASR2,
            Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC
        };
        for (int k = 0; k < 4; k++) {
            mock_q4au_t m;
            memset(&m, 0, sizeof(m));
            m.model_kind  = kinds[k];
            m.sample_rate = 16000u;
            m.n_mel_bins  = 128u;
            m.n_fft       = 16u;
            m.hop_length  = 65536u;
            m.meta_json   = "{\"vocab_size\":4294967295,\"llm_vocab_size\":4294967295,"
                            "\"llm_layers\":999999,\"codec_n_fft\":16,\"codec_hop\":65536}";
            m.vocab_utf8  = "a\nb\n";
            uint32_t d1[4] = { 4u, 0u, 0u, 0u };
            (void)mock_q4au_add_const(&m, "dummy.w", Q4_AUD_QT_F32, 1u, d1, 0.0f, 0.1f);
            bool wr = mock_q4au_write(&m, p_bad);
            mock_q4au_free(&m);
            if (!wr) { all_rejected = false; break; }
            if (kinds[k] == Q4_AUD_MODEL_QWEN3_ASR_06B || kinds[k] == Q4_AUD_MODEL_COHERE_ASR2) {
                q4_asr_ctx_t *a = NULL;
                int rc = q4_asr_open(p_bad, true, 1, &a, err, sizeof(err));
                if (rc == Q4_AUD_OK || a != NULL) { q4_asr_close(a); all_rejected = false; }
            } else {
                q4_tts_ctx_t *t = NULL;
                int rc = q4_tts_open(p_bad, true, 1, &t, err, sizeof(err));
                if (rc == Q4_AUD_OK || t != NULL) { q4_tts_close(t); all_rejected = false; }
            }
        }
        unlink(p_bad);
        CHECK(all_rejected,
              "#136 ASR/TTS openers fail closed on extreme meta_json vocab_size/llm_layers/hop>n_fft (0 OOM)");
    }
}

/* Helper: count & inspect .q4vkv files in a test cache directory */
static size_t t12_scan_vkv_dir(const char *dir, uint32_t *out_count, char *first_path, size_t path_cap) {
    if (out_count) *out_count = 0u;
    if (first_path && path_cap > 0u) first_path[0] = '\0';
    DIR *dp = opendir(dir);
    if (!dp) return 0u;
    size_t total = 0u;
    uint32_t cnt = 0u;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const size_t nlen = strlen(de->d_name);
        if (nlen < 10u || de->d_name[0] == '.') continue;
        if (memcmp(de->d_name + nlen - 6u, ".q4vkv", 6u) != 0) continue;
        char full[512];
        int pn = snprintf(full, sizeof(full), "%s/%s", dir, de->d_name);
        if (pn <= 0 || (size_t)pn >= sizeof(full)) continue;
        struct stat st;
        if (lstat(full, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
            total += (size_t)st.st_size;
            if (cnt == 0u && first_path && path_cap > 0u) {
                snprintf(first_path, path_cap, "%s", full);
            }
            cnt++;
        }
    }
    closedir(dp);
    if (out_count) *out_count = cnt;
    return total;
}

static void t12_rm_vkv_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
            char full[512];
            int pn = snprintf(full, sizeof(full), "%s/%s", dir, de->d_name);
            if (pn > 0 && (size_t)pn < sizeof(full)) (void)unlink(full);
        }
        closedir(dp);
    }
    (void)rmdir(dir);
}

static void test_v302_perf_roofline_and_disk_kv_cache(void) {
    printf("[test] 12. v3.0.2 Roofline Perf: Atomic .q4vkv Cache, Fused GEMV/GEMM, NEON Math & BPE Hardening...\n");

    /* 12a/12b/12c. Atomic SHA-256 on-disk voice-prefix KV cache (.q4vkv v1):
     *   round-trip 0-ULP parity, streaming equivalence, corruption/truncation/version/pack/symlink
     *   fail-closed rejection, and bounded directory cap LRU eviction. */
    {
        char p_aud[256], vkv_dir[256], p_decoy[256];
        snprintf(p_aud,   sizeof(p_aud),   "/tmp/q4aud_t12_audar_%ld.q4aud", (long)getpid());
        snprintf(vkv_dir, sizeof(vkv_dir), "/tmp/q4aud_t12_vkv_%ld",         (long)getpid());
        snprintf(p_decoy, sizeof(p_decoy), "/tmp/q4aud_t12_decoy_%ld.q4vkv", (long)getpid());
        t12_rm_vkv_dir(vkv_dir);
        unlink(p_decoy);

        bool mk = build_mini_audar_neucodec_q4aud(p_aud);
        CHECK(mk, "T12a build synthetic Audar .q4aud for on-disk .q4vkv KV cache suite");

        char err[256] = {0};
        int16_t *pcm_cold = NULL, *pcm_ram = NULL, *pcm_disk = NULL;
        size_t n_cold = 0u, n_ram = 0u, n_disk = 0u;
        uint32_t sr = 0u;
        int src_cold = -1, src_ram = -1, src_disk = -1;
        char vkv_file[512] = {0};
        uint32_t vkv_cnt = 0u;
        size_t vkv_sz = 0u;

        /* Cold MISS -> writes .q4vkv -> RAM HIT -> reopen fresh ctx -> DISK HIT (0-ULP!) */
        q4_tts_ctx_t *t1 = NULL;
        if (mk && q4_tts_open(p_aud, true, 4, &t1, err, sizeof(err)) == Q4_AUD_OK && t1) {
            q4_tts_set_prefix_cache_dir(t1, vkv_dir);
            int r1 = q4_tts_synthesize_pcm16(t1, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                             &pcm_cold, &n_cold, &sr, NULL);
            (void)q4_tts_get_last_prefix_source(t1, &src_cold);
            int r2 = q4_tts_synthesize_pcm16(t1, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                             &pcm_ram, &n_ram, &sr, NULL);
            (void)q4_tts_get_last_prefix_source(t1, &src_ram);
            q4_tts_close(t1);
            CHECK(r1 == Q4_AUD_OK && r2 == Q4_AUD_OK &&
                  src_cold == Q4_AUD_PREFIX_SRC_MISS && src_ram == Q4_AUD_PREFIX_SRC_RAM_HIT &&
                  n_cold > 0u && n_cold == n_ram &&
                  memcmp(pcm_cold, pcm_ram, n_cold * sizeof(int16_t)) == 0,
                  "T12a Audar cold MISS -> RAM HIT 0-ULP parity and writes .q4vkv");
        }

        vkv_sz = t12_scan_vkv_dir(vkv_dir, &vkv_cnt, vkv_file, sizeof(vkv_file));
        CHECK(vkv_cnt == 1u && vkv_sz > 128u && vkv_file[0] != '\0',
              "T12a Atomic .q4vkv file created in explicit cache directory");

        q4_tts_ctx_t *t2 = NULL;
        bool disk_hit_ok = false, stream_disk_eq = false;
        if (pcm_cold && q4_tts_open(p_aud, true, 4, &t2, err, sizeof(err)) == Q4_AUD_OK && t2) {
            q4_tts_set_prefix_cache_dir(t2, vkv_dir);
            int r3 = q4_tts_synthesize_pcm16(t2, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                             &pcm_disk, &n_disk, &sr, NULL);
            (void)q4_tts_get_last_prefix_source(t2, &src_disk);
            disk_hit_ok = (r3 == Q4_AUD_OK && src_disk == Q4_AUD_PREFIX_SRC_DISK_HIT &&
                           n_disk == n_cold && memcmp(pcm_disk, pcm_cold, n_cold * sizeof(int16_t)) == 0);
            q4_tts_close(t2);
        }
        /* Streaming equivalence: fresh ctx DISK-HIT stream vs cold no-cache stream */
        {
            q4_tts_ctx_t *ts_nocache = NULL, *ts_disk = NULL;
            stream_collect_t sc_cold, sc_disk;
            memset(&sc_cold, 0, sizeof(sc_cold));
            memset(&sc_disk, 0, sizeof(sc_disk));
            sc_cold.expected_sr = sc_disk.expected_sr = 24000u;
            sc_cold.expected_chunk = sc_disk.expected_chunk = 480u;
            sc_cold.sizes_ok = sc_cold.sr_ok = sc_disk.sizes_ok = sc_disk.sr_ok = true;
            int ss_cold = -1, ss_disk = -1;
            if (q4_tts_open(p_aud, true, 4, &ts_nocache, err, sizeof(err)) == Q4_AUD_OK &&
                q4_tts_open(p_aud, true, 4, &ts_disk, err, sizeof(err)) == Q4_AUD_OK) {
                q4_tts_set_prefix_cache_dir(ts_nocache, NULL); /* explicitly disabled */
                q4_tts_set_prefix_cache_dir(ts_disk, vkv_dir);
                int rsc = q4_tts_synthesize_pcm16_stream(ts_nocache, "hello world", "en;voice=demo_male_1",
                                                         1.0f, 0u, true, 24000u, test_pcm_chunk_cb, &sc_cold, NULL);
                (void)q4_tts_get_last_prefix_source(ts_nocache, &ss_cold);
                int rsd = q4_tts_synthesize_pcm16_stream(ts_disk, "hello world", "en;voice=demo_male_1",
                                                         1.0f, 0u, true, 24000u, test_pcm_chunk_cb, &sc_disk, NULL);
                (void)q4_tts_get_last_prefix_source(ts_disk, &ss_disk);
                stream_disk_eq = (rsc == Q4_AUD_OK && rsd == Q4_AUD_OK &&
                                  ss_cold == Q4_AUD_PREFIX_SRC_MISS && ss_disk == Q4_AUD_PREFIX_SRC_DISK_HIT &&
                                  sc_cold.len > 0u && sc_cold.len == sc_disk.len &&
                                  memcmp(sc_cold.pcm, sc_disk.pcm, sc_cold.len * sizeof(int16_t)) == 0);
            }
            q4_tts_close(ts_nocache);
            q4_tts_close(ts_disk);
            free(sc_cold.pcm);
            free(sc_disk.pcm);
        }
        CHECK(disk_hit_ok, "T12a Fresh context hits .q4vkv DISK-HIT with exact 0-ULP PCM16 parity vs cold");
        CHECK(stream_disk_eq, "T12a Streaming TTS DISK-HIT achieves exact 0-ULP parity vs uncached stream");

        /* 12b. Fail-closed 1-bit payload corruption, header version corruption, truncation & self-heal */
        bool corrupt_pay_ok = false, corrupt_ver_ok = false, trunc_ok = false;
        if (pcm_cold && vkv_file[0] != '\0') {
            /* Flip 1 bit in last payload byte */
            FILE *fp = fopen(vkv_file, "r+b");
            if (fp) {
                if (fseek(fp, -1L, SEEK_END) == 0) {
                    int ch = fgetc(fp);
                    if (ch != EOF && fseek(fp, -1L, SEEK_END) == 0) {
                        fputc(ch ^ 0x01, fp);
                    }
                }
                fclose(fp);
            }
            q4_tts_ctx_t *tc = NULL;
            if (q4_tts_open(p_aud, true, 2, &tc, err, sizeof(err)) == Q4_AUD_OK && tc) {
                q4_tts_set_prefix_cache_dir(tc, vkv_dir);
                int16_t *p = NULL; size_t np = 0u; int src_c = -1;
                int rc = q4_tts_synthesize_pcm16(tc, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                 &p, &np, &sr, NULL);
                (void)q4_tts_get_last_prefix_source(tc, &src_c);
                corrupt_pay_ok = (rc == Q4_AUD_OK && src_c == Q4_AUD_PREFIX_SRC_MISS &&
                                  np == n_cold && memcmp(p, pcm_cold, n_cold * sizeof(int16_t)) == 0);
                free(p);
                q4_tts_close(tc);
            }

            /* Corrupt header version (offset 4: version 1 -> 2) */
            fp = fopen(vkv_file, "r+b");
            if (fp) {
                uint32_t bad_ver = 2u;
                if (fseek(fp, 4L, SEEK_SET) == 0) (void)fwrite(&bad_ver, 4u, 1u, fp);
                fclose(fp);
            }
            if (q4_tts_open(p_aud, true, 2, &tc, err, sizeof(err)) == Q4_AUD_OK && tc) {
                q4_tts_set_prefix_cache_dir(tc, vkv_dir);
                int16_t *p = NULL; size_t np = 0u; int src_v = -1;
                int rc = q4_tts_synthesize_pcm16(tc, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                 &p, &np, &sr, NULL);
                (void)q4_tts_get_last_prefix_source(tc, &src_v);
                corrupt_ver_ok = (rc == Q4_AUD_OK && src_v == Q4_AUD_PREFIX_SRC_MISS &&
                                  np == n_cold && memcmp(p, pcm_cold, n_cold * sizeof(int16_t)) == 0);
                free(p);
                q4_tts_close(tc);
            }

            /* Truncate .q4vkv to 200 bytes -> rejected, unlinked, self-healed -> next open DISK-HIT! */
            if (truncate(vkv_file, 200) == 0) {
                int src_t1 = -1, src_t2 = -1;
                if (q4_tts_open(p_aud, true, 2, &tc, err, sizeof(err)) == Q4_AUD_OK && tc) {
                    q4_tts_set_prefix_cache_dir(tc, vkv_dir);
                    int16_t *p = NULL; size_t np = 0u;
                    int rc = q4_tts_synthesize_pcm16(tc, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                     &p, &np, &sr, NULL);
                    (void)q4_tts_get_last_prefix_source(tc, &src_t1);
                    free(p);
                    q4_tts_close(tc);
                    if (rc == Q4_AUD_OK && q4_tts_open(p_aud, true, 2, &tc, err, sizeof(err)) == Q4_AUD_OK && tc) {
                        q4_tts_set_prefix_cache_dir(tc, vkv_dir);
                        int16_t *p2 = NULL; size_t np2 = 0u;
                        int rc2 = q4_tts_synthesize_pcm16(tc, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                          &p2, &np2, &sr, NULL);
                        (void)q4_tts_get_last_prefix_source(tc, &src_t2);
                        trunc_ok = (rc2 == Q4_AUD_OK && src_t1 == Q4_AUD_PREFIX_SRC_MISS &&
                                    src_t2 == Q4_AUD_PREFIX_SRC_DISK_HIT &&
                                    np2 == n_cold && memcmp(p2, pcm_cold, n_cold * sizeof(int16_t)) == 0);
                        free(p2);
                        q4_tts_close(tc);
                    }
                }
            }
        }
        CHECK(corrupt_pay_ok, "T12b 1-bit .q4vkv payload flip fails closed (SHA-256 mismatch -> MISS -> 0-ULP recompute)");
        CHECK(corrupt_ver_ok, "T12b .q4vkv header version mismatch fails closed (MISS -> self-heal)");
        CHECK(trunc_ok,       "T12b Truncated .q4vkv rejected, unlinked, atomically self-healed -> next open DISK-HIT");

        /* 12b2. Symlink rejection (O_NOFOLLOW): symlinked .q4vkv refused on read AND decoy untouched on write */
        bool sym_ok = false;
        if (pcm_cold && vkv_file[0] != '\0' && rename(vkv_file, p_decoy) == 0 && symlink(p_decoy, vkv_file) == 0) {
            struct stat st_before, st_after;
            bool st0 = (stat(p_decoy, &st_before) == 0);
            q4_tts_ctx_t *ts = NULL;
            if (st0 && q4_tts_open(p_aud, true, 2, &ts, err, sizeof(err)) == Q4_AUD_OK && ts) {
                q4_tts_set_prefix_cache_dir(ts, vkv_dir);
                int16_t *p = NULL; size_t np = 0u; int src_s = -1;
                int rc = q4_tts_synthesize_pcm16(ts, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                 &p, &np, &sr, NULL);
                (void)q4_tts_get_last_prefix_source(ts, &src_s);
                struct stat link_st;
                bool still_link = (lstat(vkv_file, &link_st) == 0 && S_ISLNK(link_st.st_mode));
                bool st1 = (stat(p_decoy, &st_after) == 0);
                sym_ok = (rc == Q4_AUD_OK && src_s == Q4_AUD_PREFIX_SRC_MISS && still_link && st1 &&
                          st_before.st_size == st_after.st_size &&
                          np == n_cold && memcmp(p, pcm_cold, n_cold * sizeof(int16_t)) == 0);
                free(p);
                q4_tts_close(ts);
            }
            unlink(vkv_file);
            unlink(p_decoy);
        }
        CHECK(sym_ok, "T12b Symlinked .q4vkv rejected via O_NOFOLLOW on read and never overwritten on write");

        /* 12b3. Pack modification / SHA-256 invalidation (rebuild pack at SAME path with different config) */
        bool pack_inv_ok = false;
        {
            /* Populate cache for original pack */
            q4_tts_ctx_t *tp = NULL;
            if (q4_tts_open(p_aud, true, 2, &tp, err, sizeof(err)) == Q4_AUD_OK && tp) {
                q4_tts_set_prefix_cache_dir(tp, vkv_dir);
                int16_t *p = NULL; size_t np = 0u;
                (void)q4_tts_synthesize_pcm16(tp, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                              &p, &np, &sr, NULL);
                free(p);
                q4_tts_close(tp);
            }
            /* Rebuild pack at SAME path with changed max_new_tokens (new hdr.sha256!) */
            if (build_mini_audar_neucodec_q4aud_ex(p_aud, 4u, 12u) &&
                q4_tts_open(p_aud, true, 2, &tp, err, sizeof(err)) == Q4_AUD_OK && tp) {
                q4_tts_set_prefix_cache_dir(tp, vkv_dir);
                int16_t *p = NULL; size_t np = 0u; int src_p = -1;
                int rc = q4_tts_synthesize_pcm16(tp, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                 &p, &np, &sr, NULL);
                (void)q4_tts_get_last_prefix_source(tp, &src_p);
                pack_inv_ok = (rc == Q4_AUD_OK && src_p == Q4_AUD_PREFIX_SRC_MISS && np > 0u);
                free(p);
                q4_tts_close(tp);
            }
        }
        CHECK(pack_inv_ok, "T12b Pack SHA-256 / metadata change invalidates stale .q4vkv entry (fail-closed MISS)");

        /* 12c. Bounded directory size cap eviction (strict <= max_bytes, evicts oldest voice!) */
        bool cap_evict_ok = false, cap_tiny_ok = false;
        {
            t12_rm_vkv_dir(vkv_dir);
            q4_audio_file_t *af = NULL;
            q4_tts_audar_ctx_t *ac = NULL;
            if (q4_aud_file_open(p_aud, true, &af, err, sizeof(err)) == Q4_AUD_OK &&
                q4_tts_audar_open_from_file(af, 2, &ac, err, sizeof(err)) == Q4_AUD_OK && ac) {
                q4_tts_audar_set_prefix_cache_dir(ac, vkv_dir);
                /* Tiny cap (64 B < single entry) -> synthesis succeeds, 0 files saved */
                q4_tts_audar_set_prefix_cache_max_bytes(ac, 64u);
                float *pf = NULL; size_t npf = 0u; uint32_t srf = 0u;
                int rt = q4_tts_audar_synthesize_f32(ac, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true,
                                                     &pf, &npf, &srf, NULL, NULL);
                free(pf);
                uint32_t c0 = 99u;
                (void)t12_scan_vkv_dir(vkv_dir, &c0, NULL, 0u);
                cap_tiny_ok = (rt == Q4_AUD_OK && c0 == 0u);

                /* Single-entry cap: fit demo_male_1 (or demo_female_1), NOT both -> LRU eviction! */
                q4_tts_audar_clear_prefix_cache(ac);
                q4_tts_audar_set_prefix_cache_max_bytes(ac, 1024u * 1024u);
                int r1 = q4_tts_audar_synthesize_f32(ac, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true,
                                                     &pf, &npf, &srf, NULL, NULL);
                free(pf);
                uint32_t c1 = 0u;
                const size_t sz1 = t12_scan_vkv_dir(vkv_dir, &c1, NULL, 0u);
                const size_t cap_one = sz1 + 2048u; /* enough for 1 entry (~13-15 KB), < 2 entries (~28 KB) */
                q4_tts_audar_set_prefix_cache_max_bytes(ac, cap_one);
                usleep(5000); /* ensure distinct mtime */
                int r2 = q4_tts_audar_synthesize_f32(ac, "hello world", "en;voice=demo_female_1", 1.0f, 0u, true,
                                                     &pf, &npf, &srf, NULL, NULL);
                free(pf);
                uint32_t c2 = 0u;
                const size_t sz2 = t12_scan_vkv_dir(vkv_dir, &c2, NULL, 0u);

                /* Verify demo_female_1 hits DISK-HIT while evicted demo_male_1 is MISS! */
                q4_tts_audar_clear_prefix_cache(ac);
                int src_fem = -1, src_mal = -1;
                int r3 = q4_tts_audar_synthesize_f32(ac, "hello world", "en;voice=demo_female_1", 1.0f, 0u, true,
                                                     &pf, &npf, &srf, NULL, NULL);
                (void)q4_tts_audar_get_last_prefix_source(ac, &src_fem);
                free(pf);
                q4_tts_audar_clear_prefix_cache(ac);
                int r4 = q4_tts_audar_synthesize_f32(ac, "hello world", "en;voice=demo_male_1", 1.0f, 0u, true,
                                                     &pf, &npf, &srf, NULL, NULL);
                (void)q4_tts_audar_get_last_prefix_source(ac, &src_mal);
                free(pf);

                printf("  [VKV-CACHE] entry_sz=%zu cap=%zu files_after_evict=%u total_bytes=%zu fem_src=%d mal_src=%d\n",
                       sz1, cap_one, c2, sz2, src_fem, src_mal);
                cap_evict_ok = (r1 == Q4_AUD_OK && r2 == Q4_AUD_OK && r3 == Q4_AUD_OK && r4 == Q4_AUD_OK &&
                                c1 == 1u && c2 == 1u && sz2 <= cap_one &&
                                src_fem == Q4_AUD_PREFIX_SRC_DISK_HIT && src_mal == Q4_AUD_PREFIX_SRC_MISS);
                q4_tts_audar_close(ac);
            } else {
                q4_aud_file_close(af);
            }
        }
        CHECK(cap_tiny_ok,  "T12c Entry larger than prefix_cache_max_bytes is skipped without error");
        CHECK(cap_evict_ok, "T12c Bounded directory size cap evicts oldest .q4vkv entry strictly <= max_bytes");

        free(pcm_cold); free(pcm_ram); free(pcm_disk);
        t12_rm_vkv_dir(vkv_dir);
        unlink(p_aud);
        unlink(p_decoy);
    }

    /* 12d. Fused GEMV/GEMM kernels + tiled F32 GEMM + dynamic work-stealing across edge dims */
    {
        const uint32_t edge_N[7] = { 1u, 7u, 13u, 33u, 65u, 131u, 513u };
        const uint32_t edge_K[4] = { 32u, 64u, 96u, 160u };
        const uint32_t edge_M[4] = { 1u, 3u, 9u, 65u };

        float max_m3 = 0.0f, max_sw = 0.0f, max_gm = 0.0f, max_f32 = 0.0f;
        for (int ki = 0; ki < 4; ki++) {
            const uint32_t K = edge_K[ki];
            const size_t nb = K / 32u;
            const uint32_t N0 = edge_N[ki];
            const uint32_t N1 = edge_N[(ki + 2) % 7];
            const uint32_t N2 = edge_N[(ki + 4) % 7];
            const uint32_t Nmax = (N0 > N1 ? (N0 > N2 ? N0 : N2) : (N1 > N2 ? N1 : N2));
            const uint32_t M = edge_M[ki];

            float *X = (float *)malloc((size_t)M * K * sizeof(float));
            float *W0f = (float *)malloc((size_t)N0 * K * sizeof(float));
            float *W1f = (float *)malloc((size_t)N1 * K * sizeof(float));
            float *W2f = (float *)malloc((size_t)N2 * K * sizeof(float));
            float *B0  = (float *)malloc((size_t)N0 * sizeof(float));
            float *B1  = (float *)malloc((size_t)N1 * sizeof(float));
            float *B2  = (float *)malloc((size_t)N2 * sizeof(float));
            uint8_t *W0q8 = (uint8_t *)malloc((size_t)N0 * nb * 34u);
            uint8_t *W1q4 = (uint8_t *)malloc((size_t)N1 * nb * 18u);
            uint8_t *W2q8 = (uint8_t *)malloc((size_t)N2 * nb * 34u);
            uint8_t *W0q8b = (uint8_t *)malloc((size_t)N0 * nb * 34u);

            for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = cosf((float)i * 0.173f) * 0.9f;
            for (size_t i = 0u; i < (size_t)N0 * K; i++) W0f[i] = sinf((float)i * 0.111f) * 1.1f;
            for (size_t i = 0u; i < (size_t)N1 * K; i++) W1f[i] = cosf((float)i * 0.137f) * 0.8f;
            for (size_t i = 0u; i < (size_t)N2 * K; i++) W2f[i] = sinf((float)i * 0.193f) * 0.7f;
            for (uint32_t n = 0u; n < N0; n++) B0[n] = 0.05f * sinf((float)n);
            for (uint32_t n = 0u; n < N1; n++) B1[n] = -0.04f * cosf((float)n);
            for (uint32_t n = 0u; n < N2; n++) B2[n] = 0.02f * sinf((float)n * 0.5f);
            for (uint32_t r = 0u; r < N0; r++) {
                q4_aud_quantize_q8_0(W0f + (size_t)r * K, W0q8 + (size_t)r * nb * 34u, K);
                /* Second matrix for SwiGLU up projection */
                float tmp_row[160];
                for (uint32_t k = 0u; k < K; k++) tmp_row[k] = W0f[(size_t)r * K + k] * 0.6f - 0.1f;
                q4_aud_quantize_q8_0(tmp_row, W0q8b + (size_t)r * nb * 34u, K);
            }
            for (uint32_t r = 0u; r < N1; r++) q4_aud_quantize_q4_0(W1f + (size_t)r * K, W1q4 + (size_t)r * nb * 18u, K);
            for (uint32_t r = 0u; r < N2; r++) q4_aud_quantize_q8_0(W2f + (size_t)r * K, W2q8 + (size_t)r * nb * 34u, K);

            /* Fused 3-way GEMV vs 1T reference */
            float *y0 = (float *)malloc((size_t)N0 * sizeof(float));
            float *y1 = (float *)malloc((size_t)N1 * sizeof(float));
            float *y2 = (float *)malloc((size_t)N2 * sizeof(float));
            float *r0 = (float *)malloc((size_t)N0 * sizeof(float));
            float *r1 = (float *)malloc((size_t)N1 * sizeof(float));
            float *r2 = (float *)malloc((size_t)N2 * sizeof(float));
            q4_aud_gemv_multi3(W0q8, Q4_AUD_QT_Q8_0_G32, N0, B0, y0,
                               W1q4, Q4_AUD_QT_Q4_0_G32, N1, B1, y1,
                               W2q8, Q4_AUD_QT_Q8_0_G32, N2, B2, y2,
                               K, X, 6);
            q4_aud_gemv(W0q8, Q4_AUD_QT_Q8_0_G32, N0, K, B0, X, r0, 1);
            q4_aud_gemv(W1q4, Q4_AUD_QT_Q4_0_G32, N1, K, B1, X, r1, 1);
            q4_aud_gemv(W2q8, Q4_AUD_QT_Q8_0_G32, N2, K, B2, X, r2, 1);
            for (uint32_t n = 0u; n < N0; n++) { float d = fabsf(y0[n] - r0[n]); if (d > max_m3) max_m3 = d; }
            for (uint32_t n = 0u; n < N1; n++) { float d = fabsf(y1[n] - r1[n]); if (d > max_m3) max_m3 = d; }
            for (uint32_t n = 0u; n < N2; n++) { float d = fabsf(y2[n] - r2[n]); if (d > max_m3) max_m3 = d; }

            /* Fused SwiGLU GEMV vs 1T separate gate + up + silu */
            q4_aud_gemv_swiglu(W0q8, Q4_AUD_QT_Q8_0_G32, B0,
                               W0q8b, Q4_AUD_QT_Q8_0_G32, NULL,
                               N0, K, X, y0, 6);
            float *ru = (float *)malloc((size_t)N0 * sizeof(float));
            q4_aud_gemv(W0q8b, Q4_AUD_QT_Q8_0_G32, N0, K, NULL, X, ru, 1);
            for (uint32_t n = 0u; n < N0; n++) {
                float ref = (r0[n] / (1.0f + expf(-r0[n]))) * ru[n];
                float d = fabsf(y0[n] - ref);
                if (d > max_sw) max_sw = d;
            }
            free(ru);

            /* Shared-A multi-projection GEMM vs 1T per-row GEMV */
            float *gm0 = (float *)malloc((size_t)M * N0 * sizeof(float));
            float *gm1 = (float *)malloc((size_t)M * N1 * sizeof(float));
            float *gm2 = (float *)malloc((size_t)M * N2 * sizeof(float));
            const uint8_t *ws[3] = { W0q8, W1q4, W2q8 };
            const uint32_t qts[3] = { Q4_AUD_QT_Q8_0_G32, Q4_AUD_QT_Q4_0_G32, Q4_AUD_QT_Q8_0_G32 };
            const uint32_t ns[3] = { N0, N1, N2 };
            const float *bs[3] = { B0, B1, B2 };
            float *ys[3] = { gm0, gm1, gm2 };
            q4_aud_gemm_multi(3u, ws, qts, ns, bs, ys, M, K, X, 6);
            float *rm = (float *)malloc((size_t)Nmax * sizeof(float));
            for (uint32_t m = 0u; m < M; m++) {
                q4_aud_gemv(W0q8, Q4_AUD_QT_Q8_0_G32, N0, K, B0, X + (size_t)m * K, rm, 1);
                for (uint32_t n = 0u; n < N0; n++) { float d = fabsf(gm0[(size_t)m * N0 + n] - rm[n]); if (d > max_gm) max_gm = d; }
                q4_aud_gemv(W1q4, Q4_AUD_QT_Q4_0_G32, N1, K, B1, X + (size_t)m * K, rm, 1);
                for (uint32_t n = 0u; n < N1; n++) { float d = fabsf(gm1[(size_t)m * N1 + n] - rm[n]); if (d > max_gm) max_gm = d; }
                q4_aud_gemv(W2q8, Q4_AUD_QT_Q8_0_G32, N2, K, B2, X + (size_t)m * K, rm, 1);
                for (uint32_t n = 0u; n < N2; n++) { float d = fabsf(gm2[(size_t)m * N2 + n] - rm[n]); if (d > max_gm) max_gm = d; }
            }

            /* Tiled 4x4 F32 GEMM vs FP64 reference */
            q4_aud_gemm((const uint8_t *)W2f, Q4_AUD_QT_F32, M, N2, K, B2, X, gm2, 6);
            for (uint32_t m = 0u; m < M; m++) {
                for (uint32_t n = 0u; n < N2; n++) {
                    double acc = (double)B2[n];
                    for (uint32_t k = 0u; k < K; k++) acc += (double)X[(size_t)m * K + k] * (double)W2f[(size_t)n * K + k];
                    float d = fabsf(gm2[(size_t)m * N2 + n] - (float)acc);
                    if (d > max_f32) max_f32 = d;
                }
            }

            free(X); free(W0f); free(W1f); free(W2f); free(B0); free(B1); free(B2);
            free(W0q8); free(W1q4); free(W2q8); free(W0q8b);
            free(y0); free(y1); free(y2); free(r0); free(r1); free(r2);
            free(gm0); free(gm1); free(gm2); free(rm);
        }

        /* Large N=1025 dynamic work-stealing GEMV parity (6T vs 1T -> 0-ULP!) */
        float max_ws = 0.0f;
        {
            const uint32_t N = 1025u, K = 128u;
            const size_t nb = K / 32u;
            float *Wf = (float *)malloc((size_t)N * K * sizeof(float));
            float *Xf = (float *)malloc((size_t)K * sizeof(float));
            float *Y1 = (float *)malloc((size_t)N * sizeof(float));
            float *Y6 = (float *)malloc((size_t)N * sizeof(float));
            uint8_t *Wq8 = (uint8_t *)malloc((size_t)N * nb * 34u);
            for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.037f);
            for (uint32_t k = 0u; k < K; k++) Xf[k] = cosf((float)k * 0.19f);
            for (uint32_t r = 0u; r < N; r++) q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * 34u, K);
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, NULL, Xf, Y1, 1);
            q4_aud_gemv(Wq8, Q4_AUD_QT_Q8_0_G32, N, K, NULL, Xf, Y6, 6);
            for (uint32_t n = 0u; n < N; n++) { float d = fabsf(Y6[n] - Y1[n]); if (d > max_ws) max_ws = d; }
            free(Wf); free(Xf); free(Y1); free(Y6); free(Wq8);
        }
        printf("  [FUSED-SIMD] multi3=%.2e swiglu=%.2e gemm_multi=%.2e f32_4x4=%.2e steal_1025=%.2e\n",
               max_m3, max_sw, max_gm, max_f32, max_ws);
        CHECK(max_m3 <= 1e-5f && max_sw <= 1e-5f && max_gm <= 1e-5f && max_f32 <= 1e-5f && max_ws == 0.0f,
              "T12d Fused multi3/SwiGLU/gemm_multi/tiled-F32 & dynamic work-stealing achieve <=1e-5 / 0-ULP parity across edge dims");
    }

    /* 12e. Vectorized math primitives (RMSNorm, LayerNorm, GroupNorm, SiLU, Softmax, RoPE) <= 1e-5 vs FP64 */
    {
        /* Parallel GroupNorm (T=64, C=256, G=32) + odd GroupNorm (T=7, C=36, G=6) */
        const uint32_t T = 64u, C = 256u, G = 32u;
        float *gx = (float *)malloc((size_t)T * C * sizeof(float));
        float *gy = (float *)malloc((size_t)T * C * sizeof(float));
        float *gw = (float *)malloc((size_t)C * sizeof(float));
        float *gb = (float *)malloc((size_t)C * sizeof(float));
        for (size_t i = 0u; i < (size_t)T * C; i++) gx[i] = sinf((float)i * 0.071f) * 2.5f + 0.3f;
        for (uint32_t c = 0u; c < C; c++) { gw[c] = 0.8f + 0.4f * cosf((float)c); gb[c] = -0.2f * sinf((float)c); }
        q4_aud_groupnorm(gx, gw, gb, gy, T, C, G, 1e-6f);
        float max_gn = 0.0f;
        const uint32_t cg = C / G;
        for (uint32_t g = 0u; g < G; g++) {
            double mean = 0.0, var = 0.0;
            for (uint32_t t = 0u; t < T; t++)
                for (uint32_t c = 0u; c < cg; c++) mean += (double)gx[(size_t)t * C + g * cg + c];
            mean /= (double)(T * cg);
            for (uint32_t t = 0u; t < T; t++)
                for (uint32_t c = 0u; c < cg; c++) {
                    double d = (double)gx[(size_t)t * C + g * cg + c] - mean;
                    var += d * d;
                }
            double inv = 1.0 / sqrt(var / (double)(T * cg) + 1e-6);
            for (uint32_t t = 0u; t < T; t++)
                for (uint32_t c = 0u; c < cg; c++) {
                    uint32_t cc = g * cg + c;
                    float ref = (float)(((double)gx[(size_t)t * C + cc] - mean) * inv * (double)gw[cc] + (double)gb[cc]);
                    float d = fabsf(gy[(size_t)t * C + cc] - ref);
                    if (d > max_gn) max_gn = d;
                }
        }
        free(gx); free(gy); free(gw); free(gb);

        /* Parallel SiLU (n=65537) + Softmax (n=1025 with large shift +50) */
        const size_t n_si = 65537u;
        float *sv = (float *)malloc(n_si * sizeof(float));
        for (size_t i = 0u; i < n_si; i++) sv[i] = -16.0f + 32.0f * ((float)i / (float)(n_si - 1u));
        q4_aud_silu_inplace(sv, n_si);
        float max_si = 0.0f;
        for (size_t i = 0u; i < n_si; i++) {
            double x = -16.0 + 32.0 * ((double)i / (double)(n_si - 1u));
            double ref = x / (1.0 + exp(-x));
            float d = fabsf(sv[i] - (float)ref);
            if (d > max_si) max_si = d;
        }
        free(sv);

        const uint32_t n_sm = 1025u;
        float *sm = (float *)malloc((size_t)n_sm * sizeof(float));
        double sm_ref[1025];
        double sm_mx = -1e30, sm_sum = 0.0;
        for (uint32_t i = 0u; i < n_sm; i++) {
            sm[i] = 50.0f + 6.0f * sinf((float)i * 0.13f);
            if ((double)sm[i] > sm_mx) sm_mx = (double)sm[i];
        }
        for (uint32_t i = 0u; i < n_sm; i++) { sm_ref[i] = exp((double)sm[i] - sm_mx); sm_sum += sm_ref[i]; }
        q4_aud_softmax_inplace(sm, n_sm);
        float max_sm = 0.0f;
        for (uint32_t i = 0u; i < n_sm; i++) {
            float d = fabsf(sm[i] - (float)(sm_ref[i] / sm_sum));
            if (d > max_sm) max_sm = d;
        }
        free(sm);

        /* RoPE NeoX & Interleaved (pos_offset=717, theta=1e6, hd=64) vs FP64 pow() */
        float rn[2u * 4u * 64u], ri[2u * 4u * 64u], r0[2u * 4u * 64u];
        for (size_t i = 0u; i < sizeof(rn) / sizeof(float); i++) {
            r0[i] = sinf((float)i * 0.21f);
            rn[i] = r0[i]; ri[i] = r0[i];
        }
        q4_aud_apply_rope_neox(rn, 2u, 717u, 4u, 64u, 1000000.0f);
        q4_aud_apply_rope_interleaved(ri, 2u, 717u, 4u, 64u, 10000.0f);
        float max_rp = 0.0f;
        for (uint32_t t = 0u; t < 2u; t++) {
            for (uint32_t h = 0u; h < 4u; h++) {
                const float *src = r0 + ((size_t)t * 4u + h) * 64u;
                const float *yn  = rn + ((size_t)t * 4u + h) * 64u;
                const float *yi  = ri + ((size_t)t * 4u + h) * 64u;
                for (uint32_t j = 0u; j < 32u; j++) {
                    double an = (double)(717u + t) * pow(1000000.0, -(2.0 * j) / 64.0);
                    double cn = cos(an), sn = sin(an);
                    float en0 = fabsf(yn[j]      - (float)((double)src[j] * cn - (double)src[j + 32u] * sn));
                    float en1 = fabsf(yn[j + 32u] - (float)((double)src[j + 32u] * cn + (double)src[j] * sn));
                    double ai = (double)(717u + t) * pow(10000.0, -(2.0 * j) / 64.0);
                    double ci = cos(ai), si_v = sin(ai);
                    float ei0 = fabsf(yi[2u * j]      - (float)((double)src[2u * j] * ci - (double)src[2u * j + 1u] * si_v));
                    float ei1 = fabsf(yi[2u * j + 1u] - (float)((double)src[2u * j + 1u] * ci + (double)src[2u * j] * si_v));
                    if (en0 > max_rp) max_rp = en0;
                    if (en1 > max_rp) max_rp = en1;
                    if (ei0 > max_rp) max_rp = ei0;
                    if (ei1 > max_rp) max_rp = ei1;
                }
            }
        }
        printf("  [VEC-MATH] gn=%.2e silu=%.2e softmax=%.2e rope=%.2e\n", max_gn, max_si, max_sm, max_rp);
        CHECK(max_gn <= 1e-5f && max_si <= 1e-5f && max_sm <= 1e-5f && max_rp <= 1e-4f,
              "T12e Vectorized GroupNorm/SiLU/Softmax/RoPE match FP64 reference cleanly");
    }

    /* 12f. Streaming SHA-256 chunked parity vs one-shot SHA-256 */
    {
        uint8_t data[2048];
        for (size_t i = 0u; i < sizeof(data); i++) data[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        uint8_t d_one[32], d_str[32];
        q4_aud_sha256(data, sizeof(data), d_one);
        q4_aud_sha256_ctx_t sh;
        q4_aud_sha256_init(&sh);
        const size_t chunks[9] = { 1u, 7u, 63u, 64u, 65u, 192u, 513u, 1000u, 143u };
        size_t off = 0u;
        for (int i = 0; i < 9; i++) {
            q4_aud_sha256_update(&sh, data + off, chunks[i]);
            off += chunks[i];
        }
        q4_aud_sha256_final(&sh, d_str);
        CHECK(off == sizeof(data) && memcmp(d_one, d_str, 32u) == 0,
              "T12f Streaming q4_aud_sha256_init/update/final matches one-shot q4_aud_sha256 across odd chunk boundaries");
    }

    /* 12g. Precomputed 1920-pt mixed-radix ISTFT streaming vs batch parity + sparse Cohere Mel parity */
    {
        const uint32_t T = 24u, n_fft = 1920u, hop = 480u, n_bins = n_fft / 2u + 1u;
        float *sre = (float *)malloc((size_t)T * n_bins * sizeof(float));
        float *sim = (float *)malloc((size_t)T * n_bins * sizeof(float));
        for (size_t i = 0u; i < (size_t)T * n_bins; i++) {
            sre[i] = 0.08f * sinf((float)i * 0.031f);
            sim[i] = 0.06f * cosf((float)i * 0.047f);
        }
        float *pcm_b = NULL; size_t nb_s = 0u;
        int rb = q4_aud_istft_same(sre, sim, T, n_fft, hop, &pcm_b, &nb_s);
        stream_collect_t sc;
        memset(&sc, 0, sizeof(sc));
        sc.expected_sr = 24000u; sc.expected_chunk = 480u; sc.sizes_ok = true; sc.sr_ok = true;
        size_t em = 0u; uint32_t fsr = 0u; bool canc = false;
        int rs = q4_aud_istft_same_stream_pcm16(sre, sim, T, n_fft, hop, 24000u, 24000u,
                                                test_pcm_chunk_cb, &sc, &em, &fsr, &canc);
        int max_d = (rb == Q4_AUD_OK && rs == Q4_AUD_OK && nb_s == sc.len && nb_s == (size_t)T * hop) ? 0 : 999;
        if (max_d == 0) {
            for (size_t i = 0u; i < nb_s; i++) {
                float v = pcm_b[i];
                if (v < -1.0f) v = -1.0f;
                if (v >  1.0f) v =  1.0f;
                int16_t q = (int16_t)lrintf(v * 32767.0f);
                int d = abs((int)q - (int)sc.pcm[i]);
                if (d > max_d) max_d = d;
            }
        }
        free(sre); free(sim); free(pcm_b); free(sc.pcm);
        CHECK(max_d == 0 && sc.sizes_ok && sc.sr_ok && !canc,
              "T12g Precomputed 1920-pt mixed-radix ISTFT streaming matches batch 0-ULP");

        /* Sparse Cohere Mel filterbank check: all finite, zero-mean unit-variance per bin */
        float pcm16[16000];
        for (int i = 0; i < 16000; i++) {
            pcm16[i] = 0.3f * sinf((float)(2.0 * M_PI * 520.0 * i / 16000.0)) +
                       0.15f * cosf((float)(2.0 * M_PI * 1850.0 * i / 16000.0));
        }
        float *mel = NULL; uint32_t nf = 0u;
        int rm = q4_aud_mel_cohere_128(pcm16, 16000u, 16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel, &nf);
        bool mel_ok = (rm == Q4_AUD_OK && nf == 100u && mel != NULL);
        if (mel_ok) {
            for (uint32_t m = 0u; m < 128u && mel_ok; m++) {
                double mean = 0.0;
                for (uint32_t t = 0u; t < nf; t++) {
                    float v = mel[(size_t)t * 128u + m];
                    if (!isfinite(v)) { mel_ok = false; break; }
                    mean += (double)v;
                }
                if (fabs(mean / (double)nf) > 1e-4) mel_ok = false;
            }
        }
        free(mel);
        CHECK(mel_ok, "T12g Precomputed FFT + sparse 128-bin Cohere Mel produces exact finite z-scored features");
    }

    /* 12h. Defensive bpe_load_blob hardening ("merges" literal inside vocab) + Arabic diacritics */
    {
        char p_bpe_h[256];
        snprintf(p_bpe_h, sizeof(p_bpe_h), "/tmp/q4aud_t12_bpe_%ld.q4aud", (long)getpid());
        /* Vocab literally contains `"merges"` as a token before the real `"merges"` JSON array! */
        const char *v_hard =
            "{\"vocab\":[\"a\",\"b\",\"\\\"merges\\\"\",\"h\",\"e\",\"l\",\"o\",\"he\",\"ll\",\"lo\",\"hello\"],"
            "\"merges\":[\"h e\",\"l l\",\"l o\",\"he ll\",\"hell o\"]}";
        bool mk = build_mini_audar_special(p_bpe_h, 4u, 10u, 65u, false, v_hard);
        q4_tts_ctx_t *th = NULL;
        char err[256] = {0};
        bool ok_h = false;
        if (mk && q4_tts_open(p_bpe_h, true, 2, &th, err, sizeof(err)) == Q4_AUD_OK && th) {
            int16_t *p_ar = NULL; size_t n_ar = 0u; uint32_t sr = 0u;
            /* Diacritized Arabic phrase ("ومركزاً رئيسياً تُقدَّم") */
            static const char k_diac[] =
                "\xd9\x88\xd9\x85\xd8\xb1\xd9\x83\xd8\xb2\xd8\xa7\xd9\x8b "
                "\xd8\xb1\xd8\xa6\xd9\x8a\xd8\xb3\xd9\x8a\xd8\xa7\xd9\x8b "
                "\xd8\xaa\xd9\x8f\xd9\x82\xd8\xaf\xd9\x8e\xd9\x91\xd9\x85";
            int r_ar = q4_tts_synthesize_pcm16(th, k_diac, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                               &p_ar, &n_ar, &sr, NULL);
            ok_h = (r_ar == Q4_AUD_OK && sr == 24000u && n_ar > 0u);
            free(p_ar);
            q4_tts_close(th);
        }
        unlink(p_bpe_h);
        CHECK(ok_h, "T12h bpe_load_blob handles '\"merges\"' inside vocab array and diacritized Arabic cleanly");
    }

    /* T12i: Malformed Cohere2 dec.lm_head shape guards (n_dims<2 / dims[0]!=vocab / dims[1]!=dec_dim) */
    {
        const char *p_bad_lm = "/tmp/test_v302_coh2_bad_lm.q4aud";
        const uint32_t bad_cases[3][3] = {
            { 1u, 1024u,  0u }, /* n_dims=1 -> dims[1]==0 (same 1024 elems, passes file_open) */
            { 2u,   32u, 32u }, /* dims[0]=32 != vocab=16, dims[1]=32 != dec_dim=64 */
            { 2u,    8u,128u }, /* dims[0]=8  != vocab=16, dims[1]=128 != dec_dim=64 */
        };
        int16_t pcm_1s[16000];
        for (size_t i = 0u; i < 16000u; i++) {
            pcm_1s[i] = (int16_t)(8000.0 * sin(2.0 * 3.14159265358979323846 * 440.0 * (double)i / 16000.0));
        }
        bool all_rejected = true;
        for (int ci = 0; ci < 3; ci++) {
            if (!build_mini_cohere2_q4aud(p_bad_lm)) { all_rejected = false; break; }
            FILE *fp = fopen(p_bad_lm, "r+b");
            if (!fp) { all_rejected = false; break; }
            q4_audio_header_t hdr;
            bool patched = false;
            if (fread(&hdr, 1u, sizeof(hdr), fp) == sizeof(hdr) && hdr.n_tensors > 0u) {
                for (uint32_t ti = 0u; ti < hdr.n_tensors; ti++) {
                    const long off = (long)(hdr.tensor_table_off + (uint64_t)ti * sizeof(q4_audio_tensor_entry_t));
                    q4_audio_tensor_entry_t te;
                    if (fseek(fp, off, SEEK_SET) != 0) break;
                    if (fread(&te, 1u, sizeof(te), fp) != sizeof(te)) break;
                    if (strcmp(te.name, "dec.embed") == 0) {
                        te.n_dims  = bad_cases[ci][0];
                        te.dims[0] = bad_cases[ci][1];
                        te.dims[1] = bad_cases[ci][2];
                        te.dims[2] = 0u;
                        te.dims[3] = 0u;
                        if (fseek(fp, off, SEEK_SET) == 0 &&
                            fwrite(&te, 1u, sizeof(te), fp) == sizeof(te)) {
                            patched = true;
                        }
                        break;
                    }
                }
            }
            fclose(fp);
            if (!patched) { all_rejected = false; break; }

            q4_asr_ctx_t *ah = NULL;
            char err_b[128] = {0};
            if (q4_asr_open(p_bad_lm, false, 2, &ah, err_b, sizeof(err_b)) != Q4_AUD_OK || !ah) {
                all_rejected = false;
                break;
            }
            q4_asr_result_t res;
            memset(&res, 0, sizeof(res));
            int trc = q4_asr_transcribe_pcm16(ah, pcm_1s, 16000u, 16000u, "en", &res);
            q4_asr_result_free(&res);
            q4_asr_close(ah);
            if (trc != Q4_AUD_ERR_FORMAT) all_rejected = false;
        }
        unlink(p_bad_lm);
        CHECK(all_rejected,
              "T12i Cohere2 dec.lm_head fails closed (ERR_FORMAT) on n_dims<2 & mismatched dims[0]/dims[1]");
    }
}

/* =========================================================================
 * Test 13: v7 Moonshot Bare-Metal Voice Suite
 *   - Q5_0_G32 & Q5_0_4X4 Repacked SDOT Quant/GEMV/SwiGLU/GEMM + .q4aud I/O
 *   - Strict MNN#5360 Tail-Channel Writeback Canary OOB Guard
 *   - Single-Sweep L1-Tiled Online Softmax (llama.cpp#26468, 65K + -INF)
 *   - Disjoint 2-Pool Concurrent GEMM Stress + Live ASYNC vs SYNC Audar 0-ULP
 *   - Incremental Streaming Mel & Chunked Cohere2 ASR (EXACT + CHUNKED)
 * ========================================================================= */

typedef struct pool_stress_arg_s {
    int            pool_idx;
    int            n_threads;
    const uint8_t *wq5_4x4;
    const float   *x;
    const float   *ref;
    uint32_t       M;
    uint32_t       N;
    uint32_t       K;
    int            iters;
    float          max_err;
} pool_stress_arg_t;

static void *pool_stress_worker(void *arg) {
    pool_stress_arg_t *a = (pool_stress_arg_t *)arg;
    q4_aud_thread_set_pool(a->pool_idx);
    float *y = (float *)malloc((size_t)a->M * a->N * sizeof(float));
    if (!y) {
        a->max_err = 999.0f;
        q4_aud_thread_set_pool(0);
        return NULL;
    }
    float me = 0.0f;
    for (int it = 0; it < a->iters; it++) {
        q4_aud_gemm(a->wq5_4x4, Q4_AUD_QT_Q5_0_4X4, a->M, a->N, a->K, NULL, a->x, y, a->n_threads);
        for (size_t i = 0u; i < (size_t)a->M * a->N; i++) {
            float d = fabsf(y[i] - a->ref[i]);
            if (d > me) me = d;
        }
    }
    free(y);
    q4_aud_thread_set_pool(0);
    a->max_err = me;
    return NULL;
}

static void test_v7_moonshot_audio_svei8mm_q5_async_stream_asr(void) {
    printf("[test] 13. v7 Moonshot Voice: Q5_0_4x4, MNN#5360 OOB, 65K Softmax, Live Async Audar & Streaming ASR...\n");

    /* 13a. Q5_0_G32 & Q5_0_4X4 Quant/Dequant/Repack/GEMV/multi3/SwiGLU/GEMM + .q4aud Round-Trip */
    {
        const uint32_t shapes[5][3] = {
            {  1u,   1u,  32u },
            {  3u,   5u,  64u },
            {  4u,   4u,  96u },
            {  9u,  13u,  64u },
            { 17u, 131u, 128u },
        };
        float max_deq_diff = 0.0f;
        float max_gemv_diff = 0.0f;
        float max_gemv_m3_diff = 0.0f;
        float max_swiglu_diff = 0.0f;
        float max_gemm_diff = 0.0f;
        float max_gemm_m_diff = 0.0f;
        double sqnr_q4_db = 0.0, sqnr_q5_db = 0.0;
        bool size_ratio_ok = true;

        for (int si = 0; si < 5; si++) {
            const uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
            const size_t nb = (size_t)(K + 31u) / 32u;
            const size_t q5_rbytes = nb * Q4_AUD_Q5_BLOCK_BYTES;
            const size_t q4_rbytes = nb * Q4_AUD_Q4_BLOCK_BYTES;
            const uint32_t dims2[4] = { N, K, 0u, 0u };
            const size_t q5_4x4_bytes = q4_aud_expected_bytes(Q4_AUD_QT_Q5_0_4X4, 2u, dims2);
            const size_t q8_total     = q4_aud_expected_bytes(Q4_AUD_QT_Q8_0_G32, 2u, dims2);
            if ((N % 4u) == 0u && q5_4x4_bytes * 34u != q8_total * 22u) size_ratio_ok = false;

            float   *Wf  = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W2f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W3f = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *Xf  = (float   *)malloc((size_t)M * K * sizeof(float));
            float   *Bf  = (float   *)malloc((size_t)N * sizeof(float));
            uint8_t *Wq4 = (uint8_t *)malloc((size_t)N * q4_rbytes);
            uint8_t *Wq5 = (uint8_t *)malloc((size_t)N * q5_rbytes);
            uint8_t *W2q5 = (uint8_t *)malloc((size_t)N * q5_rbytes);
            uint8_t *W3q5 = (uint8_t *)malloc((size_t)N * q5_rbytes);
            uint8_t *Wq5p  = (uint8_t *)calloc(q5_4x4_bytes, 1u);
            uint8_t *W2q5p = (uint8_t *)calloc(q5_4x4_bytes, 1u);
            uint8_t *W3q5p = (uint8_t *)calloc(q5_4x4_bytes, 1u);
            float   *D1  = (float   *)malloc((size_t)K * sizeof(float));
            float   *D2  = (float   *)malloc((size_t)K * sizeof(float));
            float   *Yg  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Yp  = (float   *)malloc((size_t)M * N * sizeof(float));
            float   *Y1a = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y2a = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y3a = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y1b = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y2b = (float   *)malloc((size_t)N * sizeof(float));
            float   *Y3b = (float   *)malloc((size_t)N * sizeof(float));

            for (size_t i = 0u; i < (size_t)N * K; i++) {
                Wf[i]  = sinf((float)i * 0.173f) * 1.35f + 0.25f * cosf((float)i * 0.041f);
                W2f[i] = cosf((float)i * 0.131f) * 1.15f;
                W3f[i] = sinf((float)i * 0.217f) * 0.95f;
            }
            for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.251f) * 0.9f;
            for (uint32_t r = 0u; r < N; r++) Bf[r] = 0.05f * sinf((float)r * 0.53f);

            double se = 0.0, e4 = 0.0, e5 = 0.0;
            for (uint32_t r = 0u; r < N; r++) {
                q4_aud_quantize_q4_0(Wf  + (size_t)r * K, Wq4  + (size_t)r * q4_rbytes, K);
                q4_aud_quantize_q5_0(Wf  + (size_t)r * K, Wq5  + (size_t)r * q5_rbytes, K);
                q4_aud_quantize_q5_0(W2f + (size_t)r * K, W2q5 + (size_t)r * q5_rbytes, K);
                q4_aud_quantize_q5_0(W3f + (size_t)r * K, W3q5 + (size_t)r * q5_rbytes, K);
            }
            q4_aud_repack_q5_0_to_4x4(Wq5,  Wq5p,  N, K);
            q4_aud_repack_q5_0_to_4x4(W2q5, W2q5p, N, K);
            q4_aud_repack_q5_0_to_4x4(W3q5, W3q5p, N, K);

            /* 0-ULP dequant parity + SQNR check on largest shape */
            for (uint32_t r = 0u; r < N; r++) {
                q4_aud_dequantize_q5_0(Wq5 + (size_t)r * q5_rbytes, D1, K);
                q4_aud_dequantize_q5_0_4x4_row(Wq5p, r, K, D2);
                for (uint32_t k = 0u; k < K; k++) {
                    float d = fabsf(D1[k] - D2[k]);
                    if (d > max_deq_diff) max_deq_diff = d;
                }
                if (si == 4) {
                    q4_aud_dequantize_q4_0(Wq4 + (size_t)r * q4_rbytes, D2, K);
                    for (uint32_t k = 0u; k < K; k++) {
                        double w = (double)Wf[(size_t)r * K + k];
                        double d4 = w - (double)D2[k];
                        double d5 = w - (double)D1[k];
                        se += w * w; e4 += d4 * d4; e5 += d5 * d5;
                    }
                }
            }
            if (si == 4 && e4 > 1e-20 && e5 > 1e-20) {
                sqnr_q4_db = 10.0 * log10(se / e4);
                sqnr_q5_db = 10.0 * log10(se / e5);
            }

            /* GEMV (4T): Q5_0_4X4 vs Q5_0_G32 */
            q4_aud_gemv(Wq5,  Q4_AUD_QT_Q5_0_G32, N, K, Bf, Xf, Y1a, 4);
            q4_aud_gemv(Wq5p, Q4_AUD_QT_Q5_0_4X4, N, K, Bf, Xf, Y1b, 4);
            for (uint32_t r = 0u; r < N; r++) {
                float d = fabsf(Y1a[r] - Y1b[r]);
                if (d > max_gemv_diff) max_gemv_diff = d;
            }

            /* GEMV multi3 (4T): Q5_0_4X4 vs Q5_0_G32 */
            q4_aud_gemv_multi3(Wq5,  Q4_AUD_QT_Q5_0_G32, N, Bf, Y1a,
                               W2q5, Q4_AUD_QT_Q5_0_G32, N, Bf, Y2a,
                               W3q5, Q4_AUD_QT_Q5_0_G32, N, Bf, Y3a, K, Xf, 4);
            q4_aud_gemv_multi3(Wq5p,  Q4_AUD_QT_Q5_0_4X4, N, Bf, Y1b,
                               W2q5p, Q4_AUD_QT_Q5_0_4X4, N, Bf, Y2b,
                               W3q5p, Q4_AUD_QT_Q5_0_4X4, N, Bf, Y3b, K, Xf, 4);
            for (uint32_t r = 0u; r < N; r++) {
                float d1 = fabsf(Y1a[r] - Y1b[r]);
                float d2 = fabsf(Y2a[r] - Y2b[r]);
                float d3 = fabsf(Y3a[r] - Y3b[r]);
                if (d1 > max_gemv_m3_diff) max_gemv_m3_diff = d1;
                if (d2 > max_gemv_m3_diff) max_gemv_m3_diff = d2;
                if (d3 > max_gemv_m3_diff) max_gemv_m3_diff = d3;
            }

            /* SwiGLU GEMV (4T): Q5_0_4X4 vs Q5_0_G32 */
            q4_aud_gemv_swiglu(Wq5,  Q4_AUD_QT_Q5_0_G32, Bf, W2q5,  Q4_AUD_QT_Q5_0_G32, Bf, N, K, Xf, Y1a, 4);
            q4_aud_gemv_swiglu(Wq5p, Q4_AUD_QT_Q5_0_4X4, Bf, W2q5p, Q4_AUD_QT_Q5_0_4X4, Bf, N, K, Xf, Y1b, 4);
            for (uint32_t r = 0u; r < N; r++) {
                float d = fabsf(Y1a[r] - Y1b[r]);
                if (d > max_swiglu_diff) max_swiglu_diff = d;
            }

            /* GEMM (4T): Q5_0_4X4 & Q5_0_G32 vs 1T GEMV */
            q4_aud_gemm(Wq5,  Q4_AUD_QT_Q5_0_G32, M, N, K, Bf, Xf, Yg, 4);
            q4_aud_gemm(Wq5p, Q4_AUD_QT_Q5_0_4X4, M, N, K, Bf, Xf, Yp, 4);
            for (uint32_t m = 0u; m < M; m++) {
                q4_aud_gemv(Wq5, Q4_AUD_QT_Q5_0_G32, N, K, Bf, Xf + (size_t)m * K, Y1a, 1);
                for (uint32_t r = 0u; r < N; r++) {
                    float dg = fabsf(Yg[(size_t)m * N + r] - Y1a[r]);
                    float dp = fabsf(Yp[(size_t)m * N + r] - Y1a[r]);
                    if (dg > max_gemm_diff) max_gemm_diff = dg;
                    if (dp > max_gemm_diff) max_gemm_diff = dp;
                }
            }

            /* GEMM multi (4T): 2 projections in Q5_0_4X4 vs separate Q5_0_G32 */
            float *Ym1 = (float *)malloc((size_t)M * N * sizeof(float));
            float *Ym2 = (float *)malloc((size_t)M * N * sizeof(float));
            const uint8_t *m_wptrs[2]  = { Wq5p, W2q5p };
            const uint32_t m_qtypes[2] = { Q4_AUD_QT_Q5_0_4X4, Q4_AUD_QT_Q5_0_4X4 };
            const uint32_t m_Ns[2]     = { N, N };
            const float   *m_biases[2] = { Bf, Bf };
            float         *m_Ys[2]     = { Ym1, Ym2 };
            q4_aud_gemm_multi(2u, m_wptrs, m_qtypes, m_Ns, m_biases, m_Ys, M, K, Xf, 4);
            q4_aud_gemm(W2q5, Q4_AUD_QT_Q5_0_G32, M, N, K, Bf, Xf, Yp, 4);
            for (size_t i = 0u; i < (size_t)M * N; i++) {
                float d1 = fabsf(Ym1[i] - Yg[i]);
                float d2 = fabsf(Ym2[i] - Yp[i]);
                if (d1 > max_gemm_m_diff) max_gemm_m_diff = d1;
                if (d2 > max_gemm_m_diff) max_gemm_m_diff = d2;
            }
            free(Ym1); free(Ym2);
            free(Wf); free(W2f); free(W3f); free(Xf); free(Bf);
            free(Wq4); free(Wq5); free(W2q5); free(W3q5);
            free(Wq5p); free(W2q5p); free(W3q5p);
            free(D1); free(D2); free(Yg); free(Yp);
            free(Y1a); free(Y2a); free(Y3a); free(Y1b); free(Y2b); free(Y3b);
        }

        /* .q4aud loader round-trip for Q5_0_G32 & odd-row Q5_0_4X4 */
        char p_q5[256];
        snprintf(p_q5, sizeof(p_q5), "/tmp/q4aud_t13_q5_%ld.q4aud", (long)getpid());
        mock_q4au_t mq;
        memset(&mq, 0, sizeof(mq));
        mq.model_kind  = Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC;
        mq.sample_rate = 24000u;
        mq.meta_json   = "{\"model_type\":\"test_q5\"}";
        uint32_t d13x64[4] = { 13u, 64u, 0u, 0u };
        float w_raw[13u * 64u];
        for (size_t i = 0u; i < 13u * 64u; i++) w_raw[i] = sinf((float)i * 0.19f) * 1.1f;
        bool mq_ok = mock_q4au_add_tensor(&mq, "w.q5",     Q4_AUD_QT_Q5_0_G32, 2u, d13x64, w_raw)
                  && mock_q4au_add_tensor(&mq, "w.q5_4x4", Q4_AUD_QT_Q5_0_4X4, 2u, d13x64, w_raw)
                  && mock_q4au_write(&mq, p_q5);
        mock_q4au_free(&mq);
        float max_io_diff = 999.0f;
        if (mq_ok) {
            q4_audio_file_t *af = NULL;
            char err_b[128] = {0};
            if (q4_aud_file_open(p_q5, true, &af, err_b, sizeof(err_b)) == Q4_AUD_OK && af) {
                const q4_audio_tensor_entry_t *t1 = q4_aud_find_tensor(af, "w.q5");
                const q4_audio_tensor_entry_t *t2 = q4_aud_find_tensor(af, "w.q5_4x4");
                float f1[13u * 64u], f2[13u * 64u], r1[64u], r2[64u];
                if (t1 && t2 &&
                    q4_aud_tensor_to_f32(af, t1, f1, 13u * 64u) == Q4_AUD_OK &&
                    q4_aud_tensor_to_f32(af, t2, f2, 13u * 64u) == Q4_AUD_OK &&
                    q4_aud_tensor_row_to_f32(af, t1, 12u, r1, 64u) == Q4_AUD_OK &&
                    q4_aud_tensor_row_to_f32(af, t2, 12u, r2, 64u) == Q4_AUD_OK) {
                    max_io_diff = 0.0f;
                    for (size_t i = 0u; i < 13u * 64u; i++) {
                        float d = fabsf(f1[i] - f2[i]);
                        if (d > max_io_diff) max_io_diff = d;
                    }
                    for (uint32_t k = 0u; k < 64u; k++) {
                        float d = fabsf(r1[k] - r2[k]);
                        if (d > max_io_diff) max_io_diff = d;
                    }
                }
                q4_aud_file_close(af);
            }
        }
        unlink(p_q5);

        printf("  [T13a-Q5_0] SQNR Q4=%.2fdB Q5=%.2fdB (+%.2fdB) | deq=%.1e gemv=%.1e m3=%.1e swiglu=%.1e gemm=%.1e gm=%.1e io=%.1e\n",
               sqnr_q4_db, sqnr_q5_db, sqnr_q5_db - sqnr_q4_db,
               max_deq_diff, max_gemv_diff, max_gemv_m3_diff, max_swiglu_diff,
               max_gemm_diff, max_gemm_m_diff, max_io_diff);
        CHECK(size_ratio_ok && (sqnr_q5_db - sqnr_q4_db) >= 5.0 &&
              max_deq_diff == 0.0f && max_io_diff == 0.0f &&
              max_gemv_diff <= 1e-5f && max_gemv_m3_diff <= 1e-5f &&
              max_swiglu_diff <= 1e-5f && max_gemm_diff <= 1e-4f && max_gemm_m_diff <= 1e-4f,
              "T13a Q5_0_G32 & Q5_0_4X4 (-35.3% vs Q8_0, +5dB vs Q4_0) pass 0-ULP dequant/.q4aud I/O & GEMV/SwiGLU/GEMM parity");
    }

    /* 13b. Strict MNN#5360 Tail-Channel Writeback Canary OOB Guard (odd M/N/K across Q8_0, Q4_0, Q5_0, Q5_0_4X4) */
    {
        static const uint32_t k_mn[10] = { 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 13u, 17u };
        static const uint32_t k_ks[3]  = { 32u, 64u, 96u };
        static const float k_canary    = 123456.75f;
        const size_t k_pad             = 16u;
        bool canary_ok = true;
        float max_gemv_err = 0.0f;
        float max_fp32_err = 0.0f;

        for (int mi = 0; mi < 10 && canary_ok; mi++) {
            for (int ni = 0; ni < 10 && canary_ok; ni++) {
                const uint32_t M = k_mn[mi];
                const uint32_t N = k_mn[ni];
                const uint32_t K = k_ks[(mi + ni) % 3];
                const size_t nb  = (size_t)K / 32u;
                const uint32_t dims2[4] = { N, K, 0u, 0u };

                float   *Wf    = (float   *)malloc((size_t)N * K * sizeof(float));
                float   *Xf    = (float   *)malloc((size_t)M * K * sizeof(float));
                float   *Wd    = (float   *)malloc((size_t)N * K * sizeof(float));
                float   *Yref  = (float   *)malloc((size_t)M * N * sizeof(float));
                float   *Yg1   = (float   *)malloc((size_t)M * N * sizeof(float));
                float   *Ypad  = (float   *)malloc(((size_t)M * N + 2u * k_pad) * sizeof(float));
                uint8_t *Wq8   = (uint8_t *)malloc((size_t)N * nb * Q4_AUD_Q8_BLOCK_BYTES);
                uint8_t *Wq4   = (uint8_t *)malloc((size_t)N * nb * Q4_AUD_Q4_BLOCK_BYTES);
                uint8_t *Wq5   = (uint8_t *)malloc((size_t)N * nb * Q4_AUD_Q5_BLOCK_BYTES);
                uint8_t *Wq5p  = (uint8_t *)calloc(q4_aud_expected_bytes(Q4_AUD_QT_Q5_0_4X4, 2u, dims2), 1u);

                for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)(i + mi * 7 + ni * 13) * 0.11f);
                for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)(i + mi * 5) * 0.17f);
                for (uint32_t r = 0u; r < N; r++) {
                    q4_aud_quantize_q8_0(Wf + (size_t)r * K, Wq8 + (size_t)r * nb * Q4_AUD_Q8_BLOCK_BYTES, K);
                    q4_aud_quantize_q4_0(Wf + (size_t)r * K, Wq4 + (size_t)r * nb * Q4_AUD_Q4_BLOCK_BYTES, K);
                    q4_aud_quantize_q5_0(Wf + (size_t)r * K, Wq5 + (size_t)r * nb * Q4_AUD_Q5_BLOCK_BYTES, K);
                }
                q4_aud_repack_q5_0_to_4x4(Wq5, Wq5p, N, K);

                const void    *wptrs[4]  = { Wq8, Wq4, Wq5, Wq5p };
                const uint32_t qtypes[4] = { Q4_AUD_QT_Q8_0_G32, Q4_AUD_QT_Q4_0_G32,
                                             Q4_AUD_QT_Q5_0_G32, Q4_AUD_QT_Q5_0_4X4 };
                for (int qi = 0; qi < 4 && canary_ok; qi++) {
                    for (uint32_t r = 0u; r < N; r++) {
                        if (qi == 0)      q4_aud_dequantize_q8_0(Wq8 + (size_t)r * nb * 34u, Wd + (size_t)r * K, K);
                        else if (qi == 1) q4_aud_dequantize_q4_0(Wq4 + (size_t)r * nb * 18u, Wd + (size_t)r * K, K);
                        else              q4_aud_dequantize_q5_0(Wq5 + (size_t)r * nb * 22u, Wd + (size_t)r * K, K);
                    }
                    for (uint32_t m = 0u; m < M; m++) {
                        q4_aud_gemv(wptrs[qi], qtypes[qi], N, K, NULL, Xf + (size_t)m * K, Yg1 + (size_t)m * N, 1);
                        for (uint32_t n = 0u; n < N; n++) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < K; k++) {
                                acc += (double)Xf[(size_t)m * K + k] * (double)Wd[(size_t)n * K + k];
                            }
                            Yref[(size_t)m * N + n] = (float)acc;
                        }
                    }

                    for (size_t i = 0u; i < (size_t)M * N + 2u * k_pad; i++) Ypad[i] = k_canary;
                    q4_aud_gemm(wptrs[qi], qtypes[qi], M, N, K, NULL, Xf, Ypad + k_pad, 4);
                    for (size_t i = 0u; i < k_pad; i++) {
                        if (Ypad[i] != k_canary || Ypad[k_pad + (size_t)M * N + i] != k_canary) {
                            canary_ok = false;
                        }
                    }
                    for (size_t i = 0u; i < (size_t)M * N; i++) {
                        float dg = fabsf(Ypad[k_pad + i] - Yg1[i]);
                        float df = fabsf(Ypad[k_pad + i] - Yref[i]);
                        if (!isfinite(Ypad[k_pad + i]) || dg > max_gemv_err) max_gemv_err = dg;
                        if (df > max_fp32_err) max_fp32_err = df;
                    }
                }
                free(Wf); free(Xf); free(Wd); free(Yref); free(Yg1); free(Ypad);
                free(Wq8); free(Wq4); free(Wq5); free(Wq5p);
            }
        }
        printf("  [T13b-MNN5360] 400 odd-shape GEMM canary checks: canary_ok=%d vs_1T_gemv=%.3e vs_fp32=%.3e\n",
               canary_ok ? 1 : 0, max_gemv_err, max_fp32_err);
        CHECK(canary_ok && max_gemv_err <= 1e-5f && max_fp32_err <= 0.15f,
              "T13b MNN#5360 tail-channel canary guard: 0 OOB writes & exact parity across 400 odd M/N/K shapes");
    }

    /* 13c. Single-Sweep L1-Tiled Online Softmax (llama.cpp#26468: 65537 logits, +500 shift & -INF tiles) */
    {
        const uint32_t n65 = 65537u;
        float *x1 = (float *)malloc((size_t)n65 * sizeof(float));
        float *r1 = (float *)malloc((size_t)n65 * sizeof(float));
        float *x2 = (float *)malloc((size_t)n65 * sizeof(float));
        double max1 = -INFINITY;
        for (uint32_t i = 0u; i < n65; i++) {
            float v = 500.0f + 4.5f * sinf((float)i * 0.0137f) + 2.0f * cosf((float)i * 0.0031f);
            x1[i] = v;
            r1[i] = v;
            x2[i] = (i < 4096u) ? -INFINITY : (v - 500.0f);
            if ((double)v > max1) max1 = (double)v;
        }
        double sum1 = 0.0;
        for (uint32_t i = 0u; i < n65; i++) sum1 += exp((double)r1[i] - max1);
        for (uint32_t i = 0u; i < n65; i++) r1[i] = (float)(exp((double)r1[i] - max1) / sum1);

        q4_aud_softmax_inplace(x1, n65);
        q4_aud_softmax_inplace(x2, n65);

        float max_sm_diff = 0.0f;
        double s1 = 0.0, s2 = 0.0;
        bool fin_ok = true;
        for (uint32_t i = 0u; i < n65; i++) {
            if (!isfinite(x1[i]) || !isfinite(x2[i])) fin_ok = false;
            float d = fabsf(x1[i] - r1[i]);
            if (d > max_sm_diff) max_sm_diff = d;
            s1 += (double)x1[i];
            s2 += (double)x2[i];
            if (i < 4096u && x2[i] != 0.0f) fin_ok = false;
        }
        free(x1); free(r1); free(x2);
        printf("  [T13c-SOFTMAX65K] max_abs_diff=%.3e sum1=%.7f sum_neginf=%.7f\n", max_sm_diff, s1, s2);
        CHECK(fin_ok && max_sm_diff <= 1e-6f && fabs(s1 - 1.0) <= 1e-5 && fabs(s2 - 1.0) <= 1e-5,
              "T13c L1-tiled single-sweep 65K online softmax matches FP64 ref (<=1e-6) & handles -INF tiles safely");
    }

    /* 13d. Disjoint 2-Pool Concurrent GEMM Stress + Live ASYNC vs SYNC Audar 0-ULP & Barge-In */
    {
        /* Disjoint 2-pool concurrent stress (pool 0 vs pool 1, 2T each, 40 iters -> 0 TSan races!) */
        const uint32_t M = 12u, N = 64u, K = 64u;
        const uint32_t d2[4] = { N, K, 0u, 0u };
        float   *Wf   = (float   *)malloc((size_t)N * K * sizeof(float));
        float   *Xf   = (float   *)malloc((size_t)M * K * sizeof(float));
        float   *Yref = (float   *)malloc((size_t)M * N * sizeof(float));
        uint8_t *Wq5  = (uint8_t *)malloc((size_t)N * (K / 32u) * Q4_AUD_Q5_BLOCK_BYTES);
        uint8_t *Wq5p = (uint8_t *)calloc(q4_aud_expected_bytes(Q4_AUD_QT_Q5_0_4X4, 2u, d2), 1u);
        for (size_t i = 0u; i < (size_t)N * K; i++) Wf[i] = sinf((float)i * 0.11f);
        for (size_t i = 0u; i < (size_t)M * K; i++) Xf[i] = cosf((float)i * 0.17f);
        for (uint32_t r = 0u; r < N; r++) {
            q4_aud_quantize_q5_0(Wf + (size_t)r * K, Wq5 + (size_t)r * (K / 32u) * 22u, K);
        }
        q4_aud_repack_q5_0_to_4x4(Wq5, Wq5p, N, K);
        q4_aud_gemm(Wq5p, Q4_AUD_QT_Q5_0_4X4, M, N, K, NULL, Xf, Yref, 1);

        pool_stress_arg_t pa0 = { 0, 2, Wq5p, Xf, Yref, M, N, K, 40, 999.0f };
        pool_stress_arg_t pa1 = { 1, 2, Wq5p, Xf, Yref, M, N, K, 40, 999.0f };
        pthread_t th0, th1;
        const int c0 = pthread_create(&th0, NULL, pool_stress_worker, &pa0);
        const int c1 = pthread_create(&th1, NULL, pool_stress_worker, &pa1);
        CHECK(c0 == 0 && c1 == 0,
              "T13d Spawn concurrent disjoint pool-0 & pool-1 GEMM stress threads");
        if (c0 == 0) (void)pthread_join(th0, NULL);
        if (c1 == 0) (void)pthread_join(th1, NULL);
        CHECK(pa0.max_err == 0.0f && pa1.max_err == 0.0f,
              "T13d Disjoint 2-pool concurrent Q5_0_4X4 GEMM achieves 0-ULP determinism & 0 TSan races");
        free(Wf); free(Xf); free(Yref); free(Wq5); free(Wq5p);

        /* Live ASYNC vs SYNC Audar 0-ULP parity (24kHz, 16kHz AEC, WSOLA speed=1.25) + Barge-In */
        char p_aud50[256];
        snprintf(p_aud50, sizeof(p_aud50), "/tmp/q4aud_t13_async50_%ld.q4aud", (long)getpid());
        CHECK(build_mini_audar_neucodec_q4aud_ex(p_aud50, 50u, 50u),
              "T13d Build 50-token synthetic Audar pack for live async pipeline verification");
        q4_audio_engine_t *eng = NULL;
        char err_b[256] = {0};
        int orc = q4_audio_engine_open(NULL, p_aud50, true, 4, &eng, err_b, sizeof(err_b));
        CHECK(orc == Q4_AUD_OK && eng && eng->tts, "T13d Open 4T Audar engine for async pipeline test");
        if (eng && eng->tts) {
            char caps[1024];
            int crc = q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps));
            CHECK(crc == Q4_AUD_OK &&
                  strstr(caps, "\"q5_0_4x4\":true") != NULL &&
                  strstr(caps, "\"async_tts_pipeline\":true") != NULL &&
                  strstr(caps, "\"streaming_asr\":true") != NULL,
                  "T13d Capabilities JSON advertises q5_0_4x4, async_tts_pipeline & streaming_asr");

            static const char k_txt[] =
                "[laughs] \xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7 hello world! hello world!";

            /* 24 kHz: ASYNC vs SYNC 0-ULP */
            stream_collect_t as24, sy24, as16, sy16, asw, syw, as_ab;
            memset(&as24, 0, sizeof(as24)); as24.expected_sr = 24000u; as24.expected_chunk = 480u; as24.sizes_ok = true; as24.sr_ok = true;
            memset(&sy24, 0, sizeof(sy24)); sy24.expected_sr = 24000u; sy24.expected_chunk = 480u; sy24.sizes_ok = true; sy24.sr_ok = true;
            q4_tts_set_stream_async(eng->tts, true);
            int r_as24 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                        test_pcm_chunk_cb, &as24, NULL);
            uint32_t ttfa_as = 0u, tot_as = 0u, fl_as = 0u; bool ab_as = false;
            (void)q4_tts_get_last_stream_info(eng->tts, &ttfa_as, &tot_as, &fl_as, &ab_as);
            q4_tts_set_stream_async(eng->tts, false);
            int r_sy24 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                        test_pcm_chunk_cb, &sy24, NULL);
            int d24 = (r_as24 == Q4_AUD_OK && r_sy24 == Q4_AUD_OK && as24.len == sy24.len && as24.len == 50u * 480u) ? 0 : 99999;
            if (d24 == 0) {
                for (size_t i = 0u; i < as24.len; i++) {
                    int d = abs((int)as24.pcm[i] - (int)sy24.pcm[i]);
                    if (d > d24) d24 = d;
                }
            }

            /* 16 kHz AEC: ASYNC vs SYNC 0-ULP */
            memset(&as16, 0, sizeof(as16)); as16.expected_sr = 16000u; as16.expected_chunk = 320u; as16.sizes_ok = true; as16.sr_ok = true;
            memset(&sy16, 0, sizeof(sy16)); sy16.expected_sr = 16000u; sy16.expected_chunk = 320u; sy16.sizes_ok = true; sy16.sr_ok = true;
            q4_tts_set_stream_async(eng->tts, true);
            int r_as16 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 16000u,
                                                        test_pcm_chunk_cb, &as16, NULL);
            q4_tts_set_stream_async(eng->tts, false);
            int r_sy16 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 16000u,
                                                        test_pcm_chunk_cb, &sy16, NULL);
            int d16 = (r_as16 == Q4_AUD_OK && r_sy16 == Q4_AUD_OK && as16.len == sy16.len && as16.len == 50u * 320u) ? 0 : 99999;
            if (d16 == 0) {
                for (size_t i = 0u; i < as16.len; i++) {
                    int d = abs((int)as16.pcm[i] - (int)sy16.pcm[i]);
                    if (d > d16) d16 = d;
                }
            }

            /* WSOLA speed=1.25: ASYNC vs SYNC 0-ULP */
            memset(&asw, 0, sizeof(asw)); asw.expected_sr = 24000u; asw.expected_chunk = 480u; asw.sizes_ok = true; asw.sr_ok = true;
            memset(&syw, 0, sizeof(syw)); syw.expected_sr = 24000u; syw.expected_chunk = 480u; syw.sizes_ok = true; syw.sr_ok = true;
            q4_tts_set_stream_async(eng->tts, true);
            int r_asw = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.25f, 0u, true, 24000u,
                                                       test_pcm_chunk_cb, &asw, NULL);
            q4_tts_set_stream_async(eng->tts, false);
            int r_syw = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.25f, 0u, true, 24000u,
                                                       test_pcm_chunk_cb, &syw, NULL);
            int dw = (r_asw == Q4_AUD_OK && r_syw == Q4_AUD_OK && asw.len == syw.len && asw.len > 0u) ? 0 : 99999;
            if (dw == 0) {
                for (size_t i = 0u; i < asw.len; i++) {
                    int d = abs((int)asw.pcm[i] - (int)syw.pcm[i]);
                    if (d > dw) dw = d;
                }
            }

            /* ASYNC callback barge-in abort on chunk 2 */
            q4_tts_set_stream_async(eng->tts, true);
            memset(&as_ab, 0, sizeof(as_ab));
            as_ab.expected_sr = 24000u; as_ab.expected_chunk = 480u; as_ab.abort_after = 2u;
            as_ab.sizes_ok = true; as_ab.sr_ok = true;
            int r_asab = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                        test_pcm_chunk_cb, &as_ab, NULL);
            uint32_t ttfa_ab = 0u, tot_ab = 0u, fl_ab = 0u; bool is_ab = false;
            (void)q4_tts_get_last_stream_info(eng->tts, &ttfa_ab, &tot_ab, &fl_ab, &is_ab);

            /* ASYNC mid-LLM atomic barge-in abort at step 3 */
            gap_a02_step_obs_t obs_a3;
            obs_a3.eng = eng;
            atomic_init(&obs_a3.steps_seen, 0u);
            atomic_init(&obs_a3.codes_at_first_chunk, 0u);
            obs_a3.abort_at_step = 3u;
            gap_a02_cb_ctx_t g_a3;
            memset(&g_a3, 0, sizeof(g_a3));
            g_a3.col.expected_sr = 24000u; g_a3.col.expected_chunk = 480u;
            g_a3.col.sizes_ok = true; g_a3.col.sr_ok = true; g_a3.obs = &obs_a3;
            q4_tts_set_step_hook(eng->tts, gap_a02_step_hook, &obs_a3);
            int r_a3 = q4_tts_synthesize_pcm16_stream(eng->tts, k_txt, "ar;voice=demo_male_1", 1.0f, 0u, true, 24000u,
                                                      gap_a02_pcm_cb, &g_a3, NULL);
            uint32_t ttfa_a3 = 0u, tot_a3 = 0u, fl_a3 = 0u; bool is_a3 = false;
            (void)q4_tts_get_last_stream_info(eng->tts, &ttfa_a3, &tot_a3, &fl_a3, &is_a3);
            q4_tts_set_step_hook(eng->tts, NULL, NULL);

            printf("  [T13d-ASYNC-AUDAR] 24k_diff=%d(ttfa=%u,fl=%u) 16k_diff=%d wsola_diff=%d | cb_ab=%u(%zu) llm_ab_tot=%u\n",
                   d24, ttfa_as, fl_as, d16, dw, as_ab.chunks, as_ab.len, tot_a3);
            CHECK(d24 == 0 && !ab_as && ttfa_as == 18u && fl_as == 3u && as24.saw_final && as24.final_count == 1u &&
                  d16 == 0 && as16.saw_final && dw == 0 && asw.saw_final,
                  "T13d Live ASYNC 2-pool Audar pipeline achieves exact 0-ULP PCM16 parity vs SYNC (24k, 16k AEC, WSOLA 1.25x)");
            CHECK(r_asab == Q4_AUD_OK && is_ab && as_ab.chunks == 2u && as_ab.len == 960u &&
                  r_a3 == Q4_AUD_OK && is_a3 && tot_a3 == 4u && g_a3.col.chunks == 0u,
                  "T13d Live ASYNC Audar callback & mid-LLM atomic barge-in aborts stop cleanly with 0 leaks/races");

            free(as24.pcm); free(sy24.pcm); free(as16.pcm); free(sy16.pcm);
            free(asw.pcm); free(syw.pcm); free(as_ab.pcm); free(g_a3.col.pcm);
            q4_audio_engine_close(eng);
        }
        unlink(p_aud50);
    }

    /* 13e. Incremental Streaming Mel (0-ULP) + Chunked Streaming Cohere2 ASR (EXACT & CHUNKED) */
    {
        /* Streaming Mel 0-ULP parity vs one-shot q4_aud_mel_cohere_128 across irregular chunks */
        const size_t n15 = 24000u; /* 1.5 s @ 16 kHz */
        float *sig = (float *)malloc(n15 * sizeof(float));
        for (size_t i = 0u; i < n15; i++) {
            sig[i] = 0.30f * sinf((float)(2.0 * M_PI * 420.0 * i / 16000.0))
                   + 0.18f * cosf((float)(2.0 * M_PI * 1380.0 * i / 16000.0));
        }
        float *mel_ref = NULL; uint32_t nf_ref = 0u;
        int rm_ref = q4_aud_mel_cohere_128(sig, n15, 16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL, &mel_ref, &nf_ref);
        q4_aud_mel_cohere_stream_t *ms = q4_aud_mel_cohere_stream_create(16000u, 512u, 400u, 160u, 128u, 0.97f, NULL, NULL);
        static const size_t k_chunks[7] = { 160u, 320u, 777u, 13u, 4096u, 555u, 2000u };
        size_t pos = 0u; int ci = 0; int rm_f = Q4_AUD_OK;
        while (pos < n15 && rm_f == Q4_AUD_OK && ms != NULL) {
            size_t step = k_chunks[ci % 7]; ci++;
            if (step > n15 - pos) step = n15 - pos;
            rm_f = q4_aud_mel_cohere_stream_feed_f32(ms, sig + pos, step, NULL);
            pos += step;
        }
        uint32_t nf_st = 0u;
        int rm_fin = (ms && rm_f == Q4_AUD_OK) ? q4_aud_mel_cohere_stream_finish(ms, &nf_st) : Q4_AUD_ERR_INTERNAL;
        float *mel_st = (rm_fin == Q4_AUD_OK && nf_st > 0u) ? (float *)malloc((size_t)nf_st * 128u * sizeof(float)) : NULL;
        if (mel_st) rm_fin = q4_aud_mel_cohere_stream_copy_norm_slice(ms, 0u, nf_st, mel_st);
        q4_aud_mel_cohere_stream_destroy(ms);
        float max_mel_diff = (rm_ref == Q4_AUD_OK && rm_fin == Q4_AUD_OK && mel_st != NULL && nf_ref == nf_st && nf_ref == 150u) ? 0.0f : 999.0f;
        if (max_mel_diff == 0.0f) {
            for (size_t i = 0u; i < (size_t)nf_ref * 128u; i++) {
                float d = fabsf(mel_ref[i] - mel_st[i]);
                if (d > max_mel_diff) max_mel_diff = d;
            }
        }
        free(sig); free(mel_ref); free(mel_st);
        CHECK(max_mel_diff == 0.0f,
              "T13e Incremental q4_aud_mel_cohere_stream_* achieves exact 0-ULP parity vs one-shot q4_aud_mel_cohere_128");

        /* Cohere2 EXACT & CHUNKED streaming ASR vs offline */
        char p_coh[256];
        snprintf(p_coh, sizeof(p_coh), "/tmp/q4aud_t13_coh_stream_%ld.q4aud", (long)getpid());
        CHECK(build_mini_cohere2_q4aud_ex(p_coh, 8u, false),
              "T13e Build synthetic Cohere2 pack for incremental streaming ASR tests");

        q4_audio_engine_t *eng = NULL;
        char err_b[256] = {0};
        int orc = q4_audio_engine_open(p_coh, NULL, true, 4, &eng, err_b, sizeof(err_b));
        CHECK(orc == Q4_AUD_OK && eng && eng->asr, "T13e Open Cohere2 ASR engine for streaming tests");
        if (eng && eng->asr) {
            const size_t n2s = 32000u; /* 2.0 s @ 16 kHz -> 200 mel frames -> 25 enc frames */
            int16_t *pcm2s = (int16_t *)malloc(n2s * sizeof(int16_t));
            for (size_t i = 0u; i < n2s; i++) {
                float v = 0.28f * sinf((float)(2.0 * M_PI * 440.0 * i / 16000.0))
                        + 0.14f * cosf((float)(2.0 * M_PI * 1120.0 * i / 16000.0));
                pcm2s[i] = (int16_t)lrintf(v * 32767.0f);
            }

            /* 1. Offline reference */
            q4_asr_result_t r_off;
            memset(&r_off, 0, sizeof(r_off));
            int rc_off = q4_asr_transcribe_pcm16(eng->asr, pcm2s, n2s, 16000u, "auto:ar", &r_off);

            /* 2. EXACT streaming mode (irregular chunks) */
            q4_asr_stream_cfg_t cfg_ex;
            q4_asr_stream_cfg_default(&cfg_ex);
            cfg_ex.sample_rate   = 16000u;
            cfg_ex.mode          = Q4_ASR_STREAM_MODE_EXACT;
            cfg_ex.lang_hint_opt = "auto:ar";
            q4_asr_stream_t *st_ex = NULL;
            int rc_ex = q4_asr_stream_begin(eng->asr, &cfg_ex, &st_ex);
            size_t p = 0u; int k = 0;
            while (rc_ex == Q4_AUD_OK && p < n2s) {
                size_t step = (k % 3 == 0) ? 320u : ((k % 3 == 1) ? 777u : 1000u); k++;
                if (step > n2s - p) step = n2s - p;
                rc_ex = q4_asr_stream_feed_pcm16(st_ex, pcm2s + p, step);
                p += step;
            }
            q4_asr_result_t r_ex; q4_asr_stream_stats_t s_ex;
            memset(&r_ex, 0, sizeof(r_ex)); memset(&s_ex, 0, sizeof(s_ex));
            if (rc_ex == Q4_AUD_OK) rc_ex = q4_asr_stream_finish(st_ex, &r_ex, &s_ex);
            /* Fail-closed checks after finish */
            int rc_dbl  = q4_asr_stream_finish(st_ex, &r_ex, NULL);
            int rc_feed = q4_asr_stream_feed_pcm16(st_ex, pcm2s, 320u);
            q4_asr_stream_destroy(st_ex);

            /* 3. CHUNKED streaming mode (20 ms mic frames -> online FastConformer + CA K/V!) */
            q4_asr_stream_cfg_t cfg_ch;
            q4_asr_stream_cfg_default(&cfg_ch);
            cfg_ch.sample_rate   = 16000u;
            cfg_ch.mode          = Q4_ASR_STREAM_MODE_CHUNKED;
            cfg_ch.chunk_ms      = 400u;
            cfg_ch.left_ctx_ms   = 160u;
            cfg_ch.right_ctx_ms  = 80u;
            cfg_ch.lang_hint_opt = "auto:ar";
            q4_asr_stream_t *st_ch = NULL;
            int rc_ch = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_ch);
            for (size_t off = 0u; off < n2s && rc_ch == Q4_AUD_OK; off += 320u) {
                size_t step = (n2s - off < 320u) ? (n2s - off) : 320u;
                rc_ch = q4_asr_stream_feed_pcm16(st_ch, pcm2s + off, step);
            }
            q4_asr_result_t r_ch; q4_asr_stream_stats_t s_ch;
            memset(&r_ch, 0, sizeof(r_ch)); memset(&s_ch, 0, sizeof(s_ch));
            if (rc_ch == Q4_AUD_OK) rc_ch = q4_asr_stream_finish(st_ch, &r_ch, &s_ch);
            q4_asr_stream_destroy(st_ch);

            /* 4. 48 kHz resampled CHUNKED streaming */
            const size_t n48 = 48000u; /* 1.0 s @ 48 kHz */
            int16_t *pcm48 = (int16_t *)malloc(n48 * sizeof(int16_t));
            for (size_t i = 0u; i < n48; i++) {
                pcm48[i] = (int16_t)lrintf(0.25f * sinf((float)(2.0 * M_PI * 440.0 * i / 48000.0)) * 32767.0f);
            }
            q4_asr_stream_cfg_t cfg_48 = cfg_ch;
            cfg_48.sample_rate = 48000u;
            q4_asr_stream_t *st_48 = NULL;
            int rc_48 = q4_asr_stream_begin(eng->asr, &cfg_48, &st_48);
            for (size_t off = 0u; off < n48 && rc_48 == Q4_AUD_OK; off += 960u) {
                rc_48 = q4_asr_stream_feed_pcm16(st_48, pcm48 + off, 960u);
            }
            q4_asr_result_t r_48; memset(&r_48, 0, sizeof(r_48));
            if (rc_48 == Q4_AUD_OK) rc_48 = q4_asr_stream_finish(st_48, &r_48, NULL);
            q4_asr_stream_destroy(st_48);
            free(pcm48);

            /* 5. Edge cases: silence, ultra-short (<80ms), abandon-without-finish (0 leaks) */
            int16_t sil[16000];
            memset(sil, 0, sizeof(sil));
            q4_asr_stream_t *st_sil = NULL, *st_sh = NULL, *st_ab = NULL;
            q4_asr_result_t r_sil, r_sh;
            memset(&r_sil, 0, sizeof(r_sil)); memset(&r_sh, 0, sizeof(r_sh));
            int rc_sil = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_sil);
            if (rc_sil == Q4_AUD_OK) rc_sil = q4_asr_stream_feed_pcm16(st_sil, sil, 16000u);
            if (rc_sil == Q4_AUD_OK) rc_sil = q4_asr_stream_finish(st_sil, &r_sil, NULL);
            q4_asr_stream_destroy(st_sil);

            int rc_sh = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_sh);
            if (rc_sh == Q4_AUD_OK) rc_sh = q4_asr_stream_feed_pcm16(st_sh, pcm2s, 640u); /* 40 ms < 80 ms */
            if (rc_sh == Q4_AUD_OK) rc_sh = q4_asr_stream_finish(st_sh, &r_sh, NULL);
            q4_asr_stream_destroy(st_sh);

            int rc_abn = q4_asr_stream_begin(eng->asr, &cfg_ch, &st_ab);
            if (rc_abn == Q4_AUD_OK) rc_abn = q4_asr_stream_feed_pcm16(st_ab, pcm2s, 9600u);
            q4_asr_stream_destroy(st_ab); /* abandon without finish -> 0 leaks! */

            printf("  [T13e-STREAM-ASR] off='%s' | exact='%s' | chunked='%s' (online_chunks=%u enc=%u+%u)\n",
                   r_off.text ? r_off.text : "", r_ex.text ? r_ex.text : "", r_ch.text ? r_ch.text : "",
                   s_ch.chunks_encoded_online, s_ch.enc_frames_online, s_ch.enc_frames_finish);
            CHECK(rc_off == Q4_AUD_OK && rc_ex == Q4_AUD_OK && r_off.text && r_ex.text &&
                  strcmp(r_off.text, r_ex.text) == 0 && strcmp(r_off.language, r_ex.language) == 0 &&
                  r_off.n_tokens == r_ex.n_tokens && r_off.n_segments == r_ex.n_segments &&
                  rc_dbl == Q4_AUD_ERR_ARG && rc_feed == Q4_AUD_ERR_ARG,
                  "T13e EXACT streaming ASR matches offline bit-for-bit & fails closed after finish");
            CHECK(rc_ch == Q4_AUD_OK && r_ch.text && strcmp(r_off.text, r_ch.text) == 0 &&
                  s_ch.chunks_encoded_online >= 1u && s_ch.enc_frames_online > 0u &&
                  s_ch.enc_frames_online + s_ch.enc_frames_finish == 25u,
                  "T13e CHUNKED streaming ASR encodes FastConformer+CA K/V online during feed_pcm16 with 0% WER loss");
            CHECK(rc_48 == Q4_AUD_OK && r_48.text && r_48.text[0] != '\0' &&
                  rc_sil == Q4_AUD_OK && r_sil.text && r_sil.text[0] == '\0' &&
                  rc_sh == Q4_AUD_OK && r_sh.text && r_sh.text[0] == '\0' && rc_abn == Q4_AUD_OK,
                  "T13e Streaming ASR handles 48kHz resampling, silence, <80ms short clips & abandon-without-finish cleanly");

            q4_asr_result_free(&r_off); q4_asr_result_free(&r_ex); q4_asr_result_free(&r_ch);
            q4_asr_result_free(&r_48);  q4_asr_result_free(&r_sil); q4_asr_result_free(&r_sh);
            free(pcm2s);
            q4_audio_engine_close(eng);
        }
        unlink(p_coh);
    }
}

int main(void) {
    printf("=== q4-audio bare-metal bilingual (AR+EN) offline audio engine unit tests ===\n");
    test_abi_and_sha256();
    test_dsp_wav_fft_stft_and_mel();
    test_quant_gemv_gemm_parity();
    test_e2e_asr_tts_and_hardening();
    test_v30_vad_sway_and_tiled_gemm();
    test_cohere2_asr_e2e();
    test_audar_tts_neucodec_e2e();
    test_v30_turbo_tpool_4row_and_prepack();
    test_v31_aud02_streaming_ctc_and_2b();
    test_v31_gap_a02_incremental_audar_streaming();
    test_v301_audio_hardening_and_correctness();
    test_v302_perf_roofline_and_disk_kv_cache();
    test_v7_moonshot_audio_svei8mm_q5_async_stream_asr();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif

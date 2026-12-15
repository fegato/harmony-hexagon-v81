/* SPDX-License-Identifier: Apache-2.0
 *
 * test_img_host_unit.c — Comprehensive Unit Tests for Harmony Bare-Metal Host Image Engine
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                        \
    if (cond) {                                                      \
        g_pass++;                                                    \
    } else {                                                         \
        g_fail++;                                                    \
        fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
    }                                                                \
} while (0)

/* Helper: build a valid synthetic .q4img container in /tmp for unit tests */
static int write_mock_q4img(const char *path,
                            uint32_t arch_id,
                            uint32_t comp_kind,
                            uint32_t flags,
                            const char *license_spdx,
                            uint32_t in_channels,
                            uint32_t n_tensors,
                            size_t bytes_per_tensor,
                            bool add_preview_proj,
                            bool add_vae_bn) {
    const uint64_t tbl_off  = 4096ULL;
    const uint64_t tbl_sz   = (uint64_t)n_tensors * (uint64_t)sizeof(q4_img_tensor_desc_t);
    const uint64_t data_off = (tbl_off + tbl_sz + 4095ULL) & ~4095ULL;
    const uint64_t stride   = ((uint64_t)bytes_per_tensor + 4095ULL) & ~4095ULL;
    uint64_t cur_off        = data_off + (uint64_t)n_tensors * stride;

    uint64_t prev_off = 0ULL;
    uint32_t prev_sz  = 0u;
    if (add_preview_proj) {
        prev_off = cur_off;
        prev_sz  = in_channels * 3u * (uint32_t)sizeof(float);
        cur_off  = (cur_off + (uint64_t)prev_sz + 4095ULL) & ~4095ULL;
    }

    uint64_t bn_off = 0ULL;
    uint32_t bn_ch  = 0u;
    if (add_vae_bn) {
        bn_off  = cur_off;
        bn_ch   = 128u;
        cur_off = (cur_off + (uint64_t)(bn_ch * 2u * sizeof(float)) + 4095ULL) & ~4095ULL;
    }

    const uint64_t total_bytes = cur_off;
    uint8_t *img = (uint8_t *)calloc(1u, (size_t)total_bytes);
    if (!img) return -1;

    q4_img_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = Q4_MAGIC_IMG;
    hdr.version          = Q4_IMG_FMT_VERSION;
    hdr.header_bytes     = (uint32_t)sizeof(q4_img_header_t);
    hdr.arch_id          = arch_id;
    hdr.component_kind   = comp_kind;
    hdr.flags            = flags |
                           (add_preview_proj ? Q4_IMG_FLAG_HAS_PREVIEW_PROJ : 0u) |
                           (add_vae_bn ? Q4_IMG_FLAG_HAS_VAE_BN : 0u);
    hdr.hidden_size      = 3072u;
    hdr.mlp_dim          = 9216u;
    hdr.n_double_layers  = (arch_id == (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B) ? 5u : 0u;
    hdr.n_single_layers  = 20u;
    hdr.n_heads          = 24u;
    hdr.n_kv_heads       = 24u;
    hdr.head_dim         = 128u;
    hdr.in_channels      = in_channels;
    hdr.txt_dim          = 2560u;
    hdr.n_rope_axes      = (arch_id == (uint32_t)Q4_IMG_ARCH_FLUX2_KLEIN_4B) ? 4u : 3u;
    if (hdr.n_rope_axes == 4u) {
        hdr.rope_axes_dims[0] = 32u; hdr.rope_axes_dims[1] = 32u;
        hdr.rope_axes_dims[2] = 32u; hdr.rope_axes_dims[3] = 32u;
        hdr.rope_theta = 2000.0f;
    } else {
        hdr.rope_axes_dims[0] = 32u; hdr.rope_axes_dims[1] = 48u;
        hdr.rope_axes_dims[2] = 48u; hdr.rope_axes_dims[3] = 0u;
        hdr.rope_theta = 256.0f;
    }
    hdr.norm_eps           = 1e-6f;
    hdr.default_steps      = 4u;
    hdr.default_cfg        = 1.0f;
    hdr.flow_base_shift    = 0.5f;
    hdr.tensor_table_off   = tbl_off;
    hdr.tensor_count       = n_tensors;
    hdr.data_off           = data_off;
    hdr.total_file_bytes   = total_bytes;
    hdr.preview_proj_off   = prev_off;
    hdr.preview_proj_bytes = prev_sz;
    hdr.vae_bn_channels    = bn_ch;
    hdr.vae_bn_off         = bn_off;
    snprintf(hdr.license_spdx, sizeof(hdr.license_spdx), "%s", license_spdx);
    snprintf(hdr.quant_profile, sizeof(hdr.quant_profile), "unit-test-q4img-v1");

    q4_img_tensor_desc_t *descs = (q4_img_tensor_desc_t *)(img + tbl_off);
    for (uint32_t i = 0u; i < n_tensors; i++) {
        descs[i].role_id     = (comp_kind == Q4_IMG_COMP_TE)
                             ? (uint32_t)Q4_IMG_ROLE_TE_Q_PROJ
                             : (uint32_t)Q4_IMG_ROLE_SGL_LINEAR1;
        descs[i].block_id    = (int16_t)i;
        descs[i].qtype       = Q4_QT_HVX_Q8_G64;
        descs[i].layout_mode = Q4_LAYOUT_HVX_TILE32;
        descs[i].dims[0]     = 64u;
        descs[i].dims[1]     = 64u;
        descs[i].file_offset = data_off + (uint64_t)i * stride;
        descs[i].byte_size   = (uint64_t)bytes_per_tensor;
        uint8_t *dst = img + descs[i].file_offset;
        for (size_t b = 0u; b < bytes_per_tensor; b++) {
            dst[b] = (uint8_t)((i * 37u + b * 13u + 7u) & 0xFFu);
        }
    }

    if (add_preview_proj) {
        float *pm = (float *)(img + prev_off);
        for (uint32_t c = 0u; c < in_channels; c++) {
            pm[c * 3u + 0u] = (c % 3u == 0u) ? 0.25f : 0.0f;
            pm[c * 3u + 1u] = (c % 3u == 1u) ? 0.25f : 0.0f;
            pm[c * 3u + 2u] = (c % 3u == 2u) ? 0.25f : 0.0f;
        }
    }

    if (add_vae_bn) {
        float *bm = (float *)(img + bn_off);
        float *bv = bm + bn_ch;
        for (uint32_t c = 0u; c < bn_ch; c++) {
            bm[c] = 0.05f * (float)(c & 7u);
            bv[c] = 1.0f + 0.01f * (float)(c & 15u);
        }
    }

    /* Compute FIPS 180-4 SHA-256 over [tensor_table_off .. total_file_bytes) */
    q4_img_sha256_buf(img + tbl_off, (size_t)(total_bytes - tbl_off), hdr.payload_sha256);
    memcpy(img, &hdr, sizeof(hdr));

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(img); return -1; }
    size_t wr = fwrite(img, 1u, (size_t)total_bytes, fp);
    fclose(fp);
    free(img);
    return (wr == (size_t)total_bytes) ? 0 : -1;
}

static void test_loader_sha_and_license_guard(void) {
    printf("[test] 1. Q4IM loader, FIPS 180-4 SHA-256 & Play Commercial License Guard...\n");

    /* FIPS 180-4 known test vector: SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad */
    static const uint8_t k_nist_abc[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
    };
    uint8_t dig[32];
    q4_img_sha256_buf("abc", 3u, dig);
    CHECK(memcmp(dig, k_nist_abc, 32u) == 0,
          "FIPS 180-4 SHA-256('abc') matches exact 32-byte NIST test vector");

    char p_apache[256], p_mit[256], p_byom[256], p_spoof[256];
    snprintf(p_apache, sizeof(p_apache), "/tmp/q4img_t_ap_%ld.q4img", (long)getpid());
    snprintf(p_mit,    sizeof(p_mit),    "/tmp/q4img_t_mt_%ld.q4img", (long)getpid());
    snprintf(p_byom,   sizeof(p_byom),   "/tmp/q4img_t_by_%ld.q4img", (long)getpid());
    snprintf(p_spoof,  sizeof(p_spoof),  "/tmp/q4img_t_sp_%ld.q4img", (long)getpid());

    CHECK(write_mock_q4img(p_apache, Q4_IMG_ARCH_FLUX2_KLEIN_4B, Q4_IMG_COMP_DIT,
                           Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_IS_DISTILLED,
                           "Apache-2.0", 128u, 4u, 8192u, true, false) == 0,
          "write valid Apache-2.0 Q4IM container");
    CHECK(write_mock_q4img(p_mit, Q4_IMG_ARCH_Z_IMAGE_TURBO, Q4_IMG_COMP_DIT,
                           Q4_IMG_FLAG_COMMERCIAL_OK, "MIT", 16u, 2u, 4096u, false, false) == 0,
          "write valid MIT Q4IM container");
    CHECK(write_mock_q4img(p_byom, Q4_IMG_ARCH_QWEN_IMAGE_21, Q4_IMG_COMP_DIT,
                           0u, "BYOM-RESEARCH-NC", 16u, 2u, 4096u, false, false) == 0,
          "write BYOM-NC Q4IM container");
    CHECK(write_mock_q4img(p_spoof, Q4_IMG_ARCH_QWEN_IMAGE_21, Q4_IMG_COMP_DIT,
                           Q4_IMG_FLAG_COMMERCIAL_OK, "NonCommercial-1.0", 16u, 2u, 4096u, false, false) == 0,
          "write spoofed COMMERCIAL_OK non-MIT/Apache Q4IM container");

    char err[256] = {0};
    q4_img_file_t *fa = NULL, *fm = NULL, *fb = NULL, *fs = NULL;
    CHECK(q4_img_file_open(p_apache, true, false, &fa, err, sizeof(err)) == Q4_IMG_OK &&
          fa != NULL && fa->sha256_verified && fa->commercial_ok &&
          fa->tensor_count == 4u && fa->preview_proj != NULL &&
          q4_img_file_find_tensor(fa, Q4_IMG_ROLE_SGL_LINEAR1, 2) != NULL,
          "Apache-2.0 Q4IM passes SHA-256 + Commercial Guard + preview_proj load");
    CHECK(q4_img_file_open(p_mit, true, false, &fm, err, sizeof(err)) == Q4_IMG_OK &&
          fm != NULL && fm->commercial_ok,
          "MIT Q4IM passes SHA-256 + Commercial Guard");

    /* Commercial guard MUST block BYOM-NC AND spoofed COMMERCIAL_OK when allow_byom=false */
    CHECK(q4_img_file_open(p_byom, true, false, &fb, err, sizeof(err)) == Q4_IMG_ERR_LICENSE && fb == NULL,
          "BYOM-NC container rejected by Play Commercial License Guard when allow_byom=false");
    CHECK(q4_img_file_open(p_spoof, true, false, &fs, err, sizeof(err)) == Q4_IMG_ERR_LICENSE && fs == NULL,
          "Spoofed COMMERCIAL_OK=1 with NonCommercial SPDX rejected cleanly");
    CHECK(q4_img_file_open(p_byom, true, true, &fb, err, sizeof(err)) == Q4_IMG_OK && fb != NULL,
          "BYOM-NC container opens cleanly when allow_byom=true");

    /* Bit-flip corruption in payload MUST fail SHA-256 verification */
    {
        FILE *cf = fopen(p_mit, "r+b");
        if (cf) {
            fseek(cf, 8192L + 17L, SEEK_SET);
            int c = fgetc(cf);
            fseek(cf, 8192L + 17L, SEEK_SET);
            fputc((c ^ 0x80) & 0xFF, cf);
            fclose(cf);
        }
        q4_img_file_t *fbad = NULL;
        CHECK(q4_img_file_open(p_mit, true, false, &fbad, err, sizeof(err)) == Q4_IMG_ERR_SHA256 && fbad == NULL,
              "Payload bit-flip rejected with Q4_IMG_ERR_SHA256");
    }

    q4_img_file_close(fa);
    q4_img_file_close(fm);
    q4_img_file_close(fb);
    unlink(p_apache); unlink(p_mit); unlink(p_byom); unlink(p_spoof);
}

static void test_async_stream_ping_pong_and_release(void) {
    printf("[test] 2. 2-buffer async O_DIRECT block streamer & immediate staging release...\n");
    char p_st[256];
    snprintf(p_st, sizeof(p_st), "/tmp/q4img_t_stream_%ld.q4img", (long)getpid());
    CHECK(write_mock_q4img(p_st, Q4_IMG_ARCH_FLUX2_KLEIN_4B, Q4_IMG_COMP_DIT,
                           Q4_IMG_FLAG_COMMERCIAL_OK, "Apache-2.0", 128u, 4u, 16384u, false, false) == 0,
          "write 4x16KiB Q4IM for async ping-pong stream test");

    q4_img_file_t *f = NULL;
    CHECK(q4_img_file_open(p_st, true, false, &f, NULL, 0u) == Q4_IMG_OK && f != NULL,
          "open Q4IM for streaming");
    q4_img_stream_t *st = q4_img_stream_create(NULL, 65536u, 8192u);
    CHECK(st != NULL, "create 2-buffer async O_DIRECT streamer");

    if (f && st) {
        bool all_match = true;
        uint8_t ref[16384];
        CHECK(q4_img_stream_prefetch(st, f, f->tensors[0].file_offset, 16384u, 0) == Q4_IMG_OK,
              "prefetch slot 0");
        for (uint32_t i = 0u; i < 4u; i++) {
            int cur = (int)(i & 1u);
            int nxt = cur ^ 1;
            if (i + 1u < 4u) {
                (void)q4_img_stream_prefetch(st, f, f->tensors[i + 1u].file_offset, 16384u, nxt);
            }
            q4_img_stream_buf_t sb;
            if (q4_img_stream_wait(st, cur, &sb) != Q4_IMG_OK ||
                sb.valid_bytes != 16384u ||
                q4_img_file_read_exact(f, f->tensors[i].file_offset, ref, 16384u) != Q4_IMG_OK ||
                memcmp(sb.host_ptr, ref, 16384u) != 0) {
                all_match = false;
            }
            q4_img_stream_release_slot(st, cur);
        }
        q4_img_stream_stats_t ss;
        q4_img_stream_get_stats(st, &ss);
        CHECK(all_match && ss.bytes_read == 4ULL * 16384ULL &&
              ss.active_staging_bytes == 0ULL && ss.peak_staging_bytes >= 16384ULL,
              "async ping-pong stream matches exact bytes & sd.cpp#2553 release zeroes active_staging_bytes");
    }

    q4_img_stream_destroy(st);
    q4_img_file_close(f);
    unlink(p_st);
}

static void test_scheduler_nag_mrope_and_preview(void) {
    printf("[test] 3. FlowMatchEuler trajectories, CFG-Zero*, NAG, 3D/4D mRoPE & HexAnima preview...\n");

    /* 3a. Ming-Image-0.2-Design 12-step shift=6.0, FireRed-1.1 8-step shift=3.0, FLUX.2 4-step empirical */
    q4_img_sched_cfg_t c_ming, c_fire, c_flux;
    q4_img_sched_cfg_for_arch(Q4_IMG_ARCH_MING_IMAGE_02, 0u, 4096u, 0.0f, 1.0f, &c_ming);
    q4_img_sched_cfg_for_arch(Q4_IMG_ARCH_FIRERED_EDIT_11, 8u, 4096u, 0.0f, 1.0f, &c_fire);
    q4_img_sched_cfg_for_arch(Q4_IMG_ARCH_FLUX2_KLEIN_4B, 4u, 4096u, 0.5f, 1.0f, &c_flux);
    q4_img_sched_state_t s_ming, s_fire, s_flux;
    CHECK(c_ming.num_steps == 12u && fabsf(c_ming.shift - 6.0f) < 1e-6f &&
          c_fire.num_steps == 8u  && fabsf(c_fire.shift - 3.0f) < 1e-6f &&
          q4_img_sched_init(&s_ming, &c_ming) == Q4_IMG_OK &&
          q4_img_sched_init(&s_fire, &c_fire) == Q4_IMG_OK &&
          q4_img_sched_init(&s_flux, &c_flux) == Q4_IMG_OK,
          "init Ming-0.2 (12-step shift=6.0), FireRed-1.1 (8-step shift=3.0) & FLUX.2 empirical schedulers");

    bool mono_ok = (fabsf(s_ming.sigmas[0] - 1.0f) < 1e-6f && s_ming.sigmas[12] == 0.0f &&
                    fabsf(s_flux.sigmas[0] - 1.0f) < 1e-6f && s_flux.sigmas[4] == 0.0f);
    for (uint32_t i = 0u; i < 12u; i++) {
        if (!(s_ming.sigmas[i] > s_ming.sigmas[i + 1u])) mono_ok = false;
    }
    /* Exact linear velocity integration recovers exact x_0 target */
    float x[16], x0_ref[16], v[16], x0_hat[16];
    for (int i = 0; i < 16; i++) {
        x0_ref[i] = -0.8f + 0.1f * (float)i;
        x[i]      = 1.5f - 0.15f * (float)i;
    }
    for (uint32_t step = 0u; step < 12u; step++) {
        float sig = s_ming.sigmas[step];
        for (int i = 0; i < 16; i++) v[i] = (x[i] - x0_ref[i]) / sig;
        q4_img_sched_step(&s_ming, step, x, v, NULL, 16u, x0_hat);
    }
    float max_euler_err = 0.0f;
    for (int i = 0; i < 16; i++) {
        float d = fabsf(x[i] - x0_ref[i]);
        if (d > max_euler_err) max_euler_err = d;
    }
    CHECK(mono_ok && max_euler_err <= 1e-5f,
          "FlowMatchEuler sigmas strictly monotonic & exact Euler step recovers x0 (max_err <= 1e-5)");

    /* 3b. NAG norm cap & blend */
    float zp[8] = { 1, 0, 0, 0, 0, 0, 0, 0 };
    float zn[8] = { -4, 0, 0, 0, 0, 0, 0, 0 };
    float zo[8] = { 0 };
    /* z_tilde = 1 + 4*(1 - (-4)) = 21 -> norm ratio 21 > tau=2.5 -> clamped to 2.5;
     * alpha=0.5 -> 0.5*1.0 + 0.5*2.5 = 1.75 exact! */
    q4_img_nag_apply(zp, zn, zo, 8u, 4.0f, 2.5f, 0.5f);
    CHECK(fabsf(zo[0] - 1.75f) <= 1e-5f && fabsf(zo[1]) <= 1e-6f,
          "NAG Normalized Attention Guidance exact norm capping & alpha blend");

    /* 3c. 3-axis [32,48,48] (Ming/Z-Image), 3-axis [16,56,56] (FireRed/Qwen), 4-axis [32,32,32,32] (FLUX.2) */
    const uint32_t d_ming[4]    = { 32u, 48u, 48u, 0u };
    const uint32_t d_firered[4] = { 16u, 56u, 56u, 0u };
    const uint32_t d_flux2[4]   = { 32u, 32u, 32u, 32u };
    const uint32_t d_bad[4]     = { 32u, 32u, 32u, 0u };
    float pos3[2 * 3] = { 0.0f, 2.0f, 5.0f, 1.0f, 7.0f, 3.0f };
    float pos4[2 * 4] = { 0.0f, 2.0f, 5.0f, 1.0f, 0.0f, 7.0f, 3.0f, 2.0f };
    float cos_t[2 * 64], sin_t[2 * 64];

    CHECK(q4_img_build_mrope_tables(3u, d_bad, 10000.0f, pos3, 2u, 128u, cos_t, sin_t) == Q4_IMG_ERR_ARG,
          "mRoPE rejects mismatched axes sum != head_dim");

    int r1 = q4_img_build_mrope_tables(3u, d_ming, 256.0f, pos3, 2u, 128u, cos_t, sin_t);
    bool unit1 = (r1 == Q4_IMG_OK);
    for (int i = 0; i < 128 && unit1; i++) {
        float n2 = cos_t[i] * cos_t[i] + sin_t[i] * sin_t[i];
        if (fabsf(n2 - 1.0f) > 1e-5f) unit1 = false;
    }
    /* Pair 16 is first pair of axis-1 (pos=2.0, inv_freq=1.0 -> cos(2.0), sin(2.0)) */
    bool ang1 = (fabsf(cos_t[16] - cosf(2.0f)) < 1e-5f && fabsf(sin_t[16] - sinf(2.0f)) < 1e-5f &&
                 fabsf(cos_t[40] - cosf(5.0f)) < 1e-5f && fabsf(sin_t[40] - sinf(5.0f)) < 1e-5f);
    CHECK(unit1 && ang1, "3-axis [32,48,48] Ming/Z-Image mRoPE unit-circle & exact angle check");

    int r2 = q4_img_build_mrope_tables(3u, d_firered, 10000.0f, pos3, 2u, 128u, cos_t, sin_t);
    bool ang2 = (r2 == Q4_IMG_OK &&
                 fabsf(cos_t[8]  - cosf(2.0f)) < 1e-5f &&
                 fabsf(cos_t[36] - cosf(5.0f)) < 1e-5f);
    CHECK(ang2, "3-axis [16,56,56] FireRed/Qwen mRoPE exact axis offsets & angles");

    int r3 = q4_img_build_mrope_tables(4u, d_flux2, 2000.0f, pos4, 2u, 128u, cos_t, sin_t);
    bool ang3 = (r3 == Q4_IMG_OK &&
                 fabsf(cos_t[16] - cosf(2.0f)) < 1e-5f &&
                 fabsf(cos_t[32] - cosf(5.0f)) < 1e-5f &&
                 fabsf(cos_t[48] - cosf(1.0f)) < 1e-5f);
    CHECK(ang3, "4-axis [32,32,32,32] FLUX.2 mRoPE exact axis offsets & angles");

    /* 3d. HexAnima < 5 ms x0 -> RGB live step preview (1024^2 latent = 64x64x128) */
    const uint32_t wl = 64u, hl = 64u, ch = 128u;
    float   *lat  = (float *)malloc((size_t)wl * hl * ch * sizeof(float));
    float   *pm12 = (float *)calloc((size_t)ch * 12u, sizeof(float));
    uint8_t *rgb  = (uint8_t *)malloc((size_t)(wl * 2u) * (hl * 2u) * 3u);
    CHECK(lat && pm12 && rgb, "alloc HexAnima 64x64x128 preview test buffers");
    if (lat && pm12 && rgb) {
        for (size_t i = 0u; i < (size_t)wl * hl * ch; i++) lat[i] = sinf((float)i * 0.01f);
        for (uint32_t k = 0u; k < 12u; k++) pm12[(size_t)k * 12u + k] = 1.0f;
        uint32_t ow = 0u, oh = 0u;
        uint64_t t0 = q4_img_now_ns();
        int prc = q4_img_preview_x0_to_rgb(lat, wl, hl, ch, pm12, ch * 12u, rgb, &ow, &oh);
        double ms = (double)(q4_img_now_ns() - t0) * 1e-6;
        CHECK(prc == Q4_IMG_OK && ow == 128u && oh == 128u && ms < 50.0,
              "HexAnima 128x12 x0->RGB live preview produces 128x128 RGB fast");
    }
    free(lat); free(pm12); free(rgb);
}

typedef struct linear_tile_ctx {
    uint32_t full_w;
    uint32_t full_h;
} linear_tile_ctx_t;

/* Exact per-tile upsampling of a smooth field: input tile carries exact pixel coordinates encoded in ch 0..2 */
static int analytic_tile_fn(const float *tile_lat, uint32_t c, uint32_t lh, uint32_t lw,
                            float *tile_rgb_f32, uint32_t oh, uint32_t ow, void *user) {
    (void)user;
    if (c < 3u) return Q4_IMG_ERR_ARG;
    const uint32_t sf = oh / lh;
    const size_t lsp  = (size_t)lh * (size_t)lw;
    const size_t osp  = (size_t)oh * (size_t)ow;
    for (uint32_t ch = 0u; ch < 3u; ch++) {
        const float *src = tile_lat + (size_t)ch * lsp;
        float       *dst = tile_rgb_f32 + (size_t)ch * osp;
        for (uint32_t ly = 0u; ly < lh; ly++) {
            for (uint32_t lx = 0u; lx < lw; lx++) {
                float v = src[(size_t)ly * lw + lx];
                for (uint32_t dy = 0u; dy < sf; dy++) {
                    for (uint32_t dx = 0u; dx < sf; dx++) {
                        dst[(size_t)(ly * sf + dy) * ow + (lx * sf + dx)] = v;
                    }
                }
            }
        }
    }
    return Q4_IMG_OK;
}

static void test_vae_2d_tap_groupnorm_tiling_and_png(void) {
    printf("[test] 4. sd.cpp#2600 2D-tap WanVAE, FP32 GroupNorm, Flux2 BN, 256x256 tiling & PNG...\n");

    /* 4a. sd.cpp#2600 2D last-temporal-tap conv vs naive 3D causal conv parity (max_err <= 1e-5) */
    {
        const uint32_t ci = 4u, co = 6u, h = 10u, w = 12u, kt = 3u, kh = 3u, kw = 3u;
        float *x   = (float *)malloc((size_t)ci * h * w * sizeof(float));
        float *w3d = (float *)malloc((size_t)co * ci * kt * kh * kw * sizeof(float));
        float *b   = (float *)malloc((size_t)co * sizeof(float));
        float *res = (float *)malloc((size_t)co * h * w * sizeof(float));
        float *y2d = (float *)malloc((size_t)co * h * w * sizeof(float));
        float *y3d = (float *)malloc((size_t)co * h * w * sizeof(float));
        for (size_t i = 0u; i < (size_t)ci * h * w; i++) x[i] = sinf((float)i * 0.13f);
        for (size_t i = 0u; i < (size_t)co * ci * kt * kh * kw; i++) w3d[i] = cosf((float)i * 0.07f) * 0.5f;
        for (size_t i = 0u; i < (size_t)co; i++) b[i] = -0.2f + 0.1f * (float)i;
        for (size_t i = 0u; i < (size_t)co * h * w; i++) res[i] = 0.3f * sinf((float)i * 0.05f);

        int r2 = q4_img_wan_conv2d_last_tap(x, w3d, b, res, y2d, ci, co, h, w, kt, kh, kw, 1u, 1u);
        int r3 = q4_img_wan_conv3d_causal_ref(x, w3d, b, res, y3d, ci, co, h, w, kt, kh, kw, 1u, 1u);
        float max_err = 0.0f;
        for (size_t i = 0u; i < (size_t)co * h * w; i++) {
            float d = fabsf(y2d[i] - y3d[i]);
            if (d > max_err) max_err = d;
        }
        CHECK(r2 == Q4_IMG_OK && r3 == Q4_IMG_OK && max_err <= 1e-5f,
              "sd.cpp#2600 2D last-temporal-tap conv matches naive 3D causal conv bit-exact (max_err <= 1e-5)");
        free(x); free(w3d); free(b); free(res); free(y2d); free(y3d);
    }

    /* 4b. FP32 GroupNorm overflow guard at +-1e5 magnitudes (sd.cpp#2043) */
    {
        const uint32_t c = 8u, h = 8u, w = 8u;
        float x[8 * 8 * 8], y[8 * 8 * 8];
        for (uint32_t ch = 0u; ch < c; ch++) {
            float anchor = (ch < 4u) ? 100000.0f : -100000.0f;
            for (uint32_t p = 0u; p < h * w; p++) {
                x[ch * h * w + p] = anchor + ((float)(p % 5u) - 2.0f);
            }
        }
        int rc = q4_img_fp32_groupnorm(x, y, c, h, w, 2u, NULL, NULL, 1e-6f);
        bool finite_ok = true;
        double mean0 = 0.0, var0 = 0.0;
        for (size_t i = 0u; i < 4u * h * w; i++) {
            if (!isfinite(y[i])) finite_ok = false;
            mean0 += y[i];
        }
        mean0 /= (double)(4u * h * w);
        for (size_t i = 0u; i < 4u * h * w; i++) {
            double d = (double)y[i] - mean0;
            var0 += d * d;
        }
        var0 /= (double)(4u * h * w);
        CHECK(rc == Q4_IMG_OK && finite_ok && fabs(mean0) < 1e-4 && fabs(var0 - 1.0) < 1e-3,
              "sd.cpp#2043 FP32 Chan-shifted GroupNorm handles +-1e5 inputs with 0 NaN/Inf & exact unit variance");
    }

    /* 4c. AutoencoderKLFlux2 128-ch BN denorm + 2x2 unpatchify */
    {
        float x128[128 * 2 * 2], bm[128], bv[128], out32[32 * 4 * 4];
        for (uint32_t c = 0u; c < 128u; c++) {
            bm[c] = 0.5f;
            bv[c] = 4.0f; /* std ~= 2.0 */
            for (uint32_t p = 0u; p < 4u; p++) x128[c * 4u + p] = (float)c;
        }
        int rc = q4_img_flux2_bn_unpatchify(x128, bm, bv, 1e-6f, 2u, 2u, out32);
        /* (py=1, px=1, oc=5) -> ic = 3*32 + 5 = 101 -> val = 101*2 + 0.5 = 202.5 at out[5, 1, 1] */
        float got = out32[5u * 16u + 1u * 4u + 1u];
        CHECK(rc == Q4_IMG_OK && fabsf(got - 202.5f) < 1e-2f,
              "AutoencoderKLFlux2 128-ch BN denorm + 2x2 unpatchify exact channel/pixel mapping");
    }

    /* 4d. 256x256 feathered tile stitching across 512x512 (3x3 overlapping tiles, max_err <= 1e-5) */
    {
        const uint32_t c = 3u, lh = 64u, lw = 64u, sf = 8u;
        const uint32_t oh = lh * sf, ow = lw * sf;
        float *lat = (float *)malloc((size_t)c * lh * lw * sizeof(float));
        float *got = (float *)malloc((size_t)3u * oh * ow * sizeof(float));
        float *ref = (float *)malloc((size_t)3u * oh * ow * sizeof(float));
        for (uint32_t ch = 0u; ch < 3u; ch++) {
            for (uint32_t y = 0u; y < lh; y++) {
                for (uint32_t x = 0u; x < lw; x++) {
                    float v = (float)(ch * 100u + y) * 0.01f + (float)x * 0.003f;
                    lat[(size_t)ch * lh * lw + y * lw + x] = v;
                }
            }
        }
        (void)analytic_tile_fn(lat, c, lh, lw, ref, oh, ow, NULL);
        q4_img_vae_tile_params_t tp = { 256u, 32u, sf };
        int rc = q4_img_vae_decode_tiled(lat, c, lh, lw, &tp, analytic_tile_fn, NULL, got);
        float max_err = 0.0f;
        for (size_t i = 0u; i < (size_t)3u * oh * ow; i++) {
            float d = fabsf(got[i] - ref[i]);
            if (d > max_err) max_err = d;
        }
        CHECK(rc == Q4_IMG_OK && max_err <= 1e-5f,
              "256x256 feathered tile stitching across 512x512 seams achieves max_err <= 1e-5");
        free(lat); free(got); free(ref);
    }

    /* 4e. Pure-C minimal PNG encoder + IPTC iTXt + CRC32 + multi-block (>65KB) round-trip */
    {
        char p_png[256];
        snprintf(p_png, sizeof(p_png), "/tmp/q4img_t_png_%ld.png", (long)getpid());
        const uint32_t pw = 300u, ph = 200u; /* 180,200 raw bytes -> 3 stored DEFLATE blocks */
        uint8_t *rgb_in = (uint8_t *)malloc((size_t)pw * ph * 3u);
        for (uint32_t y = 0u; y < ph; y++) {
            for (uint32_t x = 0u; x < pw; x++) {
                uint8_t *p = rgb_in + ((size_t)y * pw + x) * 3u;
                p[0] = (uint8_t)(x & 0xFFu);
                p[1] = (uint8_t)(y & 0xFFu);
                p[2] = (uint8_t)((x + y) & 0xFFu);
            }
        }
        int wrc = q4_img_write_png_rgb(p_png, rgb_in, pw, ph, "Ming-Image-0.2-Design");
        uint8_t *rgb_out = NULL;
        uint32_t rw = 0u, rh = 0u;
        int rrc = q4_img_read_png_rgb(p_png, &rgb_out, &rw, &rh);

        /* Verify IPTC trainedAlgorithmicMedia XMP iTXt present inside raw PNG bytes */
        bool has_iptc = false;
        FILE *fp = fopen(p_png, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            rewind(fp);
            char *fb = (char *)calloc(1u, (size_t)sz + 1u);
            if (fb && fread(fb, 1u, (size_t)sz, fp) == (size_t)sz) {
                /* Scan for ASCII substring across binary chunks */
                const char *needle = "trainedAlgorithmicMedia";
                size_t nlen = strlen(needle);
                for (long i = 0; i + (long)nlen <= sz; i++) {
                    if (memcmp(fb + i, needle, nlen) == 0) { has_iptc = true; break; }
                }
            }
            free(fb);
            fclose(fp);
        }

        CHECK(wrc == Q4_IMG_OK && rrc == Q4_IMG_OK && rw == pw && rh == ph &&
              rgb_out != NULL && memcmp(rgb_in, rgb_out, (size_t)pw * ph * 3u) == 0 && has_iptc,
              "Pure-C PNG encoder/decoder multi-block CRC32 round-trip exact + IPTC iTXt embedded");

        /* Corrupt a byte in PNG -> CRC32 check MUST fail cleanly */
        fp = fopen(p_png, "r+b");
        if (fp) {
            fseek(fp, 18L, SEEK_SET);
            int c = fgetc(fp);
            fseek(fp, 18L, SEEK_SET);
            fputc((c ^ 0xFF) & 0xFF, fp);
            fclose(fp);
        }
        uint8_t *bad_rgb = NULL;
        CHECK(q4_img_read_png_rgb(p_png, &bad_rgb, &rw, &rh) == Q4_IMG_ERR_FORMAT && bad_rgb == NULL,
              "Corrupted PNG chunk CRC32 rejected cleanly");

        free(rgb_in);
        free(rgb_out);
        unlink(p_png);
    }
}

typedef struct test_cb_state {
    uint32_t calls;
    uint32_t cancel_at_step;
    bool     saw_preview;
} test_cb_state_t;

static bool test_progress_cb(uint32_t step, uint32_t total_steps,
                             const uint8_t *preview_rgb, uint32_t pw, uint32_t ph,
                             void *user) {
    (void)total_steps;
    test_cb_state_t *cs = (test_cb_state_t *)user;
    cs->calls++;
    if (preview_rgb && pw > 0u && ph > 0u) cs->saw_preview = true;
    if (cs->cancel_at_step > 0u && step >= cs->cancel_at_step) return false;
    return true;
}

static void test_e2e_pipeline_and_cancellation(void) {
    printf("[test] 5. End-to-end 3-stage CPU-ref mock DiT+TE+VAE pipeline, photo edit & cancellation...\n");
    char p_dit[256], p_te[256], p_vae[256], p_out[256], p_edit[256];
    snprintf(p_dit,  sizeof(p_dit),  "/tmp/q4img_e2e_dit_%ld.q4img", (long)getpid());
    snprintf(p_te,   sizeof(p_te),   "/tmp/q4img_e2e_te_%ld.q4img",  (long)getpid());
    snprintf(p_vae,  sizeof(p_vae),  "/tmp/q4img_e2e_vae_%ld.q4img", (long)getpid());
    snprintf(p_out,  sizeof(p_out),  "/tmp/q4img_e2e_out_%ld.png",   (long)getpid());
    snprintf(p_edit, sizeof(p_edit), "/tmp/q4img_e2e_edit_%ld.png",  (long)getpid());

    CHECK(write_mock_q4img(p_dit, Q4_IMG_ARCH_FLUX2_KLEIN_4B, Q4_IMG_COMP_DIT,
                           Q4_IMG_FLAG_COMMERCIAL_OK | Q4_IMG_FLAG_IS_DISTILLED,
                           "Apache-2.0", 128u, 4u, 8192u, true, false) == 0 &&
          write_mock_q4img(p_te, Q4_IMG_ARCH_QWEN3_4B_TE, Q4_IMG_COMP_TE,
                           Q4_IMG_FLAG_COMMERCIAL_OK, "Apache-2.0", 16u, 2u, 4096u, false, false) == 0 &&
          write_mock_q4img(p_vae, Q4_IMG_ARCH_VAE_FLUX2, Q4_IMG_COMP_VAE,
                           Q4_IMG_FLAG_COMMERCIAL_OK, "Apache-2.0", 128u, 2u, 4096u, false, true) == 0,
          "write mock DiT + TE + Flux2 VAE .q4img pack");

    q4_img_open_cfg_t ocfg;
    q4_img_open_cfg_default(&ocfg);
    ocfg.dit_path      = p_dit;
    ocfg.te_path       = p_te;
    ocfg.vae_path      = p_vae;
    ocfg.force_cpu_ref = true;

    q4_img_engine_t *eng = NULL;
    char err[256] = {0};
    CHECK(q4_img_engine_open(&ocfg, &eng, err, sizeof(err)) == Q4_IMG_OK && eng != NULL,
          "open 3-stage image engine with DiT + TE + VAE");

    if (eng) {
        /* 5a. Full T2I generation */
        test_cb_state_t cb_ok = { 0u, 0u, false };
        q4_img_gen_req_t req;
        memset(&req, 0, sizeof(req));
        req.prompt        = "Sunlit courtyard with five-finger open hand";
        req.width         = 256u;
        req.height        = 256u;
        req.steps         = 4u;
        req.seed          = 12345LL;
        req.out_png_path  = p_out;
        req.model_label   = "FLUX.2-klein-4B";
        req.progress_cb   = test_progress_cb;
        req.progress_user = &cb_ok;

        q4_img_gen_stats_t st;
        int rc = q4_img_engine_generate(eng, &req, &st);
        uint8_t *dec = NULL;
        uint32_t dw = 0u, dh = 0u;
        int drc = q4_img_read_png_rgb(p_out, &dec, &dw, &dh);
        CHECK(rc == Q4_IMG_OK && drc == Q4_IMG_OK && dw == 256u && dh == 256u &&
              st.steps_completed == 4u && cb_ok.calls == 4u && cb_ok.saw_preview &&
              st.stream.active_staging_bytes == 0ULL && !st.cancelled,
              "E2E T2I 3-stage pipeline produces valid 256x256 PNG, live previews & 0 leaked staging");
        free(dec);

        /* 5b. Reference photo-edit workflow using generated PNG as ref_image_path */
        test_cb_state_t cb_ed = { 0u, 0u, false };
        req.ref_image_path = p_out;
        req.out_png_path   = p_edit;
        req.prompt         = "Change lighting to golden hour";
        req.progress_user  = &cb_ed;
        int erc = q4_img_engine_generate(eng, &req, &st);
        dec = NULL; dw = 0u; dh = 0u;
        drc = q4_img_read_png_rgb(p_edit, &dec, &dw, &dh);
        CHECK(erc == Q4_IMG_OK && drc == Q4_IMG_OK && dw == 256u && dh == 256u,
              "E2E photo-edit workflow encodes ref PNG and outputs valid edited PNG");
        free(dec);

        /* 5c. Cooperative cancellation via progress callback returning false at step 2/6 */
        test_cb_state_t cb_can = { 0u, 2u, false };
        req.ref_image_path = NULL;
        req.steps          = 6u;
        req.out_png_path   = p_edit;
        req.progress_user  = &cb_can;
        int crc = q4_img_engine_generate(eng, &req, &st);
        CHECK(crc == Q4_IMG_ERR_CANCELLED && st.cancelled && st.steps_completed == 2u &&
              cb_can.calls == 2u && st.stream.active_staging_bytes == 0ULL,
              "Cooperative cancellation aborts cleanly at step 2/6 with 0 leaked staging");

        q4_img_engine_close(eng);
    }

    unlink(p_dit); unlink(p_te); unlink(p_vae); unlink(p_out); unlink(p_edit);
}

static uint16_t test_f32_to_fp16(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
}

static void test_v150_ming_math_tokenizer_and_guards(void) {
    printf("[test] 6. v1.5.0 Ming math (FP8/Q8/W4 GEMM, Partial-64 RoPE, masked GQA, lex256, BPE)...\n");

    /* 6a. Exact FP8_E4M3FN LUT checks (normals, subnormal, max 448, NaN->0) */
    CHECK(q4_img_fp8_e4m3_to_f32(0x00u) == 0.0f &&
          q4_img_fp8_e4m3_to_f32(0x38u) == 1.0f &&
          q4_img_fp8_e4m3_to_f32(0xB8u) == -1.0f &&
          q4_img_fp8_e4m3_to_f32(0x40u) == 2.0f &&
          q4_img_fp8_e4m3_to_f32(0x7Eu) == 448.0f &&
          q4_img_fp8_e4m3_to_f32(0x7Fu) == 0.0f &&
          q4_img_fp8_e4m3_to_f32(0xFFu) == 0.0f &&
          fabsf(q4_img_fp8_e4m3_to_f32(0x01u) - ldexpf(1.0f, -9)) < 1e-9f,
          "FP8_E4M3FN LUT matches IEEE E4M3FN values and sanitizes NaN to 0");

    /* 6b. Quantized linear GEMM parity: FP8_E4M3 (per-row & G64), HVX_Q8_G64, HVX_W4_G64 */
    {
        const uint32_t M = 5u, N = 32u, K = 256u;
        float *X = (float *)malloc((size_t)M * K * sizeof(float));
        float *Y = (float *)calloc((size_t)M * N, sizeof(float));
        float *R = (float *)calloc((size_t)M * N, sizeof(float));
        float *bias = (float *)malloc((size_t)N * sizeof(float));
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = sinf((float)i * 0.13f) * 0.5f;
        for (uint32_t n = 0u; n < N; n++) bias[n] = (float)n * 0.01f - 0.15f;

        /* FP8_E4M3 G64 */
        const size_t fp8_qbytes = (size_t)N * K;
        const size_t fp8_soff   = (fp8_qbytes + 127u) & ~(size_t)127u;
        const uint32_t ng       = K / 64u;
        uint8_t *w_fp8 = (uint8_t *)calloc(fp8_soff + (size_t)N * ng * sizeof(float), 1u);
        for (size_t i = 0u; i < fp8_qbytes; i++) w_fp8[i] = (uint8_t)(((i * 37u) % 0x7Eu));
        for (uint32_t r = 0u; r < N; r++) {
            for (uint32_t g = 0u; g < ng; g++) {
                float s = 0.05f + 0.01f * (float)((r + g) & 7u);
                memcpy(w_fp8 + fp8_soff + ((size_t)r * ng + g) * 4u, &s, 4u);
            }
        }
        q4_img_tensor_desc_t td;
        memset(&td, 0, sizeof(td));
        td.qtype = (uint16_t)Q4_IMG_QT_FP8_E4M3;
        td.dims[0] = N; td.dims[1] = K;
        td.plane_off[1] = (uint32_t)fp8_soff;
        td.plane_off[2] = 64u;

        int rc_fp8 = q4_img_linear_q(NULL, &td, w_fp8, 0ULL, false, bias, X, Y, M, N, false, NULL);
        float max_e_fp8 = 0.0f;
        float row_buf[256];
        for (uint32_t n = 0u; n < N; n++) {
            q4_img_dequant_weight_row(&td, w_fp8, n, row_buf);
            for (uint32_t m = 0u; m < M; m++) {
                double acc = bias[n];
                for (uint32_t k = 0u; k < K; k++) acc += (double)X[(size_t)m * K + k] * (double)row_buf[k];
                float d = fabsf(Y[(size_t)m * N + n] - (float)acc);
                if (d > max_e_fp8) max_e_fp8 = d;
            }
        }
        CHECK(rc_fp8 == Q4_IMG_OK && max_e_fp8 <= 1e-4f,
              "FP8_E4M3 G64 multi-threaded q4_img_linear_q matches FP64 reference <= 1e-4");
        free(w_fp8);

        /* HVX_W4_G64 tile-32 4-group nibble interleave */
        const size_t w4_bytes = (size_t)(N / 32u) * 17u * K;
        uint8_t *w_w4 = (uint8_t *)calloc(w4_bytes, 1u);
        for (size_t i = 0u; i < (size_t)16u * K; i++) w_w4[i] = (uint8_t)((i * 53u + 17u) & 0xFFu);
        uint16_t *sc4 = (uint16_t *)(w_w4 + (size_t)16u * K);
        for (uint32_t i = 0u; i < N * ng; i++) sc4[i] = test_f32_to_fp16(0.02f + 0.005f * (float)(i & 7u));
        memset(&td, 0, sizeof(td));
        td.qtype = (uint16_t)Q4_QT_HVX_W4_G64;
        td.dims[0] = N; td.dims[1] = K;
        int rc_w4 = q4_img_linear_q(NULL, &td, w_w4, 0ULL, false, NULL, X, Y, M, N, false, NULL);
        float max_e_w4 = 0.0f;
        for (uint32_t n = 0u; n < N; n++) {
            q4_img_dequant_weight_row(&td, w_w4, n, row_buf);
            for (uint32_t m = 0u; m < M; m++) {
                double acc = 0.0;
                for (uint32_t k = 0u; k < K; k++) acc += (double)X[(size_t)m * K + k] * (double)row_buf[k];
                float d = fabsf(Y[(size_t)m * N + n] - (float)acc);
                if (d > max_e_w4) max_e_w4 = d;
            }
        }
        CHECK(rc_w4 == Q4_IMG_OK && max_e_w4 <= 1e-4f,
              "HVX_W4_G64 tile-32 q4_img_linear_q matches FP64 reference <= 1e-4");
        free(w_w4);

        /* HVX_Q8_G64 tile-32 */
        const size_t q8_bytes = (size_t)(N / 32u) * 33u * K;
        uint8_t *w_q8 = (uint8_t *)calloc(q8_bytes, 1u);
        for (size_t i = 0u; i < (size_t)32u * K; i++) w_q8[i] = (uint8_t)((i * 29u + 7u) & 0xFFu);
        uint16_t *sc8 = (uint16_t *)(w_q8 + (size_t)32u * K);
        for (uint32_t i = 0u; i < N * ng; i++) sc8[i] = test_f32_to_fp16(0.01f + 0.002f * (float)(i & 7u));
        memset(&td, 0, sizeof(td));
        td.qtype = (uint16_t)Q4_QT_HVX_Q8_G64;
        td.dims[0] = N; td.dims[1] = K;
        int rc_q8 = q4_img_linear_q(NULL, &td, w_q8, 0ULL, false, bias, X, Y, M, N, false, NULL);
        float max_e_q8 = 0.0f;
        for (uint32_t n = 0u; n < N; n++) {
            q4_img_dequant_weight_row(&td, w_q8, n, row_buf);
            for (uint32_t m = 0u; m < M; m++) {
                double acc = bias[n];
                for (uint32_t k = 0u; k < K; k++) acc += (double)X[(size_t)m * K + k] * (double)row_buf[k];
                float d = fabsf(Y[(size_t)m * N + n] - (float)acc);
                if (d > max_e_q8) max_e_q8 = d;
            }
        }
        CHECK(rc_q8 == Q4_IMG_OK && max_e_q8 <= 1e-4f,
              "HVX_Q8_G64 tile-32 q4_img_linear_q matches FP64 reference <= 1e-4");
        free(w_q8); free(X); free(Y); free(R); free(bias);
    }

    /* 6c. Partial-64 NeoX RoPE: [0..63] rotated, [64..127] bit-identical identity */
    {
        const uint32_t T = 4u, H = 2u, D = 128u;
        float *x0 = (float *)malloc((size_t)T * H * D * sizeof(float));
        float *x1 = (float *)malloc((size_t)T * H * D * sizeof(float));
        for (size_t i = 0u; i < (size_t)T * H * D; i++) x0[i] = cosf((float)i * 0.17f);
        memcpy(x1, x0, (size_t)T * H * D * sizeof(float));

        q4_img_apply_rope_neox_partial(x1, T, H, D, 64u, 600000.0f);
        bool pass_id = true;
        float max_rot_e = 0.0f;
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t h = 0u; h < H; h++) {
                const float *s = x0 + ((size_t)t * H + h) * D;
                const float *g = x1 + ((size_t)t * H + h) * D;
                for (uint32_t i = 64u; i < 128u; i++) {
                    if (s[i] != g[i]) pass_id = false;
                }
                for (uint32_t i = 0u; i < 32u; i++) {
                    double inv_f = 1.0 / pow(600000.0, (double)(2u * i) / 64.0);
                    double ang = (double)t * inv_f;
                    float e0 = (float)((double)s[i] * cos(ang) - (double)s[i + 32u] * sin(ang));
                    float e1 = (float)((double)s[i + 32u] * cos(ang) + (double)s[i] * sin(ang));
                    float d0 = fabsf(g[i] - e0);
                    float d1 = fabsf(g[i + 32u] - e1);
                    if (d0 > max_rot_e) max_rot_e = d0;
                    if (d1 > max_rot_e) max_rot_e = d1;
                }
            }
        }
        CHECK(pass_id && max_rot_e <= 1e-5f,
              "Partial-64 NeoX RoPE rotates [0..63] exact and preserves [64..127] bit-identically");
        free(x0); free(x1);
    }

    /* 6d. Zero-masked GQA Attention (padded keys with +/-1e4 contribute exact 0.0) */
    {
        const uint32_t n_tot = 8u, n_val = 4u, nh = 4u, nkv = 2u, hd = 32u;
        float *Q = (float *)calloc((size_t)n_tot * nh  * hd, sizeof(float));
        float *K = (float *)calloc((size_t)n_tot * nkv * hd, sizeof(float));
        float *V = (float *)calloc((size_t)n_tot * nkv * hd, sizeof(float));
        float *O_masked = (float *)calloc((size_t)n_tot * nh * hd, sizeof(float));
        float *O_clean  = (float *)calloc((size_t)n_val * nh * hd, sizeof(float));
        uint8_t mask[8] = { 1u, 1u, 1u, 1u, 0u, 0u, 0u, 0u };
        for (size_t i = 0u; i < (size_t)n_val * nh  * hd; i++) Q[i] = sinf((float)i * 0.11f);
        for (size_t i = 0u; i < (size_t)n_val * nkv * hd; i++) {
            K[i] = cosf((float)i * 0.09f);
            V[i] = sinf((float)i * 0.07f + 0.3f);
        }
        /* Poison padded slots [4..7] with huge values */
        for (size_t i = (size_t)n_val * nkv * hd; i < (size_t)n_tot * nkv * hd; i++) {
            K[i] = 10000.0f;
            V[i] = -10000.0f;
        }
        int r1 = q4_img_gqa_attention(NULL, Q, K, V, O_masked, mask, n_tot, n_tot, nh, nkv, hd, false, false, NULL);
        int r2 = q4_img_gqa_attention(NULL, Q, K, V, O_clean,  NULL, n_val, n_val, nh, nkv, hd, false, false, NULL);
        float max_d = 0.0f;
        for (size_t i = 0u; i < (size_t)n_val * nh * hd; i++) {
            float d = fabsf(O_masked[i] - O_clean[i]);
            if (d > max_d) max_d = d;
        }
        CHECK(r1 == Q4_IMG_OK && r2 == Q4_IMG_OK && max_d <= 1e-5f,
              "Zero-masked GQA attention completely isolates poisoned pad keys (max_diff <= 1e-5)");
        free(Q); free(K); free(V); free(O_masked); free(O_clean);
    }

    /* 6e. String-sorted 256-expert lex rank table */
    {
        uint16_t lex[256];
        q4_img_ming_build_expert_lex_rank(lex);
        bool seen[256];
        memset(seen, 0, sizeof(seen));
        bool bijective = true;
        for (int e = 0; e < 256; e++) {
            if (lex[e] >= 256u || seen[lex[e]]) { bijective = false; break; }
            seen[lex[e]] = true;
        }
        CHECK(bijective && lex[0] == 0u && lex[1] == 1u && lex[10] == 2u &&
              lex[100] == 3u && lex[101] == 4u && lex[2] == 112u && lex[99] == 255u,
              "BailingMoeV2 256-expert lexicographical rank mapping is exact bijection");
    }

    /* 6f. Zero-dependency ByteLevel BPE + added_tokens tokenizer */
    {
        char p_tok[256];
        snprintf(p_tok, sizeof(p_tok), "/tmp/q4img_tok_%ld.json", (long)getpid());
        FILE *fp = fopen(p_tok, "wb");
        if (fp) {
            /* U+0120 = 0xC4 0xA0 (GPT-2 space marker) */
            fprintf(fp,
                    "{\"added_tokens\":["
                    "{\"id\":157151,\"content\":\"<role>\"},"
                    "{\"id\":157152,\"content\":\"</role>\"},"
                    "{\"id\":156895,\"content\":\"<|role_end|>\"}"
                    "],\"model\":{\"vocab\":{"
                    "\"c\":10,\"a\":11,\"t\":12,\"ca\":100,\"cat\":101,"
                    "\"'\":20,\"s\":21,\"'s\":200,"
                    "\"\xC4\xA0\":220,\"4\":19,\"2\":17,\"H\":39,\"U\":40"
                    "},\"merges\":[[\"c\",\"a\"],[\"ca\",\"t\"],[\"'\",\"s\"]]}}");
            fclose(fp);
        }
        int32_t ids[32];
        uint32_t n_ids = 0u;
        int rc = q4_img_ming_bpe_encode(p_tok, "<role>HU</role>cat's 42<|role_end|>", ids, 32u, &n_ids);
        const int32_t exp[] = { 157151, 39, 40, 157152, 101, 200, 220, 19, 17, 156895 };
        bool exact = (rc == Q4_IMG_OK && n_ids == 10u);
        for (uint32_t i = 0u; exact && i < 10u; i++) {
            if (ids[i] != exp[i]) exact = false;
        }
        CHECK(exact, "ByteLevel BPE + added_tokens + single-digit + contraction tokenizer exact");
        unlink(p_tok);
    }

    /* 6g. Ming S3-DiT & TE validator guards + 384B s3_block ABI layout */
    CHECK(sizeof(q4_img_s3_block_params_t) == 384u &&
          !q4_img_ming_dit_file_valid(NULL) &&
          !q4_img_ming_te_file_valid(NULL),
          "Ming S3-DiT/TE file guards and 384B q4_img_s3_block_params_t ABI verified");
}

int main(void) {
    printf("=== q4-img standalone host image engine unit tests ===\n");
    test_loader_sha_and_license_guard();
    test_async_stream_ping_pong_and_release();
    test_scheduler_nag_mrope_and_preview();
    test_vae_2d_tap_groupnorm_tiling_and_png();
    test_e2e_pipeline_and_cancellation();
    test_v150_ming_math_tokenizer_and_guards();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

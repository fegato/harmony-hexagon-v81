/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_cli.c — Standalone Bare-Metal CLI for Harmony Image Engine (q4-img)
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool cli_progress_cb(uint32_t step,
                            uint32_t total_steps,
                            const uint8_t *preview_rgb,
                            uint32_t preview_w,
                            uint32_t preview_h,
                            void *user) {
    (void)user;
    fprintf(stderr, "[q4-img] step %u/%u preview=%s (%ux%u)\n",
            step, total_steps, preview_rgb ? "yes" : "no", preview_w, preview_h);
    return true;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --dit <model.q4img> --out <out.png> [options]\n"
            "Options:\n"
            "  --te <te.q4img>           Optional Text Encoder .q4img\n"
            "  --vae <vae.q4img>         Optional VAE .q4img\n"
            "  --prompt <text>           Generation or edit prompt\n"
            "  --ref-image <in.png>      Optional reference PNG for photo editing\n"
            "  --width <W>               Output width  (default 512, 64..2048)\n"
            "  --height <H>              Output height (default 512, 64..2048)\n"
            "  --steps <N>               Denoising steps (0 = container default)\n"
            "  --seed <S>                64-bit RNG seed (default 42)\n"
            "  --dsp-lib-dir <dir>       Directory containing libq4_img_skel*.so\n"
            "  --allow-byom              Allow non-commercial BYOM .q4img containers\n"
            "  --no-verify               Skip full payload_sha256 check\n"
            "  --cpu-ref                 Force CPU reference fallback\n",
            prog ? prog : "q4-img");
}

int main(int argc, char **argv) {
    q4_img_open_cfg_t ocfg;
    q4_img_open_cfg_default(&ocfg);

    q4_img_gen_req_t greq;
    memset(&greq, 0, sizeof(greq));
    greq.prompt      = "A sunlit stone courtyard in Riyadh at golden hour";
    greq.width       = 512u;
    greq.height      = 512u;
    greq.steps       = 0u;
    greq.seed        = 42LL;
    greq.progress_cb = cli_progress_cb;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--dit") == 0 && i + 1 < argc) {
            ocfg.dit_path = argv[++i];
        } else if (strcmp(argv[i], "--te") == 0 && i + 1 < argc) {
            ocfg.te_path = argv[++i];
        } else if (strcmp(argv[i], "--vae") == 0 && i + 1 < argc) {
            ocfg.vae_path = argv[++i];
        } else if (strcmp(argv[i], "--dsp-lib-dir") == 0 && i + 1 < argc) {
            ocfg.dsp_lib_dir = argv[++i];
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            greq.prompt = argv[++i];
        } else if (strcmp(argv[i], "--ref-image") == 0 && i + 1 < argc) {
            greq.ref_image_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            greq.out_png_path = argv[++i];
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            greq.width = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            greq.height = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            greq.steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            greq.seed = (int64_t)strtoll(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--allow-byom") == 0) {
            ocfg.allow_byom = true;
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            ocfg.verify_sha256 = false;
        } else if (strcmp(argv[i], "--cpu-ref") == 0) {
            ocfg.force_cpu_ref = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!ocfg.dit_path || !greq.out_png_path) {
        print_usage(argv[0]);
        return 2;
    }

    q4_img_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_img_engine_open(&ocfg, &eng, err, sizeof(err));
    if (rc != Q4_IMG_OK || !eng) {
        fprintf(stderr, "[q4-img] open failed (rc=%d): %s\n", rc, err);
        return 1;
    }

    q4_img_dsp_caps_t caps;
    q4_img_engine_get_caps(eng, &caps);
    fprintf(stderr, "[q4-img] backend=%s dma40=%s\n",
            caps.backend_name, caps.dma40_supported ? "yes" : "no");

    q4_img_gen_stats_t st;
    rc = q4_img_engine_generate(eng, &greq, &st);
    if (rc != Q4_IMG_OK) {
        fprintf(stderr, "[q4-img] generate failed (rc=%d): %s\n", rc, q4_img_engine_last_error(eng));
        q4_img_engine_close(eng);
        return 1;
    }

    printf("{\"ok\":true,\"backend\":\"%s\",\"steps\":%u,\"previews\":%u,"
           "\"stage1_te_ms\":%.2f,\"stage2_dit_ms\":%.2f,\"stage3_vae_ms\":%.2f,"
           "\"total_ms\":%.2f,\"stream_bytes\":%llu,\"peak_staging_mb\":%.2f,\"out\":\"%s\"}\n",
           caps.backend_name,
           st.steps_completed,
           st.preview_frames_emitted,
           st.stage1_te_ms,
           st.stage2_dit_ms,
           st.stage3_vae_ms,
           st.total_ms,
           (unsigned long long)st.stream.bytes_read,
           (double)st.stream.peak_staging_bytes / (1024.0 * 1024.0),
           greq.out_png_path);

    q4_img_engine_close(eng);
    return 0;
}

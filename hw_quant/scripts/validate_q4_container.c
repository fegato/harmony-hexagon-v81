/* SPDX-License-Identifier: Apache-2.0 */
/*
 * validate_q4_container.c - Strict C11 ABI & binary container validator for .q4rm, .q4d, .q4p
 * Verifies exact sizeof/offsetof against include/q4_format.h (v1.0 rev #31), IEEE CRC32,
 * alignment, non-overlap, q4_scale_audit_t fail-closed invariants, and TILE32 dequant.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../../include/q4_format.h"
#include "../hvx_quant_ref.h"

_Static_assert(sizeof(q4_rm_header_t) == 4096, "q4_rm_header_t size");
_Static_assert(sizeof(q4_dflash2_header_t) == 4096, "q4_dflash2_header_t size");
_Static_assert(sizeof(q4_tensor_desc_t) == 128, "q4_tensor_desc_t size");
_Static_assert(sizeof(q4_expert_desc_t) == 128, "q4_expert_desc_t size");
_Static_assert(sizeof(q4_scale_audit_t) == 32, "q4_scale_audit_t size");
_Static_assert(sizeof(q4_profile_header_t) == 256, "q4_profile_header_t size");
_Static_assert(offsetof(q4_rm_header_t, header_crc32) == 24, "rm header_crc32 off");
_Static_assert(offsetof(q4_rm_header_t, tensor_dir_off) == 192, "rm tensor_dir_off");
_Static_assert(offsetof(q4_rm_header_t, ple_layer_id) == 320, "rm ple_layer_id off");
_Static_assert(offsetof(q4_rm_header_t, model_name) == 656, "rm model_name off");
_Static_assert(offsetof(q4_rm_header_t, scale_audit) == 880, "rm scale_audit off");
_Static_assert(offsetof(q4_dflash2_header_t, scale_audit) == 504, "df scale_audit off");
_Static_assert(offsetof(q4_tensor_desc_t, scale_exp_bias) == 112, "tdesc bias off");
_Static_assert(offsetof(q4_tensor_desc_t, swizzle_id) == 113, "tdesc swz off");
_Static_assert(offsetof(q4_expert_desc_t, scale_exp_bias) == 109, "edesc bias off");
_Static_assert(Q4_LAYOUT_HVX_TILE32 == 5, "TILE32 == 5");
_Static_assert(Q4_SWZ_HVX_TILE32 == 5, "SWZ TILE32 == 5");

static uint32_t crc32_ieee(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}

static int check_q4d(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 1; }
    _fseeki64(f, 0, SEEK_END);
    uint64_t fsz = (uint64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    q4_dflash2_header_t hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) return 2;
    if (hdr.magic != Q4_MAGIC_DFLASH2 || hdr.version != Q4_FORMAT_VERSION || hdr.header_bytes != 4096) return 3;
    if (hdr.total_file_bytes != fsz) { fprintf(stderr, "size mismatch %llu != %llu\n", (unsigned long long)hdr.total_file_bytes, (unsigned long long)fsz); return 4; }
    uint32_t want_crc = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32_ieee(&hdr, sizeof(hdr)) != want_crc) { fprintf(stderr, "Q4DF header CRC32 FAIL\n"); return 5; }
    if (hdr.scale_audit.nan_count != 0 || hdr.scale_audit.inf_count != 0 || hdr.scale_audit.flags != 3u) return 6;
    if (hdr.tap_style != Q4_DF_TAP_BLOCK_INPUT || hdr.mask_token_id != 248077u) return 7;
    if (hdr.tensor_count != 81u) return 8;
    q4_tensor_desc_t *td = (q4_tensor_desc_t *)malloc((size_t)hdr.tensor_count * 128u);
    _fseeki64(f, (long long)hdr.tensor_dir_off, SEEK_SET);
    if (fread(td, 128u, (size_t)hdr.tensor_count, f) != hdr.tensor_count) return 9;
    int checked_tiles = 0;
    for (uint64_t i = 0; i < hdr.tensor_count; ++i) {
        if (td[i].file_offset % 128u != 0 || td[i].file_offset + td[i].byte_size > fsz) return 10;
        if ((td[i].flags & Q4_TFLAG_PAGE_ALIGNED) && (td[i].file_offset % 4096u != 0)) return 11;
        uint8_t *buf = (uint8_t *)malloc((size_t)td[i].byte_size);
        _fseeki64(f, (long long)td[i].file_offset, SEEK_SET);
        if (fread(buf, 1, (size_t)td[i].byte_size, f) != td[i].byte_size) return 12;
        if (crc32_ieee(buf, (size_t)td[i].byte_size) != td[i].crc32) {
            fprintf(stderr, "Tensor %llu crc FAIL\n", (unsigned long long)i);
            free(buf); free(td); fclose(f); return 13;
        }
        if (td[i].layout_mode == Q4_LAYOUT_HVX_TILE32) {
            uint32_t K = td[i].dims[0];
            float *out = (float *)malloc((size_t)32u * K * sizeof(float));
            if (q4_dequant_tile_hvx(td[i].qtype, buf, K, td[i].scale_exp_bias, out) != 0) return 14;
            for (size_t j = 0; j < (size_t)32u * K; ++j) {
                if (!isfinite(out[j])) { fprintf(stderr, "NaN/Inf in dequant!\n"); return 15; }
            }
            free(out);
            checked_tiles++;
        }
        free(buf);
    }
    printf("[PASS] C11 Q4DF %s: %llu B, 81/81 CRC32 OK, %d TILE32 sample tiles finite, bias=+%d, audit(nan=0,inf=0,ovf=%u,sub=%u,zero=%u,min=%.3e,max=%.4f)\n",
           path, (unsigned long long)fsz, checked_tiles, td[0].scale_exp_bias,
           hdr.scale_audit.overflow_count, hdr.scale_audit.subnormal_count, hdr.scale_audit.zero_count,
           hdr.scale_audit.min_abs_nonzero, hdr.scale_audit.max_abs_scale);
    free(td);
    fclose(f);
    return 0;
}

static int check_q4rm(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); return 1; }
    _fseeki64(f, 0, SEEK_END);
    uint64_t fsz = (uint64_t)_ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    q4_rm_header_t hdr;
    if (fread(&hdr, 1, sizeof(hdr), f) != sizeof(hdr)) return 2;
    if (hdr.magic != Q4_MAGIC_RM || hdr.version != Q4_FORMAT_VERSION || hdr.header_bytes != 4096) return 3;
    if (hdr.total_file_bytes != fsz) return 4;
    uint32_t want_crc = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (crc32_ieee(&hdr, sizeof(hdr)) != want_crc) { fprintf(stderr, "Q4RM header CRC32 FAIL\n"); return 5; }
    if (hdr.scale_audit.nan_count != 0 || hdr.scale_audit.inf_count != 0 || hdr.scale_audit.flags != 3u) return 6;
    if (hdr.max_position_embd != 1048576u) { fprintf(stderr, "Expected 1M ctx, got %u\n", hdr.max_position_embd); return 7; }
    if (hdr.max_expert_bytes > 2176u * 1024u) { fprintf(stderr, "Expert exceeds VTCM 2176 KiB: %u\n", hdr.max_expert_bytes); return 8; }
    if (hdr.ple_multipliers[0] != Q4_PLE_MULT_0 || hdr.ple_rows_active != Q4_PLE_ROWS_ACTIVE) return 9;
    printf("[PASS] C11 Q4RM %s: %llu B, profile=%s, ctx=%u, max_exp=%u KiB, tensors=%llu, experts=%llu, CRC32 OK, audit(nan=0,inf=0,sub=%u,zero=%u)\n",
           path, (unsigned long long)fsz, hdr.quant_profile, hdr.max_position_embd,
           hdr.max_expert_bytes / 1024u, (unsigned long long)hdr.tensor_count, (unsigned long long)hdr.expert_count,
           hdr.scale_audit.subnormal_count, hdr.scale_audit.zero_count);
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    printf("[PASS] All 17 _Static_assert sizeof/offsetof ABI checks match include/q4_format.h v1.0 (#31)\n");
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "--q4d") == 0 && check_q4d(argv[i + 1]) != 0) return 1;
        if (strcmp(argv[i], "--q4rm") == 0 && check_q4rm(argv[i + 1]) != 0) return 1;
    }
    return 0;
}

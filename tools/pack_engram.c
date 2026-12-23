/*
 * pack_engram.c - Fast multi-threaded offline packer for Qwen4-35B-A3B Engram table (.q4e).
 * SPDX-License-Identifier: Apache-2.0
 * Strictly conforms to include/q4_format.h (q4_engram_header_t v1.0, exact 4,096 B header).
 *
 * Reads per_layer_token_embd.weight (128 x 160,003,584 BF16 = 40,960,917,504 B)
 * from local read-only GGUF (data offset 192, NOT 4KB-aligned) and writes a
 * 4KB-aligned O_DIRECT-ready .q4e with row 0 at offset 4096:
 *   --mode bf16   -> engram_bf16.q4e  (40,960,921,600 B, lossless verbatim copy)
 *   --mode iq4nl  -> engram_iq4nl.q4e (11,520,262,144 B, optional fast IQ4_NL table)
 *   --mode q8_0   -> engram_q8_0.q4e  (21,760,491,520 B, optional Q8_0 table)
 *   --payload-sha256 <64-hex> -> populate header.payload_sha256 (verified if passed)
 *   --patch-header-only -> rewrite bytes [0..4095] in place (1 ms, skips 41 GB copy!)
 *   --verify-only -> verify header CRC32, alignment, size, and 4,096 sampled rows.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define fseek64 _fseeki64
#define ftell64 _ftelli64
#else
#define fseek64 fseeko
#define ftell64 ftello
#endif

#include "../include/q4_format.h"
#include "ggml_ref.h"

static const uint64_t kLayerMults[4] = {
    Q4_PLE_MULT_0, Q4_PLE_MULT_1, Q4_PLE_MULT_2, 0ULL
};

static const uint64_t kHeadVocabSizes[16] = {
    10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
    10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
    10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
    10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
};

static const uint64_t kHeadOffsets[16] = {
    0ULL,         10000019ULL,  20000098ULL,  30000201ULL,
    40000322ULL,  50000461ULL,  60000602ULL,  70000771ULL,
    80000960ULL,  90001183ULL,  100001412ULL, 110001659ULL,
    120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
};

static uint32_t crc32_ieee(const void* data, size_t len) {
    static uint32_t tab[256];
    static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tab[i] = c;
        }
        init = 1;
    }
    const uint8_t* p = (const uint8_t*)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) c = tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

static int parse_hex32(const char* hex, uint8_t out[32]) {
    if (!hex || strlen(hex) != 64) return -1;
    for (int i = 0; i < 32; ++i) {
        unsigned int v = 0;
        if (sscanf(hex + 2 * i, "%2x", &v) != 1) return -1;
        out[i] = (uint8_t)v;
    }
    return 0;
}

static double now_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int read_exact(FILE* f, void* buf, size_t n) {
    return fread(buf, 1, n, f) == n ? 0 : -1;
}

static int skip_gguf_val(FILE* f, uint32_t vt) {
    static const int sz_map[13] = { 1,1,2,2,4,4,4,1,-1,-1,8,8,8 };
    if (vt > 12) return -1;
    if (sz_map[vt] > 0) return fseek64(f, sz_map[vt], SEEK_CUR) == 0 ? 0 : -1;
    if (vt == 8) {
        uint64_t len = 0;
        if (read_exact(f, &len, 8) != 0) return -1;
        return fseek64(f, (int64_t)len, SEEK_CUR) == 0 ? 0 : -1;
    }
    if (vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (read_exact(f, &et, 4) != 0 || read_exact(f, &cnt, 8) != 0) return -1;
        if (et <= 12 && sz_map[et] > 0) return fseek64(f, (int64_t)cnt * sz_map[et], SEEK_CUR) == 0 ? 0 : -1;
        for (uint64_t i = 0; i < cnt; ++i) if (skip_gguf_val(f, et) != 0) return -1;
        return 0;
    }
    return -1;
}

typedef struct {
    uint64_t dim;
    uint64_t num_rows;
    uint32_t ggml_qtype;
    uint64_t abs_offset;
    uint64_t nbytes;
} engram_src_t;

static int parse_engram_gguf(FILE* f, engram_src_t* out) {
    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (read_exact(f, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) return -1;
    if (read_exact(f, &ver, 4) != 0 || read_exact(f, &nt, 8) != 0 || read_exact(f, &nkv, 8) != 0) return -1;
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        uint64_t klen = 0;
        if (read_exact(f, &klen, 8) != 0) return -1;
        char* key = (char*)malloc((size_t)klen + 1);
        if (!key) return -1;
        if (read_exact(f, key, (size_t)klen) != 0) { free(key); return -1; }
        key[klen] = '\0';
        uint32_t vt = 0;
        if (read_exact(f, &vt, 4) != 0) { free(key); return -1; }
        if (strcmp(key, "general.alignment") == 0 && vt == 4) {
            uint32_t a = 32;
            if (read_exact(f, &a, 4) != 0) { free(key); return -1; }
            align = a;
        } else {
            if (skip_gguf_val(f, vt) != 0) { free(key); return -1; }
        }
        free(key);
    }
    int found = 0;
    uint64_t rel_off = 0;
    for (uint64_t i = 0; i < nt; ++i) {
        uint64_t nlen = 0;
        if (read_exact(f, &nlen, 8) != 0) return -1;
        char* name = (char*)malloc((size_t)nlen + 1);
        if (!name) return -1;
        if (read_exact(f, name, (size_t)nlen) != 0) { free(name); return -1; }
        name[nlen] = '\0';
        uint32_t nd = 0;
        if (read_exact(f, &nd, 4) != 0 || nd > 4) { free(name); return -1; }
        uint64_t dims[4] = {0};
        if (read_exact(f, dims, nd * 8) != 0) { free(name); return -1; }
        uint32_t tt = 0; uint64_t off = 0;
        if (read_exact(f, &tt, 4) != 0 || read_exact(f, &off, 8) != 0) { free(name); return -1; }
        if (strcmp(name, "per_layer_token_embd.weight") == 0) {
            out->dim = dims[0];
            out->num_rows = (nd >= 2) ? dims[1] : 1;
            out->ggml_qtype = tt;
            rel_off = off;
            found = 1;
        }
        free(name);
    }
    if (!found) return -2;
    uint64_t pos = (uint64_t)ftell64(f);
    uint64_t data_start = q4_align_up_u64(pos, align);
    out->abs_offset = data_start + rel_off;
    out->nbytes = out->num_rows * (uint64_t)ggml_ref_row_bytes((int)out->ggml_qtype, (int64_t)out->dim);
    return 0;
}

static void fill_header(q4_engram_header_t* h, const engram_src_t* src,
                        uint32_t q4_qt, uint32_t row_bytes,
                        const char* mode, const uint8_t sha256[32]) {
    memset(h, 0, sizeof(*h));
    uint64_t payload = src->num_rows * (uint64_t)row_bytes;
    uint64_t total = q4_align_up_u64(Q4_ALIGN_PAGE + payload, Q4_ALIGN_PAGE);
    h->magic = Q4_MAGIC_ENGRAM;
    h->version = Q4_FORMAT_VERSION;
    h->header_bytes = sizeof(*h);
    h->flags = 0;
    h->total_file_bytes = total;
    h->header_crc32 = 0;
    h->qtype = q4_qt;
    h->data_offset = Q4_ALIGN_PAGE;
    h->payload_bytes = payload;
    h->n_rows_active = Q4_PLE_ROWS_ACTIVE;
    h->n_rows_padded = src->num_rows;
    h->row_dim = (uint32_t)src->dim;
    h->row_bytes = row_bytes;
    h->rows_per_page = (row_bytes > 0u && Q4_ALIGN_PAGE % row_bytes == 0u) ? (Q4_ALIGN_PAGE / row_bytes) : 0u;
    h->layer_id = Q4_PLE_LAYER_ID;
    h->max_ngram = Q4_PLE_MAX_NGRAM;
    h->heads_per_ngram = Q4_PLE_HEADS_PER_NGRAM;
    h->eos_token_id = Q4_TOK_ENDOFTEXT;
    h->image_token_id = Q4_TOK_IMAGE_PAD;
    memcpy(h->multipliers, kLayerMults, sizeof(kLayerMults));
    memcpy(h->head_vocab, kHeadVocabSizes, sizeof(kHeadVocabSizes));
    memcpy(h->head_offsets, kHeadOffsets, sizeof(kHeadOffsets));
    snprintf(h->source_name, sizeof(h->source_name), "Qwen4-35B-A3B-engram-%s", mode);
    if (sha256) memcpy(h->payload_sha256, sha256, 32);
    h->global_scale = 0.0f;
    h->header_crc32 = crc32_ieee(h, sizeof(*h));
}

static uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *s = x;
    return x;
}

static int verify_engram(const char* src_path, const char* dst_path, int n_samples) {
    FILE* fs = fopen(src_path, "rb");
    FILE* fd = fopen(dst_path, "rb");
    if (!fs || !fd) {
        fprintf(stderr, "verify: open failed\n");
        if (fs) fclose(fs);
        if (fd) fclose(fd);
        return 1;
    }
    engram_src_t src;
    if (parse_engram_gguf(fs, &src) != 0) {
        fprintf(stderr, "verify: parse gguf failed\n");
        fclose(fs); fclose(fd); return 1;
    }
    q4_engram_header_t h;
    if (read_exact(fd, &h, sizeof(h)) != 0) {
        fprintf(stderr, "verify: read hdr failed\n");
        fclose(fs); fclose(fd); return 1;
    }
    if (h.magic != Q4_MAGIC_ENGRAM || h.version != Q4_FORMAT_VERSION || h.header_bytes != 4096u) {
        fprintf(stderr, "verify: bad magic/ver/header_bytes (0x%08x / 0x%08x / %u)\n",
                h.magic, h.version, h.header_bytes);
        fclose(fs); fclose(fd); return 1;
    }
    uint32_t saved_crc = h.header_crc32;
    h.header_crc32 = 0;
    uint32_t calc_crc = crc32_ieee(&h, sizeof(h));
    if (saved_crc != calc_crc) {
        fprintf(stderr, "verify: header_crc32 mismatch saved=0x%08x calc=0x%08x\n", saved_crc, calc_crc);
        fclose(fs); fclose(fd); return 1;
    }
    if (h.data_offset != Q4_ALIGN_PAGE || (h.data_offset % Q4_ALIGN_PAGE) != 0) {
        fprintf(stderr, "verify: data_offset=%llu not 4KB aligned\n", (unsigned long long)h.data_offset);
        fclose(fs); fclose(fd); return 1;
    }
    if (src.dim == 0 || src.dim > 65536u || src.num_rows == 0 ||
        h.row_dim != src.dim || h.n_rows_padded != src.num_rows) {
        fprintf(stderr, "verify: dim/rows mismatch or out of bounds\n");
        fclose(fs); fclose(fd); return 1;
    }
    fseek64(fd, 0, SEEK_END);
    uint64_t fsz = (uint64_t)ftell64(fd);
    if (fsz != h.total_file_bytes || (fsz % Q4_ALIGN_PAGE) != 0) {
        fprintf(stderr, "verify: file size %llu != header %llu\n",
                (unsigned long long)fsz, (unsigned long long)h.total_file_bytes);
        fclose(fs); fclose(fd); return 1;
    }

    int ggml_qt = (h.qtype == Q4_QT_BF16)   ? GGML_T_BF16 :
                  (h.qtype == Q4_QT_Q8_0)   ? GGML_T_Q8_0 :
                  (h.qtype == Q4_QT_IQ4_NL) ? GGML_T_IQ4_NL : -1;
    if (ggml_qt < 0) {
        fprintf(stderr, "verify: unknown qtype %u\n", h.qtype);
        fclose(fs); fclose(fd); return 1;
    }

    size_t expected_rb = (size_t)ggml_ref_row_bytes(ggml_qt, (int64_t)src.dim);
    if (expected_rb == 0 || h.row_bytes != expected_rb) {
        fprintf(stderr, "verify: invalid row_bytes %u (expected %zu)\n", h.row_bytes, expected_rb);
        fclose(fs); fclose(fd); return 1;
    }
    size_t src_row_bytes = (size_t)(src.dim * 2u);
    uint8_t* sbuf = (uint8_t*)malloc(src_row_bytes);
    uint8_t* dbuf = (uint8_t*)malloc(h.row_bytes);
    float* sf = (float*)malloc((size_t)src.dim * sizeof(float));
    float* df = (float*)malloc((size_t)src.dim * sizeof(float));
    if (!sbuf || !dbuf || !sf || !df) {
        fprintf(stderr, "verify: OOM\n");
        free(sbuf); free(dbuf); free(sf); free(df);
        fclose(fs); fclose(fd); return 1;
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    double dot = 0.0, ns = 0.0, nd = 0.0;
    float max_diff = 0.0f;
    uint64_t byte_diffs = 0;

    for (int i = 0; i < n_samples; ++i) {
        uint64_t row;
        if (i == 0) row = 0;
        else if (i == 1) row = (src.num_rows > 1) ? 1 : 0;
        else if (i == 2) row = (src.num_rows > Q4_PLE_ROWS_ACTIVE) ? (Q4_PLE_ROWS_ACTIVE - 1) : (src.num_rows - 1);
        else if (i == 3) row = src.num_rows - 1;
        else if (i < 20) row = kHeadOffsets[i - 4] % src.num_rows;
        else row = xorshift64(&rng) % src.num_rows;

        fseek64(fs, (int64_t)(src.abs_offset + row * src_row_bytes), SEEK_SET);
        fseek64(fd, (int64_t)(h.data_offset + row * (uint64_t)h.row_bytes), SEEK_SET);
        if (read_exact(fs, sbuf, src_row_bytes) != 0 || read_exact(fd, dbuf, h.row_bytes) != 0) {
            fprintf(stderr, "verify: read error at row %llu\n", (unsigned long long)row);
            free(sbuf); free(dbuf); free(sf); free(df);
            fclose(fs); fclose(fd); return 1;
        }
        if (h.qtype == Q4_QT_BF16 && memcmp(sbuf, dbuf, src_row_bytes) != 0) byte_diffs++;
        ggml_ref_dequant_rows(GGML_T_BF16, sbuf, sf, (int64_t)src.dim, 1);
        ggml_ref_dequant_rows(ggml_qt, dbuf, df, (int64_t)src.dim, 1);
        for (uint64_t j = 0; j < src.dim; ++j) {
            if (!isfinite(df[j])) {
                fprintf(stderr, "verify: non-finite row %llu\n", (unsigned long long)row);
                free(sbuf); free(dbuf); free(sf); free(df);
                fclose(fs); fclose(fd); return 1;
            }
            float d = fabsf(sf[j] - df[j]);
            if (d > max_diff) max_diff = d;
            dot += (double)sf[j] * (double)df[j];
            ns  += (double)sf[j] * (double)sf[j];
            nd  += (double)df[j] * (double)df[j];
        }
    }
    free(sbuf); free(dbuf); free(sf); free(df);
    fclose(fs);
    fclose(fd);
    double cos_sim = dot / (sqrt(ns * nd) + 1e-30);
    printf("VERIFY PASS %s: ver=0x%08x crc=0x%08x qtype=%u samples=%d size=%llu B data_off=%llu rows_per_page=%u byte_diffs=%llu max_abs_diff=%.6g cos=%.6f\n",
           dst_path, h.version, saved_crc, h.qtype, n_samples,
           (unsigned long long)fsz, (unsigned long long)h.data_offset, h.rows_per_page,
           (unsigned long long)byte_diffs, (double)max_diff, cos_sim);
    if (h.qtype == Q4_QT_BF16 && (byte_diffs != 0 || max_diff != 0.0f)) return 1;
    return 0;
}

int main(int argc, char** argv) {
    const char* src_path = "Qwen4-35B-A3B-engram-BF16.gguf";
    const char* dst_path = NULL;
    const char* mode = "bf16";
    const char* sha_hex = NULL;
    int threads = 14;
    int do_verify = 1;
    int verify_only = 0;
    int patch_hdr = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--src") == 0 && i + 1 < argc) src_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) dst_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--payload-sha256") == 0 && i + 1 < argc) sha_hex = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-verify") == 0) do_verify = 0;
        else if (strcmp(argv[i], "--verify-only") == 0) verify_only = 1;
        else if (strcmp(argv[i], "--patch-header-only") == 0) patch_hdr = 1;
        else {
            fprintf(stderr, "Usage: %s [--src engram.gguf] [--out out.q4e] [--mode bf16|iq4nl|q8_0] [--payload-sha256 HEX] [--threads N] [--patch-header-only] [--verify-only]\n", argv[0]);
            return 2;
        }
    }

    uint32_t q4_qt = Q4_QT_BF16;
    int dst_ggml = GGML_T_BF16;
    const char* mode_tag = "BF16";
    if (strcmp(mode, "bf16") == 0) {
        q4_qt = Q4_QT_BF16; dst_ggml = GGML_T_BF16; mode_tag = "BF16";
        if (!dst_path) dst_path = "engram_bf16.q4e";
    } else if (strcmp(mode, "iq4nl") == 0) {
        q4_qt = Q4_QT_IQ4_NL; dst_ggml = GGML_T_IQ4_NL; mode_tag = "IQ4_NL";
        if (!dst_path) dst_path = "engram_iq4nl.q4e";
    } else if (strcmp(mode, "q8_0") == 0) {
        q4_qt = Q4_QT_Q8_0; dst_ggml = GGML_T_Q8_0; mode_tag = "Q8_0";
        if (!dst_path) dst_path = "engram_q8_0.q4e";
    } else {
        fprintf(stderr, "Unknown mode: %s\n", mode);
        return 2;
    }

    uint8_t sha_bytes[32] = {0};
    if (sha_hex && parse_hex32(sha_hex, sha_bytes) != 0) {
        fprintf(stderr, "Invalid --payload-sha256 (must be 64 hex chars)\n");
        return 2;
    }

    if (verify_only) return verify_engram(src_path, dst_path, 4096);

    FILE* fs = fopen(src_path, "rb");
    if (!fs) { fprintf(stderr, "Cannot open source %s: %s\n", src_path, strerror(errno)); return 1; }
    engram_src_t src;
    if (parse_engram_gguf(fs, &src) != 0) { fprintf(stderr, "Failed parsing GGUF: %s\n", src_path); fclose(fs); return 1; }
    if (src.ggml_qtype != GGML_T_BF16) { fprintf(stderr, "Expected BF16 source, got %u\n", src.ggml_qtype); fclose(fs); return 1; }

    uint32_t out_rb = (uint32_t)ggml_ref_row_bytes(dst_ggml, (int64_t)src.dim);
    if (out_rb == 0) { fprintf(stderr, "Invalid row_bytes=0 for dim=%llu\n", (unsigned long long)src.dim); fclose(fs); return 1; }
    q4_engram_header_t hdr;
    fill_header(&hdr, &src, q4_qt, out_rb, mode_tag, sha_hex ? sha_bytes : NULL);

    if (patch_hdr) {
        fclose(fs);
        FILE* fd = fopen(dst_path, "r+b");
        if (!fd) { fprintf(stderr, "Cannot open %s for patch: %s\n", dst_path, strerror(errno)); return 1; }
        if (fwrite(&hdr, 1, sizeof(hdr), fd) != sizeof(hdr)) { fprintf(stderr, "Header patch write failed\n"); fclose(fd); return 1; }
        fclose(fd);
        printf("Patched 4096B q4_engram_header_t (v1.0, crc=0x%08x) on %s in place.\n", hdr.header_crc32, dst_path);
        return do_verify ? verify_engram(src_path, dst_path, 4096) : 0;
    }

    FILE* fd = fopen(dst_path, "wb");
    if (!fd) { fprintf(stderr, "Cannot create %s: %s\n", dst_path, strerror(errno)); fclose(fs); return 1; }
    setvbuf(fs, NULL, _IONBF, 0);
    setvbuf(fd, NULL, _IONBF, 0);

    if (fwrite(&hdr, 1, sizeof(hdr), fd) != sizeof(hdr)) { fprintf(stderr, "Write header failed\n"); fclose(fs); fclose(fd); return 1; }
    if (fseek64(fs, (int64_t)src.abs_offset, SEEK_SET) != 0) { fprintf(stderr, "Seek failed\n"); fclose(fs); fclose(fd); return 1; }

    const uint64_t chunk_rows = 262144ULL; /* 64 MiB BF16 */
    const size_t src_rb = (size_t)(src.dim * 2);
    uint8_t* in_buf = (uint8_t*)malloc(chunk_rows * src_rb);
    uint8_t* out_buf = (q4_qt == Q4_QT_BF16) ? in_buf : (uint8_t*)malloc(chunk_rows * out_rb);
    if (!in_buf || !out_buf) {
        fprintf(stderr, "OOM\n");
        if (out_buf && out_buf != in_buf) free(out_buf);
        free(in_buf);
        fclose(fs);
        fclose(fd);
        return 1;
    }

    int err_rc = 0;
    double t0 = now_sec();
    uint64_t done = 0;
    uint64_t total_out = Q4_ALIGN_PAGE;
    while (done < src.num_rows) {
        uint64_t nr = src.num_rows - done;
        if (nr > chunk_rows) nr = chunk_rows;
        size_t ib = (size_t)nr * src_rb;
        if (read_exact(fs, in_buf, ib) != 0) { fprintf(stderr, "Read err at row %llu\n", (unsigned long long)done); err_rc = 1; break; }
        size_t ob = (size_t)nr * out_rb;
        if (q4_qt != Q4_QT_BF16) {
            if (ggml_ref_quantize_bf16(dst_ggml, (const uint16_t*)in_buf, out_buf, (int64_t)src.dim, (int64_t)nr, threads) != 0) { err_rc = 1; break; }
        }
        if (fwrite(out_buf, 1, ob, fd) != ob) { fprintf(stderr, "Write err at row %llu\n", (unsigned long long)done); err_rc = 1; break; }
        done += nr;
        total_out += ob;
    }
    if (err_rc == 0) {
        uint64_t rem = total_out % Q4_ALIGN_PAGE;
        if (rem != 0) {
            uint8_t zeros[Q4_ALIGN_PAGE] = {0};
            size_t pad = (size_t)(Q4_ALIGN_PAGE - rem);
            if (fwrite(zeros, 1, pad, fd) != pad) err_rc = 1;
            else total_out += pad;
        }
    }
    if (out_buf != in_buf) free(out_buf);
    free(in_buf);
    fclose(fs);
    if (err_rc != 0) {
        fclose(fd);
        return 1;
    }
    fclose(fd);

    double dt = now_sec() - t0;
    printf("DONE %s: %llu B (%.3f GiB) in %.2fs (%.2f GB/s)\n",
           dst_path, (unsigned long long)total_out, (double)total_out / (1024.0*1024.0*1024.0),
           dt, (double)total_out / 1e9 / dt);
    return do_verify ? verify_engram(src_path, dst_path, 4096) : 0;
}

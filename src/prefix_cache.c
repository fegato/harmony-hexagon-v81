/*
 * prefix_cache.c - Whole-state prefix checkpointing w/ interior pre-<think> anchor
 *
 * Implements NVIDIA/hyperflare-inference whole-state caching (#72/#83) for hybrid
 * DeltaNet + QSA + Layer-1 Engram/PLE architectures:
 *   - Persists exact {KV cache + 30 GDN recurrent S + 30 GDN causal conv +
 *     blk.1 dilated-3 PLE conv + Engram 3-gram hash window + optional MTP/DFlash2 aux}.
 *   - Keyed by exact SHA-256 of int32_t token prefix AND verified token-by-token
 *     against stored prefix array on load (zero hash-collision risk!).
 *   - Supports interior pre-<think> anchors (tokens[pos] == Q4_TOK_THINK_START) so
 *     multi-turn conversations that strip historical <think>...</think> blocks still
 *     hit the cached pre-reasoning state instead of recomputing from token 0!
 *   - Atomic write via temporary file + rename(), FIPS 180-4 SHA-256 payload integrity
 *     check, and bounded LRU eviction on disk.
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_runtime.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct q4_pc_hdr {
    uint32_t magic;                 /* Q4_MAGIC_PREFIX_CACHE ("Q4PC") */
    uint32_t version;               /* Q4_PREFIX_CACHE_VER */
    uint32_t header_bytes;          /* 4096 */
    uint32_t anchor_kind;           /* q4_pc_anchor_kind_t */
    uint32_t n_tokens;
    uint32_t kv_format;
    uint32_t gdn_state_dtype;
    uint32_t seq_len;
    uint32_t mtp_seq_len;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    uint32_t reserved0;
    int32_t  ngram_window[3];       /* [t_{n-3}, t_{n-2}, t_{n-1}], -1 if OOB */
    int32_t  reserved1;
    uint64_t kv_bytes;
    uint64_t gdn_s_bytes;
    uint64_t gdn_conv_bytes;
    uint64_t ple_conv_bytes;
    uint64_t aux_bytes;
    uint64_t created_ns;
    uint8_t  model_fp_sha256[32];
    uint8_t  prefix_sha256[32];
    uint8_t  payload_sha256[32];    /* SHA-256 over 6 x 32B section SHA-256 digests */
    uint32_t has_rng;               /* B11 (#134): 1 if rng_state[0..3] valid */
    uint32_t rng_pad;
    uint64_t rng_state[4];          /* B11 (#134): xoshiro256** sampler PRNG snapshot */
    uint8_t  moe_top_k;             /* @248 (#379): 0 => legacy 8, else 1..16 */
    uint8_t  moe_k_train;           /* @249 (#379): 0 => legacy 8, else 1..16 */
    uint8_t  moe_norm_cal;          /* @250 (#379): Q4_MOE_CAL_OFF (0) | TOKEN_ALPHA (1) */
    uint8_t  reserved[4096 - 251];
} q4_pc_hdr_t;

_Static_assert(sizeof(q4_pc_hdr_t) == 4096, "q4_pc_hdr_t must be 4096 bytes");
_Static_assert(offsetof(q4_pc_hdr_t, moe_top_k) == 248, "q4_pc_hdr_t moe_top_k offset must be 248");
_Static_assert(offsetof(q4_pc_hdr_t, moe_k_train) == 249, "q4_pc_hdr_t moe_k_train offset must be 249");
_Static_assert(offsetof(q4_pc_hdr_t, moe_norm_cal) == 250, "q4_pc_hdr_t moe_norm_cal offset must be 250");

typedef struct pc_index_entry {
    char     path[640];
    uint8_t  prefix_sha256[32];
    uint32_t n_tokens;
    uint8_t  anchor_kind;
    uint64_t file_bytes;
    uint64_t last_used_ns;
} pc_index_entry_t;

struct q4_prefix_cache {
    char              dir[512];
    uint8_t           model_fp[32];
    uint8_t           moe_top_k;
    uint8_t           moe_k_train;
    uint8_t           moe_norm_cal;
    uint32_t          max_entries;
    pc_index_entry_t *entries;
    uint32_t          n_entries;
    uint32_t          cap_entries;
    uint64_t          total_disk_bytes;
    uint64_t          stat_lookups;
    uint64_t          stat_hits;
    uint64_t          stat_pre_think_hits;
    uint64_t          stat_saves;
    uint64_t          stat_pre_think_saves;
    pthread_mutex_t   mu;
};

void q4_prefix_state_free(q4_prefix_state_t *st) {
    if (!st) return;
    free(st->kv_data);
    free(st->gdn_s_data);
    free(st->gdn_conv_data);
    free(st->ple_conv_data);
    free(st->aux_data);
    memset(st, 0, sizeof(*st));
    st->ngram_window[0] = st->ngram_window[1] = st->ngram_window[2] = -1;
}

uint32_t q4_prefix_collect_anchors(const int32_t *tokens, uint32_t n_tok,
                                   int32_t tok_think_open,
                                   bool include_full_end,
                                   uint32_t *out_lens, uint8_t *out_kinds,
                                   uint32_t max_anchors) {
    if (!tokens || n_tok == 0 || !out_lens || !out_kinds || max_anchors == 0) return 0u;
    uint32_t cnt = 0u;
    if (tok_think_open >= 0) {
        for (uint32_t i = 1u; i < n_tok && cnt < max_anchors; i++) {
            if (tokens[i] == tok_think_open) {
                if (cnt == 0u || out_lens[cnt - 1u] != i) {
                    out_lens[cnt]  = i;
                    out_kinds[cnt] = (uint8_t)Q4_PC_ANCHOR_PRE_THINK;
                    cnt++;
                }
            }
        }
    }
    if (include_full_end && cnt < max_anchors) {
        if (cnt == 0u || out_lens[cnt - 1u] != n_tok) {
            out_lens[cnt]  = n_tok;
            out_kinds[cnt] = (uint8_t)Q4_PC_ANCHOR_EXACT;
            cnt++;
        }
    }
    return cnt;
}

bool q4_prefix_tokens_have_visual_pad(const int32_t *tokens, uint32_t n_tokens) {
    if (!tokens || n_tokens == 0u) return false;
    for (uint32_t i = 0u; i < n_tokens; i++) {
        if (tokens[i] == Q4_VIS_TOK_IMAGE_PAD || tokens[i] == Q4_VIS_TOK_VIDEO_PAD) {
            return true;
        }
    }
    return false;
}

static void compute_payload_digest(const int32_t *tokens, uint32_t n_tokens,
                                   const q4_prefix_state_t *st,
                                   uint8_t out_digest[32]) {
    uint8_t sec[6 * 32];
    const uint8_t empty = 0u;
    q4_sha256((tokens && n_tokens) ? (const void *)tokens : &empty,
              (size_t)n_tokens * sizeof(int32_t), sec + 0 * 32);
    q4_sha256((st->kv_data && st->kv_bytes) ? (const void *)st->kv_data : &empty,
              (size_t)st->kv_bytes, sec + 1 * 32);
    q4_sha256((st->gdn_s_data && st->gdn_s_bytes) ? (const void *)st->gdn_s_data : &empty,
              (size_t)st->gdn_s_bytes, sec + 2 * 32);
    q4_sha256((st->gdn_conv_data && st->gdn_conv_bytes) ? (const void *)st->gdn_conv_data : &empty,
              (size_t)st->gdn_conv_bytes, sec + 3 * 32);
    q4_sha256((st->ple_conv_data && st->ple_conv_bytes) ? (const void *)st->ple_conv_data : &empty,
              (size_t)st->ple_conv_bytes, sec + 4 * 32);
    q4_sha256((st->aux_data && st->aux_bytes) ? (const void *)st->aux_data : &empty,
              (size_t)st->aux_bytes, sec + 5 * 32);
    q4_sha256(sec, sizeof(sec), out_digest);
}

static int ensure_dir_recursive(const char *path) {
    char tmp[512];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) tmp[--len] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int write_all_fd(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = write(fd, p + done, len - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static int read_all_fd(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t r = read(fd, p + done, len - done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static int index_add_or_update(q4_prefix_cache_t *pc, const pc_index_entry_t *ne) {
    for (uint32_t i = 0; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens == ne->n_tokens &&
            memcmp(pc->entries[i].prefix_sha256, ne->prefix_sha256, 32) == 0) {
            if (strcmp(pc->entries[i].path, ne->path) != 0) {
                (void)unlink(pc->entries[i].path);
            }
            if (pc->total_disk_bytes >= pc->entries[i].file_bytes) {
                pc->total_disk_bytes -= pc->entries[i].file_bytes;
            }
            pc->entries[i] = *ne;
            pc->total_disk_bytes += ne->file_bytes;
            return 0;
        }
    }
    if (pc->n_entries >= pc->cap_entries) {
        uint32_t nc = pc->cap_entries ? (pc->cap_entries * 2u) : 16u;
        pc_index_entry_t *arr = (pc_index_entry_t *)realloc(pc->entries, (size_t)nc * sizeof(*arr));
        if (!arr) return -1;
        pc->entries = arr;
        pc->cap_entries = nc;
    }
    pc->entries[pc->n_entries++] = *ne;
    pc->total_disk_bytes += ne->file_bytes;

    while (pc->max_entries > 0 && pc->n_entries > pc->max_entries) {
        uint32_t vic = 0;
        for (uint32_t i = 1; i < pc->n_entries; i++) {
            if (pc->entries[i].last_used_ns < pc->entries[vic].last_used_ns) vic = i;
        }
        (void)unlink(pc->entries[vic].path);
        if (pc->total_disk_bytes >= pc->entries[vic].file_bytes) {
            pc->total_disk_bytes -= pc->entries[vic].file_bytes;
        }
        pc->entries[vic] = pc->entries[--pc->n_entries];
    }
    return 0;
}

static bool has_suffix(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

void q4_prefix_apply_moe_fp(const uint8_t base_fp_in[256],
                            uint8_t moe_top_k,
                            uint8_t moe_k_train,
                            uint8_t moe_norm_cal,
                            uint8_t out_sha256[32]) {
    if (!base_fp_in || !out_sha256) return;
    uint8_t r = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t k = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t c = moe_norm_cal;
    if (r == (uint8_t)Q4_TOP_K_EXPERTS && k == (uint8_t)Q4_TOP_K_EXPERTS && c == Q4_MOE_CAL_OFF) {
        /* Exact legacy hash for stock (8, 8, off) -> zero on-disk cache invalidation! */
        q4_sha256(base_fp_in, 256u, out_sha256);
        return;
    }
    uint8_t ext[256u + 16u];
    memcpy(ext, base_fp_in, 256u);
    ext[256u + 0u] = 'Q';
    ext[256u + 1u] = '4';
    ext[256u + 2u] = 'M';
    ext[256u + 3u] = 'K';
    uint32_t vr = (uint32_t)r;
    uint32_t vk = (uint32_t)k;
    uint32_t vc = (uint32_t)c;
    memcpy(ext + 256u + 4u,  &vr, 4u);
    memcpy(ext + 256u + 8u,  &vk, 4u);
    memcpy(ext + 256u + 12u, &vc, 4u);
    q4_sha256(ext, sizeof(ext), out_sha256);
}

static bool pc_hdr_matches_moe(const q4_pc_hdr_t *h, const q4_prefix_cache_t *pc) {
    uint8_t hr = h->moe_top_k ? h->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t hk = h->moe_k_train ? h->moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t hc = h->moe_norm_cal;
    return (hr == pc->moe_top_k && hk == pc->moe_k_train && hc == pc->moe_norm_cal);
}

void q4_prefix_cache_set_moe_routing(q4_prefix_cache_t *pc,
                                     uint8_t moe_top_k,
                                     uint8_t moe_k_train,
                                     uint8_t moe_norm_cal) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->moe_top_k    = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train  = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal = moe_norm_cal;
    pthread_mutex_unlock(&pc->mu);
}

q4_prefix_cache_t *q4_prefix_cache_open_ex(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal) {
    if (!dir_path || !dir_path[0]) return NULL;
    if (ensure_dir_recursive(dir_path) != 0) return NULL;

    q4_prefix_cache_t *pc = (q4_prefix_cache_t *)calloc(1, sizeof(*pc));
    if (!pc) return NULL;
    snprintf(pc->dir, sizeof(pc->dir), "%s", dir_path);
    size_t dl = strlen(pc->dir);
    while (dl > 1 && pc->dir[dl - 1] == '/') pc->dir[--dl] = '\0';
    if (model_fp_sha256) memcpy(pc->model_fp, model_fp_sha256, 32);
    pc->moe_top_k    = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train  = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal = moe_norm_cal;
    pc->max_entries = max_entries ? max_entries : 32u;
    pthread_mutex_init(&pc->mu, NULL);

    /* Index existing matching .q4pc checkpoint files across restarts */
    DIR *dp = opendir(pc->dir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (!has_suffix(de->d_name, ".q4pc")) continue;
            char fp[640];
            int wn = snprintf(fp, sizeof(fp), "%s/%s", pc->dir, de->d_name);
            if (wn <= 0 || (size_t)wn >= sizeof(fp)) continue;
            struct stat st;
            if (stat(fp, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(q4_pc_hdr_t)) {
                continue;
            }
            int fd = open(fp, O_RDONLY);
            if (fd < 0) continue;
            q4_pc_hdr_t h;
            bool ok = (read_all_fd(fd, &h, sizeof(h)) == 0) &&
                      h.magic == Q4_MAGIC_PREFIX_CACHE &&
                      h.version == Q4_PREFIX_CACHE_VER &&
                      h.header_bytes == sizeof(q4_pc_hdr_t) &&
                      h.n_tokens > 0 &&
                      memcmp(h.model_fp_sha256, pc->model_fp, 32) == 0 &&
                      pc_hdr_matches_moe(&h, pc);
            close(fd);
            if (!ok) continue;

            uint64_t expect_sz = sizeof(q4_pc_hdr_t) + (uint64_t)h.n_tokens * sizeof(int32_t)
                               + h.kv_bytes + h.gdn_s_bytes + h.gdn_conv_bytes
                               + h.ple_conv_bytes + h.aux_bytes;
            if ((uint64_t)st.st_size != expect_sz) continue;

            pc_index_entry_t ie;
            memset(&ie, 0, sizeof(ie));
            snprintf(ie.path, sizeof(ie.path), "%s", fp);
            memcpy(ie.prefix_sha256, h.prefix_sha256, 32);
            ie.n_tokens     = h.n_tokens;
            ie.anchor_kind  = (uint8_t)h.anchor_kind;
            ie.file_bytes   = (uint64_t)st.st_size;
            ie.last_used_ns = h.created_ns ? h.created_ns : q4_now_ns();
            (void)index_add_or_update(pc, &ie);
        }
        closedir(dp);
    }
    return pc;
}

q4_prefix_cache_t *q4_prefix_cache_open(const char *dir_path,
                                        const uint8_t model_fp_sha256[32],
                                        uint32_t max_entries) {
    return q4_prefix_cache_open_ex(dir_path, model_fp_sha256, max_entries,
                                   (uint8_t)Q4_TOP_K_EXPERTS, (uint8_t)Q4_TOP_K_EXPERTS, Q4_MOE_CAL_OFF);
}

void q4_prefix_cache_close(q4_prefix_cache_t *pc) {
    if (!pc) return;
    free(pc->entries);
    pthread_mutex_destroy(&pc->mu);
    free(pc);
}

int q4_prefix_cache_save(q4_prefix_cache_t *pc,
                         const int32_t *tokens, uint32_t n_tokens,
                         q4_pc_anchor_kind_t anchor_kind,
                         const q4_prefix_state_t *state) {
    if (!pc || !tokens || n_tokens == 0 || !state) return -1;
    /* #432 (nefon PR #8): never persist prefixes containing visual pad IDs (248056/248057)
     * because identical pad token IDs carry different pixel embeddings across turns. */
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return -1;
    if ((state->kv_bytes && !state->kv_data) ||
        (state->gdn_s_bytes && !state->gdn_s_data) ||
        (state->gdn_conv_bytes && !state->gdn_conv_data) ||
        (state->ple_conv_bytes && !state->ple_conv_data) ||
        (state->aux_bytes && !state->aux_data)) {
        return -1;
    }

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic           = Q4_MAGIC_PREFIX_CACHE;
    h.version         = Q4_PREFIX_CACHE_VER;
    h.header_bytes    = sizeof(q4_pc_hdr_t);
    h.anchor_kind     = (uint32_t)anchor_kind;
    h.n_tokens        = n_tokens;
    h.kv_format       = state->kv_format;
    h.gdn_state_dtype = state->gdn_state_dtype;
    h.seq_len         = state->seq_len;
    h.mtp_seq_len     = state->mtp_seq_len;
    h.df_ctx_len      = state->df_ctx_len;
    h.df_epoch        = state->df_epoch;
    h.ngram_window[0] = (n_tokens >= 3u) ? tokens[n_tokens - 3u] : state->ngram_window[0];
    h.ngram_window[1] = (n_tokens >= 2u) ? tokens[n_tokens - 2u] : state->ngram_window[1];
    h.ngram_window[2] = tokens[n_tokens - 1u];
    h.has_rng         = state->has_rng ? 1u : 0u;
    if (state->has_rng) memcpy(h.rng_state, state->rng_state, sizeof(h.rng_state));
    {
        uint8_t sr = state->moe_top_k ? state->moe_top_k : pc->moe_top_k;
        uint8_t sk = state->moe_k_train ? state->moe_k_train : pc->moe_k_train;
        uint8_t sc = state->moe_top_k ? state->moe_norm_cal : pc->moe_norm_cal;
        if (sr == (uint8_t)Q4_TOP_K_EXPERTS && sk == (uint8_t)Q4_TOP_K_EXPERTS && sc == Q4_MOE_CAL_OFF) {
            h.moe_top_k = 0u; h.moe_k_train = 0u; h.moe_norm_cal = 0u;
        } else {
            h.moe_top_k = sr; h.moe_k_train = sk; h.moe_norm_cal = sc;
        }
    }
    h.kv_bytes        = state->kv_bytes;
    h.gdn_s_bytes     = state->gdn_s_bytes;
    h.gdn_conv_bytes  = state->gdn_conv_bytes;
    h.ple_conv_bytes  = state->ple_conv_bytes;
    h.aux_bytes       = state->aux_bytes;
    h.created_ns      = q4_now_ns();
    memcpy(h.model_fp_sha256, pc->model_fp, 32);
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), h.prefix_sha256);
    compute_payload_digest(tokens, n_tokens, state, h.payload_sha256);

    static const char hx[] = "0123456789abcdef";
    char hex16[17];
    for (int i = 0; i < 8; i++) {
        hex16[i * 2]     = hx[(h.prefix_sha256[i] >> 4) & 0xFu];
        hex16[i * 2 + 1] = hx[h.prefix_sha256[i] & 0xFu];
    }
    hex16[16] = '\0';

    char final_path[640], tmp_path[672];
    const char *tag = (anchor_kind == Q4_PC_ANCHOR_PRE_THINK) ? "prethink" : "exact";
    int fn;
    if (h.moe_top_k == 0u && h.moe_k_train == 0u && h.moe_norm_cal == 0u) {
        fn = snprintf(final_path, sizeof(final_path), "%s/%s_%u_%s.q4pc",
                      pc->dir, hex16, n_tokens, tag);
    } else {
        fn = snprintf(final_path, sizeof(final_path), "%s/%s_%u_%s_k%u_%u_c%u.q4pc",
                      pc->dir, hex16, n_tokens, tag,
                      (unsigned)h.moe_top_k, (unsigned)h.moe_k_train, (unsigned)h.moe_norm_cal);
    }
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%llu",
                      final_path, (int)getpid(), (unsigned long long)(h.created_ns & 0xFFFFu));
    if (fn <= 0 || (size_t)fn >= sizeof(final_path) || tn <= 0 || (size_t)tn >= sizeof(tmp_path)) {
        return -1;
    }

    int fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return -1;
    int rc = write_all_fd(fd, &h, sizeof(h));
    if (rc == 0) rc = write_all_fd(fd, tokens, (size_t)n_tokens * sizeof(int32_t));
    if (rc == 0 && state->kv_bytes)       rc = write_all_fd(fd, state->kv_data, (size_t)state->kv_bytes);
    if (rc == 0 && state->gdn_s_bytes)    rc = write_all_fd(fd, state->gdn_s_data, (size_t)state->gdn_s_bytes);
    if (rc == 0 && state->gdn_conv_bytes) rc = write_all_fd(fd, state->gdn_conv_data, (size_t)state->gdn_conv_bytes);
    if (rc == 0 && state->ple_conv_bytes) rc = write_all_fd(fd, state->ple_conv_data, (size_t)state->ple_conv_bytes);
    if (rc == 0 && state->aux_bytes)      rc = write_all_fd(fd, state->aux_data, (size_t)state->aux_bytes);
    close(fd);
    if (rc != 0 || rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }

    uint64_t fsz = sizeof(q4_pc_hdr_t) + (uint64_t)n_tokens * sizeof(int32_t)
                 + state->kv_bytes + state->gdn_s_bytes + state->gdn_conv_bytes
                 + state->ple_conv_bytes + state->aux_bytes;

    pthread_mutex_lock(&pc->mu);
    pc_index_entry_t ie;
    memset(&ie, 0, sizeof(ie));
    snprintf(ie.path, sizeof(ie.path), "%s", final_path);
    memcpy(ie.prefix_sha256, h.prefix_sha256, 32);
    ie.n_tokens     = n_tokens;
    ie.anchor_kind  = (uint8_t)anchor_kind;
    ie.file_bytes   = fsz;
    ie.last_used_ns = h.created_ns;
    int irc = index_add_or_update(pc, &ie);
    pc->stat_saves++;
    if (anchor_kind == Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_saves++;
    pthread_mutex_unlock(&pc->mu);
    return irc;
}

typedef struct pc_cand {
    uint32_t idx;
    uint32_t n_tokens;
} pc_cand_t;

static int cmp_cand_asc(const void *pa, const void *pb) {
    const pc_cand_t *a = (const pc_cand_t *)pa;
    const pc_cand_t *b = (const pc_cand_t *)pb;
    if (a->n_tokens < b->n_tokens) return -1;
    if (a->n_tokens > b->n_tokens) return 1;
    return 0;
}

static uint8_t *alloc_and_read(int fd, uint64_t bytes) {
    if (bytes == 0) return NULL;
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) return NULL;
    if (read_all_fd(fd, buf, (size_t)bytes) != 0) {
        free(buf);
        return NULL;
    }
    return buf;
}

int q4_prefix_cache_load_best(q4_prefix_cache_t *pc,
                              const int32_t *tokens, uint32_t n_tokens,
                              uint32_t max_match_len,
                              q4_prefix_state_t *out_state,
                              uint32_t *out_matched_len,
                              uint8_t *out_anchor_kind) {
    if (out_matched_len) *out_matched_len = 0;
    if (out_anchor_kind) *out_anchor_kind = 0;
    if (!pc || !tokens || n_tokens == 0 || !out_state) return -1;
    memset(out_state, 0, sizeof(*out_state));
    out_state->ngram_window[0] = out_state->ngram_window[1] = out_state->ngram_window[2] = -1;
    /* #432 (nefon PR #8): cleanly bypass prefix-cache lookup on visual prompts */
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0;

    uint32_t cap_len = (max_match_len > 0 && max_match_len < n_tokens) ? max_match_len : n_tokens;

    pthread_mutex_lock(&pc->mu);
    pc->stat_lookups++;
    if (pc->n_entries == 0) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    pc_cand_t *cands = (pc_cand_t *)malloc((size_t)pc->n_entries * sizeof(pc_cand_t));
    if (!cands) { pthread_mutex_unlock(&pc->mu); return -1; }
    uint32_t nc = 0;
    for (uint32_t i = 0; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens > 0 && pc->entries[i].n_tokens <= cap_len) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->entries[i].n_tokens;
            nc++;
        }
    }
    /* #155/#156 B6c O(n) streaming SHA-256 fix: sort unique lengths ascending and
     * hash tokens in ONE linear pass (copying ctx to finalize at each distinct length),
     * keeping longest-match semantics (eliminates 53.19x O(M*n) re-hashing!). */
    if (nc > 1) qsort(cands, nc, sizeof(pc_cand_t), cmp_cand_asc);

    q4_sha256_ctx_t sh;
    q4_sha256_init(&sh);
    uint32_t hashed_toks = 0;
    uint8_t  cur_hash[32] = {0};
    uint32_t match_len = 0;
    uint8_t  match_hash[32] = {0};
    char     match_path[640] = {0};
    uint32_t match_idx = UINT32_MAX;

    for (uint32_t c = 0; c < nc; c++) {
        pc_index_entry_t *ie = &pc->entries[cands[c].idx];
        if (ie->n_tokens > hashed_toks) {
            q4_sha256_update(&sh, tokens + hashed_toks,
                             (size_t)(ie->n_tokens - hashed_toks) * sizeof(int32_t));
            hashed_toks = ie->n_tokens;
            q4_sha256_final(&sh, cur_hash);
        }
        if (memcmp(cur_hash, ie->prefix_sha256, 32) == 0 &&
            (match_idx == UINT32_MAX || ie->n_tokens > match_len)) {
            snprintf(match_path, sizeof(match_path), "%s", ie->path);
            match_idx = cands[c].idx;
            match_len = ie->n_tokens;
            memcpy(match_hash, cur_hash, 32);
        }
    }
    free(cands);
    if (match_idx == UINT32_MAX) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    int fd = open(match_path, O_RDONLY);
    if (fd < 0) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    q4_pc_hdr_t h;
    bool hdr_ok = (read_all_fd(fd, &h, sizeof(h)) == 0) &&
                  h.magic == Q4_MAGIC_PREFIX_CACHE &&
                  h.version == Q4_PREFIX_CACHE_VER &&
                  h.header_bytes == sizeof(q4_pc_hdr_t) &&
                  h.n_tokens == match_len &&
                  memcmp(h.model_fp_sha256, pc->model_fp, 32) == 0 &&
                  memcmp(h.prefix_sha256, match_hash, 32) == 0 &&
                  pc_hdr_matches_moe(&h, pc);
    if (!hdr_ok) {
        close(fd);
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    /* Byte-exact token array verification (immune to hash collisions!) */
    int32_t *stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
    if (!stored_toks ||
        read_all_fd(fd, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0 ||
        memcmp(stored_toks, tokens, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
        free(stored_toks);
        close(fd);
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    q4_prefix_state_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.kv_format       = h.kv_format;
    tmp.gdn_state_dtype = h.gdn_state_dtype;
    tmp.seq_len         = h.seq_len;
    tmp.mtp_seq_len     = h.mtp_seq_len;
    tmp.df_ctx_len      = h.df_ctx_len;
    tmp.df_epoch        = h.df_epoch;
    memcpy(tmp.ngram_window, h.ngram_window, sizeof(tmp.ngram_window));
    tmp.has_rng         = (h.has_rng != 0u);
    if (tmp.has_rng) memcpy(tmp.rng_state, h.rng_state, sizeof(tmp.rng_state));
    tmp.moe_top_k       = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    tmp.moe_k_train     = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    tmp.moe_norm_cal    = h.moe_norm_cal;
    tmp.kv_bytes        = h.kv_bytes;
    tmp.gdn_s_bytes     = h.gdn_s_bytes;
    tmp.gdn_conv_bytes  = h.gdn_conv_bytes;
    tmp.ple_conv_bytes  = h.ple_conv_bytes;
    tmp.aux_bytes       = h.aux_bytes;

    bool data_ok = true;
    if (h.kv_bytes)       { tmp.kv_data       = alloc_and_read(fd, h.kv_bytes);       if (!tmp.kv_data) data_ok = false; }
    if (data_ok && h.gdn_s_bytes)    { tmp.gdn_s_data    = alloc_and_read(fd, h.gdn_s_bytes);    if (!tmp.gdn_s_data) data_ok = false; }
    if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = alloc_and_read(fd, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
    if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = alloc_and_read(fd, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
    if (data_ok && h.aux_bytes)      { tmp.aux_data      = alloc_and_read(fd, h.aux_bytes);      if (!tmp.aux_data) data_ok = false; }
    close(fd);

    if (data_ok) {
        uint8_t got_dig[32];
        compute_payload_digest(stored_toks, h.n_tokens, &tmp, got_dig);
        if (memcmp(got_dig, h.payload_sha256, 32) != 0) data_ok = false;
    }
    free(stored_toks);

    if (!data_ok) {
        q4_prefix_state_free(&tmp);
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    pc->entries[match_idx].last_used_ns = q4_now_ns();
    pc->stat_hits++;
    if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
    pthread_mutex_unlock(&pc->mu);

    *out_state = tmp;
    if (out_matched_len) *out_matched_len = h.n_tokens;
    if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
    return 1;
}

void q4_prefix_cache_get_stats(const q4_prefix_cache_t *pc, q4_prefix_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!pc) return;
    q4_prefix_cache_t *m = (q4_prefix_cache_t *)pc;
    pthread_mutex_lock(&m->mu);
    out->entries          = pc->n_entries;
    out->max_entries      = pc->max_entries;
    out->total_disk_bytes = pc->total_disk_bytes;
    out->lookups          = pc->stat_lookups;
    out->hits             = pc->stat_hits;
    out->pre_think_hits   = pc->stat_pre_think_hits;
    out->saves            = pc->stat_saves;
    out->pre_think_saves  = pc->stat_pre_think_saves;
    pthread_mutex_unlock(&m->mu);
}

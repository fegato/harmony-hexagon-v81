/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_kv_snapshot.c - Crash-safe bounded LRU disk KV+GDN snapshot store (Q4KS)
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_kv_snapshot.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct q4_ks_hdr {
    uint32_t magic;                 /* Q4_MAGIC_KV_SNAPSHOT ("Q4KS") */
    uint32_t version;               /* Q4_KV_SNAPSHOT_VER (1) */
    uint32_t header_bytes;          /* 4096 */
    uint32_t anchor_kind;           /* q4_pc_anchor_kind_t */
    uint32_t n_tokens;
    uint32_t kv_format;
    uint32_t gdn_state_dtype;
    uint32_t seq_len;
    uint32_t mtp_seq_len;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    uint32_t has_rng;
    int32_t  ngram_window[3];
    uint32_t payload_crc32;         /* IEEE 802.3 CRC32 over full payload bytes */
    uint32_t header_crc32;          /* IEEE 802.3 CRC32 over header with this field = 0 */
    uint32_t reserved0;
    uint64_t kv_bytes;
    uint64_t gdn_s_bytes;
    uint64_t gdn_conv_bytes;
    uint64_t ple_conv_bytes;
    uint64_t aux_bytes;
    uint64_t payload_bytes;         /* exact sum: n_tokens*4 + kv + gdn_s + gdn_conv + ple + aux */
    uint64_t created_ns;
    uint64_t rng_state[4];
    uint8_t  model_fp_sha256[32];
    uint8_t  prompt_sha256[32];     /* SHA-256(model_fp_sha256 || tokens[0..n_tokens-1]) */
    uint8_t  moe_top_k;
    uint8_t  moe_k_train;
    uint8_t  moe_norm_cal;
    uint8_t  reserved[Q4_KV_SNAPSHOT_HDR_BYTES - 227u];
} q4_ks_hdr_t;

_Static_assert(sizeof(q4_ks_hdr_t) == Q4_KV_SNAPSHOT_HDR_BYTES, "q4_ks_hdr_t must be 4096 bytes");

typedef struct kvs_entry {
    char     path[800];
    uint8_t  prompt_sha256[32];
    uint32_t n_tokens;
    uint8_t  anchor_kind;
    uint64_t file_bytes;
    uint64_t last_used_ns;
} kvs_entry_t;

struct q4_kv_snapshot_store {
    char             dir[512];
    uint8_t          model_fp[32];
    uint64_t         max_disk_bytes;
    uint64_t         total_disk_bytes;
    kvs_entry_t     *entries;
    uint32_t         n_entries;
    uint32_t         cap_entries;
    uint64_t         last_ts_ns;
    _Atomic uint64_t tmp_seq;
    uint64_t         stat_saves;
    uint64_t         stat_lookups;
    uint64_t         stat_hits;
    uint64_t         stat_pre_think_hits;
    uint64_t         stat_evictions;
    uint64_t         stat_corrupt_rejected;
    pthread_mutex_t  mu;
};

/* ---- Thread-safe IEEE 802.3 CRC32 table ---- */
static uint32_t       g_kvs_crc_tab[256];
static pthread_once_t g_kvs_crc_once = PTHREAD_ONCE_INIT;

static void kvs_crc_init_once(void) {
    for (uint32_t i = 0u; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
        g_kvs_crc_tab[i] = c;
    }
}

uint32_t q4_kv_snapshot_crc32_update(uint32_t crc, const void *data, size_t len) {
    pthread_once(&g_kvs_crc_once, kvs_crc_init_once);
    if (!data || len == 0u) return crc;
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = ~crc;
    for (size_t i = 0u; i < len; i++) {
        c = g_kvs_crc_tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8u);
    }
    return ~c;
}

uint32_t q4_kv_snapshot_crc32(const void *data, size_t len) {
    return q4_kv_snapshot_crc32_update(0u, data, len);
}

void q4_kv_snapshot_fingerprint(const uint8_t model_fp_sha256[32],
                                const int32_t *tokens,
                                uint32_t n_tokens,
                                uint8_t out_sha256[32]) {
    if (!out_sha256) return;
    q4_sha256_ctx_t ctx;
    q4_sha256_init(&ctx);
    uint8_t zero_fp[32];
    memset(zero_fp, 0, sizeof(zero_fp));
    q4_sha256_update(&ctx, model_fp_sha256 ? model_fp_sha256 : zero_fp, 32u);
    if (tokens && n_tokens > 0u) {
        q4_sha256_update(&ctx, tokens, (size_t)n_tokens * sizeof(int32_t));
    }
    q4_sha256_final(&ctx, out_sha256);
}

static uint32_t kvs_compute_hdr_crc(const q4_ks_hdr_t *h) {
    q4_ks_hdr_t tmp = *h;
    tmp.header_crc32 = 0u;
    return q4_kv_snapshot_crc32(&tmp, sizeof(tmp));
}

static int kvs_ensure_dir(const char *path) {
    char tmp[512];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    while (len > 1u && (tmp[len - 1u] == '/' || tmp[len - 1u] == '\\')) tmp[--len] = '\0';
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

static void kvs_fsync_dir(const char *dir_path) {
    int dfd = open(dir_path, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

static int kvs_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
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

static int kvs_read_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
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

static uint64_t kvs_next_ts_locked(q4_kv_snapshot_store_t *s) {
    uint64_t ts = q4_now_ns();
    if (ts <= s->last_ts_ns) ts = s->last_ts_ns + 1ULL;
    s->last_ts_ns = ts;
    return ts;
}

static bool kvs_validate_hdr(const q4_ks_hdr_t *h, uint64_t file_size, const uint8_t model_fp[32]) {
    if (!h) return false;
    if (h->magic != Q4_MAGIC_KV_SNAPSHOT ||
        h->version != Q4_KV_SNAPSHOT_VER ||
        h->header_bytes != Q4_KV_SNAPSHOT_HDR_BYTES) {
        return false;
    }
    if (kvs_compute_hdr_crc(h) != h->header_crc32) return false;
    if (memcmp(h->model_fp_sha256, model_fp, 32u) != 0) return false;
    if (h->n_tokens == 0u || h->n_tokens > Q4_MAX_CONTEXT_TOKS) return false;

    uint64_t tok_b = (uint64_t)h->n_tokens * sizeof(int32_t);
    uint64_t sum = tok_b;
    if (h->kv_bytes > UINT64_MAX - sum) return false;
    sum += h->kv_bytes;
    if (h->gdn_s_bytes > UINT64_MAX - sum) return false;
    sum += h->gdn_s_bytes;
    if (h->gdn_conv_bytes > UINT64_MAX - sum) return false;
    sum += h->gdn_conv_bytes;
    if (h->ple_conv_bytes > UINT64_MAX - sum) return false;
    sum += h->ple_conv_bytes;
    if (h->aux_bytes > UINT64_MAX - sum) return false;
    sum += h->aux_bytes;

    if (sum != h->payload_bytes) return false;
    if (file_size != (uint64_t)sizeof(q4_ks_hdr_t) + h->payload_bytes) return false;
    return true;
}

static void kvs_evict_locked(q4_kv_snapshot_store_t *s) {
    while (s->max_disk_bytes > 0ULL &&
           s->total_disk_bytes > s->max_disk_bytes &&
           s->n_entries > 0u) {
        /* Prefer evicting non-SYSTEM entries first; fall back to oldest overall */
        uint32_t vic = UINT32_MAX;
        for (uint32_t i = 0u; i < s->n_entries; i++) {
            if (s->entries[i].anchor_kind != (uint8_t)Q4_PC_ANCHOR_SYSTEM) {
                if (vic == UINT32_MAX ||
                    s->entries[i].last_used_ns < s->entries[vic].last_used_ns) {
                    vic = i;
                }
            }
        }
        if (vic == UINT32_MAX) {
            vic = 0u;
            for (uint32_t i = 1u; i < s->n_entries; i++) {
                if (s->entries[i].last_used_ns < s->entries[vic].last_used_ns) vic = i;
            }
        }
        (void)unlink(s->entries[vic].path);
        if (s->total_disk_bytes >= s->entries[vic].file_bytes) {
            s->total_disk_bytes -= s->entries[vic].file_bytes;
        } else {
            s->total_disk_bytes = 0ULL;
        }
        s->entries[vic] = s->entries[--s->n_entries];
        s->stat_evictions++;
    }
}

static int kvs_index_upsert_locked(q4_kv_snapshot_store_t *s, const kvs_entry_t *ne) {
    for (uint32_t i = 0u; i < s->n_entries; i++) {
        if (s->entries[i].n_tokens == ne->n_tokens &&
            memcmp(s->entries[i].prompt_sha256, ne->prompt_sha256, 32u) == 0) {
            if (strcmp(s->entries[i].path, ne->path) != 0) {
                (void)unlink(s->entries[i].path);
            }
            if (s->total_disk_bytes >= s->entries[i].file_bytes) {
                s->total_disk_bytes -= s->entries[i].file_bytes;
            } else {
                s->total_disk_bytes = 0ULL;
            }
            s->entries[i] = *ne;
            s->total_disk_bytes += ne->file_bytes;
            kvs_evict_locked(s);
            return 0;
        }
    }
    if (s->n_entries >= s->cap_entries) {
        uint32_t nc = s->cap_entries ? (s->cap_entries * 2u) : 16u;
        kvs_entry_t *arr = (kvs_entry_t *)realloc(s->entries, (size_t)nc * sizeof(*arr));
        if (!arr) return -1;
        s->entries = arr;
        s->cap_entries = nc;
    }
    s->entries[s->n_entries++] = *ne;
    s->total_disk_bytes += ne->file_bytes;
    kvs_evict_locked(s);
    return 0;
}

static bool str_ends_with(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return ls >= lf && strcmp(s + ls - lf, suf) == 0;
}

q4_kv_snapshot_store_t *q4_kv_snapshot_open(const char *dir_path,
                                            const uint8_t model_fp_sha256[32],
                                            uint64_t max_disk_bytes) {
    if (!dir_path || !dir_path[0]) return NULL;
    if (kvs_ensure_dir(dir_path) != 0) return NULL;

    q4_kv_snapshot_store_t *s = (q4_kv_snapshot_store_t *)calloc(1u, sizeof(*s));
    if (!s) return NULL;
    snprintf(s->dir, sizeof(s->dir), "%s", dir_path);
    if (model_fp_sha256) memcpy(s->model_fp, model_fp_sha256, 32u);
    s->max_disk_bytes = (max_disk_bytes > 0ULL) ? max_disk_bytes : Q4_KVS_DEFAULT_MAX_BYTES;
    atomic_init(&s->tmp_seq, 0ULL);
    pthread_mutex_init(&s->mu, NULL);

    DIR *d = opendir(s->dir);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.') {
                /* Clean up any orphan crash-interrupted .q4ks.tmp.* files */
                if (strstr(de->d_name, ".q4ks.tmp.") != NULL) {
                    char orphan[800];
                    snprintf(orphan, sizeof(orphan), "%s/%s", s->dir, de->d_name);
                    (void)unlink(orphan);
                }
                continue;
            }
            if (!str_ends_with(de->d_name, ".q4ks")) continue;

            char full[800];
            snprintf(full, sizeof(full), "%s/%s", s->dir, de->d_name);
            int fd = open(full, O_RDONLY | O_NOFOLLOW);
            if (fd < 0) continue;
            struct stat st;
            if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
                close(fd);
                continue;
            }
            q4_ks_hdr_t h;
            bool ok = (kvs_read_all(fd, &h, sizeof(h)) == 0) &&
                      kvs_validate_hdr(&h, (uint64_t)st.st_size, s->model_fp);
            close(fd);
            if (!ok) {
                s->stat_corrupt_rejected++;
                continue;
            }

            kvs_entry_t ie;
            memset(&ie, 0, sizeof(ie));
            snprintf(ie.path, sizeof(ie.path), "%s", full);
            memcpy(ie.prompt_sha256, h.prompt_sha256, 32u);
            ie.n_tokens     = h.n_tokens;
            ie.anchor_kind  = (uint8_t)h.anchor_kind;
            ie.file_bytes   = (uint64_t)st.st_size;
            ie.last_used_ns = h.created_ns ? h.created_ns : (uint64_t)st.st_mtime * 1000000000ULL;
            (void)kvs_index_upsert_locked(s, &ie);
        }
        closedir(d);
    }
    return s;
}

void q4_kv_snapshot_close(q4_kv_snapshot_store_t *store) {
    if (!store) return;
    pthread_mutex_destroy(&store->mu);
    free(store->entries);
    free(store);
}

int q4_kv_snapshot_save(q4_kv_snapshot_store_t *store,
                        const int32_t *tokens,
                        uint32_t n_tokens,
                        uint8_t anchor_kind,
                        const q4_prefix_state_t *state) {
    if (!store || !tokens || n_tokens == 0u || !state) return -1;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0;

    q4_ks_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic           = Q4_MAGIC_KV_SNAPSHOT;
    h.version         = Q4_KV_SNAPSHOT_VER;
    h.header_bytes    = Q4_KV_SNAPSHOT_HDR_BYTES;
    h.anchor_kind     = anchor_kind;
    h.n_tokens        = n_tokens;
    h.kv_format       = state->kv_format;
    h.gdn_state_dtype = state->gdn_state_dtype;
    h.seq_len         = state->seq_len;
    h.mtp_seq_len     = state->mtp_seq_len;
    h.df_ctx_len      = state->df_ctx_len;
    h.df_epoch        = state->df_epoch;
    h.has_rng         = state->has_rng ? 1u : 0u;
    memcpy(h.ngram_window, state->ngram_window, sizeof(h.ngram_window));
    memcpy(h.rng_state, state->rng_state, sizeof(h.rng_state));
    h.kv_bytes        = state->kv_bytes;
    h.gdn_s_bytes     = state->gdn_s_bytes;
    h.gdn_conv_bytes  = state->gdn_conv_bytes;
    h.ple_conv_bytes  = state->ple_conv_bytes;
    h.aux_bytes       = state->aux_bytes;
    h.moe_top_k       = state->moe_top_k;
    h.moe_k_train     = state->moe_k_train;
    h.moe_norm_cal    = state->moe_norm_cal;
    memcpy(h.model_fp_sha256, store->model_fp, 32u);
    q4_kv_snapshot_fingerprint(store->model_fp, tokens, n_tokens, h.prompt_sha256);

    if (n_tokens > Q4_MAX_CONTEXT_TOKS) return -1;
    const uint64_t tok_bytes = (uint64_t)n_tokens * sizeof(int32_t);
    uint64_t payload_sum = tok_bytes;
    if (h.kv_bytes       > UINT64_MAX - payload_sum) return -1;
    payload_sum += h.kv_bytes;
    if (h.gdn_s_bytes    > UINT64_MAX - payload_sum) return -1;
    payload_sum += h.gdn_s_bytes;
    if (h.gdn_conv_bytes > UINT64_MAX - payload_sum) return -1;
    payload_sum += h.gdn_conv_bytes;
    if (h.ple_conv_bytes > UINT64_MAX - payload_sum) return -1;
    payload_sum += h.ple_conv_bytes;
    if (h.aux_bytes      > UINT64_MAX - payload_sum) return -1;
    payload_sum += h.aux_bytes;
    h.payload_bytes = payload_sum;
    if (h.payload_bytes > UINT64_MAX - (uint64_t)sizeof(h)) return -1;
    const uint64_t file_bytes = (uint64_t)sizeof(h) + h.payload_bytes;

    /* Reject a single snapshot exceeding the entire configured disk cap */
    if (store->max_disk_bytes > 0ULL && file_bytes > store->max_disk_bytes) {
        return -1;
    }

    /* Validate non-null buffers for nonzero sections */
    if ((h.kv_bytes && !state->kv_data) ||
        (h.gdn_s_bytes && !state->gdn_s_data) ||
        (h.gdn_conv_bytes && !state->gdn_conv_data) ||
        (h.ple_conv_bytes && !state->ple_conv_data) ||
        (h.aux_bytes && !state->aux_data)) {
        return -1;
    }

    uint32_t pcrc = 0u;
    pcrc = q4_kv_snapshot_crc32_update(pcrc, tokens, (size_t)tok_bytes);
    if (h.kv_bytes)       pcrc = q4_kv_snapshot_crc32_update(pcrc, state->kv_data, (size_t)h.kv_bytes);
    if (h.gdn_s_bytes)    pcrc = q4_kv_snapshot_crc32_update(pcrc, state->gdn_s_data, (size_t)h.gdn_s_bytes);
    if (h.gdn_conv_bytes) pcrc = q4_kv_snapshot_crc32_update(pcrc, state->gdn_conv_data, (size_t)h.gdn_conv_bytes);
    if (h.ple_conv_bytes) pcrc = q4_kv_snapshot_crc32_update(pcrc, state->ple_conv_data, (size_t)h.ple_conv_bytes);
    if (h.aux_bytes)      pcrc = q4_kv_snapshot_crc32_update(pcrc, state->aux_data, (size_t)h.aux_bytes);
    h.payload_crc32 = pcrc;

    pthread_mutex_lock(&store->mu);
    h.created_ns = kvs_next_ts_locked(store);
    pthread_mutex_unlock(&store->mu);

    h.header_crc32 = kvs_compute_hdr_crc(&h);

    char hex16[17];
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        hex16[2 * i]     = hx[(h.prompt_sha256[i] >> 4u) & 0xFu];
        hex16[2 * i + 1] = hx[h.prompt_sha256[i] & 0xFu];
    }
    hex16[16] = '\0';

    const uint64_t seq = atomic_fetch_add_explicit(&store->tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
    char final_path[800], tmp_path[800];
    snprintf(final_path, sizeof(final_path), "%s/ks_%s_%u_%s.q4ks",
             store->dir, hex16, n_tokens, q4_pc_anchor_kind_to_str(anchor_kind));
    snprintf(tmp_path, sizeof(tmp_path), "%s/.ks_%s_%u.q4ks.tmp.%d.%llu",
             store->dir, hex16, n_tokens, (int)getpid(), (unsigned long long)seq);

    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;

    int rc = kvs_write_all(fd, &h, sizeof(h));
    if (rc == 0) rc = kvs_write_all(fd, tokens, (size_t)tok_bytes);
    if (rc == 0 && h.kv_bytes)       rc = kvs_write_all(fd, state->kv_data, (size_t)h.kv_bytes);
    if (rc == 0 && h.gdn_s_bytes)    rc = kvs_write_all(fd, state->gdn_s_data, (size_t)h.gdn_s_bytes);
    if (rc == 0 && h.gdn_conv_bytes) rc = kvs_write_all(fd, state->gdn_conv_data, (size_t)h.gdn_conv_bytes);
    if (rc == 0 && h.ple_conv_bytes) rc = kvs_write_all(fd, state->ple_conv_data, (size_t)h.ple_conv_bytes);
    if (rc == 0 && h.aux_bytes)      rc = kvs_write_all(fd, state->aux_data, (size_t)h.aux_bytes);

    if (rc == 0 && fsync(fd) != 0) rc = -1;
    (void)q4_fadvise_dontneed(fd, 0, 0);
    if (close(fd) != 0) rc = -1;

    if (rc != 0 || rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    kvs_fsync_dir(store->dir);

    pthread_mutex_lock(&store->mu);
    kvs_entry_t ie;
    memset(&ie, 0, sizeof(ie));
    snprintf(ie.path, sizeof(ie.path), "%s", final_path);
    memcpy(ie.prompt_sha256, h.prompt_sha256, 32u);
    ie.n_tokens     = n_tokens;
    ie.anchor_kind  = anchor_kind;
    ie.file_bytes   = file_bytes;
    ie.last_used_ns = h.created_ns;
    int irc = kvs_index_upsert_locked(store, &ie);
    if (irc == 0) store->stat_saves++;
    pthread_mutex_unlock(&store->mu);
    return irc;
}

static uint8_t *kvs_read_alloc(int fd, uint64_t bytes, uint32_t *io_crc) {
    if (bytes == 0ULL) return NULL;
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) return NULL;
    if (kvs_read_all(fd, buf, (size_t)bytes) != 0) {
        free(buf);
        return NULL;
    }
    *io_crc = q4_kv_snapshot_crc32_update(*io_crc, buf, (size_t)bytes);
    return buf;
}

static int kvs_load_file_verified(q4_kv_snapshot_store_t *store,
                                  const char *path,
                                  const int32_t *expected_tokens,
                                  uint32_t expected_n_tokens,
                                  const uint8_t expected_sha[32],
                                  q4_prefix_state_t *out_state,
                                  uint8_t *out_anchor_kind) {
    int fd = open(path, O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return -1;
    }

    q4_ks_hdr_t h;
    if (kvs_read_all(fd, &h, sizeof(h)) != 0 ||
        !kvs_validate_hdr(&h, (uint64_t)st.st_size, store->model_fp) ||
        h.n_tokens != expected_n_tokens ||
        memcmp(h.prompt_sha256, expected_sha, 32u) != 0) {
        close(fd);
        return -1;
    }

    const size_t tok_bytes = (size_t)h.n_tokens * sizeof(int32_t);
    int32_t *disk_toks = (int32_t *)malloc(tok_bytes);
    if (!disk_toks) {
        close(fd);
        return -1;
    }
    if (kvs_read_all(fd, disk_toks, tok_bytes) != 0 ||
        memcmp(disk_toks, expected_tokens, tok_bytes) != 0) {
        free(disk_toks);
        close(fd);
        return -1;
    }
    uint32_t calc_crc = q4_kv_snapshot_crc32_update(0u, disk_toks, tok_bytes);
    free(disk_toks);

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
    memcpy(tmp.rng_state, h.rng_state, sizeof(tmp.rng_state));
    tmp.moe_top_k       = h.moe_top_k;
    tmp.moe_k_train     = h.moe_k_train;
    tmp.moe_norm_cal    = h.moe_norm_cal;
    tmp.kv_bytes        = h.kv_bytes;
    tmp.gdn_s_bytes     = h.gdn_s_bytes;
    tmp.gdn_conv_bytes  = h.gdn_conv_bytes;
    tmp.ple_conv_bytes  = h.ple_conv_bytes;
    tmp.aux_bytes       = h.aux_bytes;

    bool read_ok = true;
    if (h.kv_bytes)       { tmp.kv_data       = kvs_read_alloc(fd, h.kv_bytes, &calc_crc);       if (!tmp.kv_data) read_ok = false; }
    if (read_ok && h.gdn_s_bytes)    { tmp.gdn_s_data    = kvs_read_alloc(fd, h.gdn_s_bytes, &calc_crc);    if (!tmp.gdn_s_data) read_ok = false; }
    if (read_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = kvs_read_alloc(fd, h.gdn_conv_bytes, &calc_crc); if (!tmp.gdn_conv_data) read_ok = false; }
    if (read_ok && h.ple_conv_bytes) { tmp.ple_conv_data = kvs_read_alloc(fd, h.ple_conv_bytes, &calc_crc); if (!tmp.ple_conv_data) read_ok = false; }
    if (read_ok && h.aux_bytes)      { tmp.aux_data      = kvs_read_alloc(fd, h.aux_bytes, &calc_crc);      if (!tmp.aux_data) read_ok = false; }

    (void)q4_fadvise_dontneed(fd, 0, 0);
    close(fd);

    if (!read_ok || calc_crc != h.payload_crc32) {
        q4_prefix_state_free(&tmp);
        return -1;
    }

    *out_state = tmp;
    if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
    return 0;
}

int q4_kv_snapshot_load(q4_kv_snapshot_store_t *store,
                        const int32_t *tokens,
                        uint32_t n_tokens,
                        q4_prefix_state_t *out_state,
                        uint8_t *out_anchor_kind) {
    return q4_kv_snapshot_load_exact(store, tokens, n_tokens, out_state, out_anchor_kind);
}

int q4_kv_snapshot_load_exact(q4_kv_snapshot_store_t *store,
                              const int32_t *tokens,
                              uint32_t n_tokens,
                              q4_prefix_state_t *out_state,
                              uint8_t *out_anchor_kind) {
    if (!store || !tokens || n_tokens == 0u || !out_state) return -1;
    memset(out_state, 0, sizeof(*out_state));
    out_state->ngram_window[0] = out_state->ngram_window[1] = out_state->ngram_window[2] = -1;
    if (out_anchor_kind) *out_anchor_kind = 0u;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0;

    uint8_t want_sha[32];
    q4_kv_snapshot_fingerprint(store->model_fp, tokens, n_tokens, want_sha);

    char path[800];
    path[0] = '\0';
    pthread_mutex_lock(&store->mu);
    store->stat_lookups++;
    for (uint32_t i = 0u; i < store->n_entries; i++) {
        if (store->entries[i].n_tokens == n_tokens &&
            memcmp(store->entries[i].prompt_sha256, want_sha, 32u) == 0) {
            snprintf(path, sizeof(path), "%s", store->entries[i].path);
            break;
        }
    }
    pthread_mutex_unlock(&store->mu);

    if (!path[0]) return 0;

    uint8_t ak = 0u;
    if (kvs_load_file_verified(store, path, tokens, n_tokens, want_sha, out_state, &ak) != 0) {
        pthread_mutex_lock(&store->mu);
        store->stat_corrupt_rejected++;
        pthread_mutex_unlock(&store->mu);
        return -1;
    }

    pthread_mutex_lock(&store->mu);
    uint64_t now = kvs_next_ts_locked(store);
    for (uint32_t i = 0u; i < store->n_entries; i++) {
        if (store->entries[i].n_tokens == n_tokens &&
            memcmp(store->entries[i].prompt_sha256, want_sha, 32u) == 0) {
            store->entries[i].last_used_ns = now;
            break;
        }
    }
    store->stat_hits++;
    if (ak == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) store->stat_pre_think_hits++;
    pthread_mutex_unlock(&store->mu);

    if (out_anchor_kind) *out_anchor_kind = ak;
    return 1;
}

typedef struct kvs_match_cand {
    uint32_t n_tokens;
    uint8_t  prompt_sha256[32];
    char     path[800];
} kvs_match_cand_t;

static int cmp_kvs_cand_asc(const void *pa, const void *pb) {
    const kvs_match_cand_t *a = (const kvs_match_cand_t *)pa;
    const kvs_match_cand_t *b = (const kvs_match_cand_t *)pb;
    if (a->n_tokens < b->n_tokens) return -1;
    if (a->n_tokens > b->n_tokens) return 1;
    return 0;
}

int q4_kv_snapshot_load_best(q4_kv_snapshot_store_t *store,
                             const int32_t *tokens,
                             uint32_t n_tokens,
                             uint32_t max_match_len,
                             q4_prefix_state_t *out_state,
                             uint32_t *out_matched_len,
                             uint8_t *out_anchor_kind) {
    if (out_matched_len) *out_matched_len = 0u;
    if (out_anchor_kind) *out_anchor_kind = 0u;
    if (!store || !tokens || n_tokens == 0u || !out_state) return -1;
    memset(out_state, 0, sizeof(*out_state));
    out_state->ngram_window[0] = out_state->ngram_window[1] = out_state->ngram_window[2] = -1;
    uint32_t cap = (max_match_len > 0u && max_match_len < n_tokens) ? max_match_len : n_tokens;
    /* Truncate search cap at the first visual pad token rather than aborting the
     * entire search so valid pure-text system/chat prefixes remain reusable on multimodal turns. */
    for (uint32_t i = 0u; i < cap; i++) {
        if (tokens[i] == Q4_VIS_TOK_IMAGE_PAD || tokens[i] == Q4_VIS_TOK_VIDEO_PAD) {
            cap = i;
            break;
        }
    }
    if (cap == 0u) return 0;

    pthread_mutex_lock(&store->mu);
    store->stat_lookups++;
    if (store->n_entries == 0u) {
        pthread_mutex_unlock(&store->mu);
        return 0;
    }
    kvs_match_cand_t *cands = (kvs_match_cand_t *)malloc((size_t)store->n_entries * sizeof(*cands));
    if (!cands) {
        pthread_mutex_unlock(&store->mu);
        return -1;
    }
    uint32_t nc = 0u;
    for (uint32_t i = 0u; i < store->n_entries; i++) {
        if (store->entries[i].n_tokens > 0u && store->entries[i].n_tokens <= cap) {
            cands[nc].n_tokens = store->entries[i].n_tokens;
            memcpy(cands[nc].prompt_sha256, store->entries[i].prompt_sha256, 32u);
            snprintf(cands[nc].path, sizeof(cands[nc].path), "%s", store->entries[i].path);
            nc++;
        }
    }
    pthread_mutex_unlock(&store->mu);

    if (nc == 0u) {
        free(cands);
        return 0;
    }
    if (nc > 1u) qsort(cands, nc, sizeof(*cands), cmp_kvs_cand_asc);

    /* Single streaming SHA-256 pass over (model_fp || tokens[0..cap-1]) */
    q4_sha256_ctx_t sh;
    q4_sha256_init(&sh);
    q4_sha256_update(&sh, store->model_fp, 32u);
    uint32_t hashed = 0u;
    uint8_t  cur_sha[32];
    memset(cur_sha, 0, sizeof(cur_sha));

    /* Record matched candidate indices in ascending length order, then try longest-first */
    uint32_t *matched_idxs = (uint32_t *)malloc((size_t)nc * sizeof(uint32_t));
    if (!matched_idxs) {
        free(cands);
        return -1;
    }
    uint32_t nm = 0u;
    for (uint32_t i = 0u; i < nc; i++) {
        uint32_t nt = cands[i].n_tokens;
        if (nt > hashed) {
            q4_sha256_update(&sh, tokens + hashed, (size_t)(nt - hashed) * sizeof(int32_t));
            hashed = nt;
            q4_sha256_final(&sh, cur_sha);
        }
        if (memcmp(cur_sha, cands[i].prompt_sha256, 32u) == 0) {
            matched_idxs[nm++] = i;
        }
    }

    int ret = 0;
    for (uint32_t m = nm; m > 0u; m--) {
        const kvs_match_cand_t *mc = &cands[matched_idxs[m - 1u]];
        uint8_t ak = 0u;
        if (kvs_load_file_verified(store, mc->path, tokens, mc->n_tokens,
                                   mc->prompt_sha256, out_state, &ak) == 0) {
            pthread_mutex_lock(&store->mu);
            uint64_t now = kvs_next_ts_locked(store);
            for (uint32_t i = 0u; i < store->n_entries; i++) {
                if (store->entries[i].n_tokens == mc->n_tokens &&
                    memcmp(store->entries[i].prompt_sha256, mc->prompt_sha256, 32u) == 0) {
                    store->entries[i].last_used_ns = now;
                    break;
                }
            }
            store->stat_hits++;
            if (ak == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) store->stat_pre_think_hits++;
            pthread_mutex_unlock(&store->mu);

            if (out_matched_len) *out_matched_len = mc->n_tokens;
            if (out_anchor_kind) *out_anchor_kind = ak;
            ret = 1;
            break;
        } else {
            pthread_mutex_lock(&store->mu);
            store->stat_corrupt_rejected++;
            pthread_mutex_unlock(&store->mu);
        }
    }

    free(matched_idxs);
    free(cands);
    return ret;
}

void q4_kv_snapshot_get_stats(const q4_kv_snapshot_store_t *store,
                              q4_kv_snapshot_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!store) return;
    q4_kv_snapshot_store_t *s = (q4_kv_snapshot_store_t *)store;
    pthread_mutex_lock(&s->mu);
    out->entries          = s->n_entries;
    out->total_disk_bytes = s->total_disk_bytes;
    out->max_disk_bytes   = s->max_disk_bytes;
    out->saves            = s->stat_saves;
    out->lookups          = s->stat_lookups;
    out->hits             = s->stat_hits;
    out->pre_think_hits   = s->stat_pre_think_hits;
    out->evictions        = s->stat_evictions;
    out->corrupt_rejected = s->stat_corrupt_rejected;
    pthread_mutex_unlock(&s->mu);
}

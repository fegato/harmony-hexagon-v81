/*
 * SPDX-License-Identifier: Apache-2.0
 *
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#define PC_V2_IO_CHUNK (1024u * 1024u) /* 1 MiB 4 KiB-aligned O_DIRECT streaming scratch */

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

/* #638: Bounded in-RAM LRU slot (deep-cloned state; 0-byte-diff parity vs disk .q4pc!) */
typedef struct pc_ram_entry {
    uint8_t           model_fp_sha256[32];
    uint8_t           prefix_sha256[32];
    uint8_t           moe_top_k;
    uint8_t           moe_k_train;
    uint8_t           moe_norm_cal;
    uint8_t           anchor_kind;
    uint32_t          n_tokens;
    int32_t          *tokens;
    q4_prefix_state_t state;
    uint64_t          ram_bytes;
    uint64_t          last_used_ns;
} pc_ram_entry_t;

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
    pc_ram_entry_t    ram[Q4_PREFIX_CACHE_MAX_RAM_SLOTS];
    uint32_t          n_ram_entries;
    uint32_t          ram_max_slots;
    double            ram_min_avail_mb;
    uint64_t          total_ram_bytes;
    uint64_t          stat_lookups;
    uint64_t          stat_hits;
    uint64_t          stat_pre_think_hits;
    uint64_t          stat_saves;
    uint64_t          stat_pre_think_saves;
    uint64_t          stat_ram_hits;
    uint64_t          stat_ram_evictions;
    uint64_t          stat_system_saves;
    uint64_t          stat_system_hits;
    /* Wave-15B (v1.0.0): .q4state v2 UFS persistence + byte-budgeted LRU + RAM-only mode */
    bool              state_v2_mode;
    bool              ram_only_mode;
    uint64_t          max_disk_bytes;
    uint64_t          stat_disk_evictions;
    uint64_t          last_ts_ns;
    pthread_mutex_t   mu;
};

static inline uint64_t pc_next_ts_locked(q4_prefix_cache_t *pc) {
    uint64_t ts = q4_now_ns();
    if (ts <= pc->last_ts_ns) ts = pc->last_ts_ns + 1ULL;
    pc->last_ts_ns = ts;
    return ts;
}

static inline uint64_t pc_align_up_4k(uint64_t v) {
    return (v + (uint64_t)(Q4_STATE_V2_ALIGN - 1u)) & ~((uint64_t)(Q4_STATE_V2_ALIGN - 1u));
}

static inline bool pc_hdr_magic_ok(const q4_pc_hdr_t *h, bool *out_is_v2) {
    if (!h || h->header_bytes != sizeof(q4_pc_hdr_t)) return false;
    if (h->magic == Q4_MAGIC_PREFIX_CACHE && h->version == Q4_PREFIX_CACHE_VER) {
        if (out_is_v2) *out_is_v2 = false;
        return true;
    }
    if (h->magic == Q4_MAGIC_STATE_V2 && h->version == Q4_STATE_V2_VER) {
        if (out_is_v2) *out_is_v2 = true;
        return true;
    }
    return false;
}

const char *q4_pc_anchor_kind_to_str(uint8_t kind) {
    if (kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) return "prethink";
    if (kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM)    return "system";
    return "exact";
}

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

uint32_t q4_prefix_find_system_boundary(const int32_t *tokens, uint32_t n_tok,
                                        int32_t tok_im_start,
                                        uint32_t n_system_blocks,
                                        uint32_t min_sys_toks) {
    if (!tokens || n_tok == 0u || tok_im_start < 0 || n_system_blocks == 0u) return 0u;
    if (tokens[0] != tok_im_start) return 0u;
    uint32_t blocks_done = 0u;
    for (uint32_t i = 1u; i < n_tok; i++) {
        if (tokens[i] == tok_im_start) {
            blocks_done++;
            if (blocks_done == n_system_blocks) {
                return (i >= min_sys_toks && i < n_tok) ? i : 0u;
            }
        }
    }
    return 0u;
}

uint32_t q4_prefix_insert_anchor(uint32_t *lens, uint8_t *kinds,
                                 uint32_t cnt, uint32_t max_anchors,
                                 uint32_t anchor_len, uint8_t anchor_kind) {
    if (!lens || !kinds || max_anchors == 0u || anchor_len == 0u) return cnt;
    for (uint32_t i = 0u; i < cnt; i++) {
        if (lens[i] == anchor_len) {
            if (anchor_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM &&
                kinds[i] == (uint8_t)Q4_PC_ANCHOR_EXACT) {
                kinds[i] = anchor_kind;
            }
            return cnt;
        }
    }
    if (cnt >= max_anchors) return cnt;
    uint32_t ins = 0u;
    while (ins < cnt && lens[ins] < anchor_len) ins++;
    if (ins < cnt) {
        memmove(lens  + ins + 1u, lens  + ins, (size_t)(cnt - ins) * sizeof(lens[0]));
        memmove(kinds + ins + 1u, kinds + ins, (size_t)(cnt - ins) * sizeof(kinds[0]));
    }
    lens[ins]  = anchor_len;
    kinds[ins] = anchor_kind;
    return cnt + 1u;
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

static void index_evict_budget_locked(q4_prefix_cache_t *pc) {
    while (pc->max_entries > 0u && pc->n_entries > pc->max_entries) {
        uint32_t vic = 0u;
        for (uint32_t i = 1u; i < pc->n_entries; i++) {
            if (pc->entries[i].last_used_ns < pc->entries[vic].last_used_ns) vic = i;
        }
        (void)unlink(pc->entries[vic].path);
        if (pc->total_disk_bytes >= pc->entries[vic].file_bytes) {
            pc->total_disk_bytes -= pc->entries[vic].file_bytes;
        } else {
            pc->total_disk_bytes = 0ULL;
        }
        pc->entries[vic] = pc->entries[--pc->n_entries];
        pc->stat_disk_evictions++;
    }
    while (pc->max_disk_bytes > 0ULL &&
           pc->total_disk_bytes > pc->max_disk_bytes &&
           pc->n_entries > 1u) {
        uint32_t vic = 0u;
        for (uint32_t i = 1u; i < pc->n_entries; i++) {
            if (pc->entries[i].last_used_ns < pc->entries[vic].last_used_ns) vic = i;
        }
        (void)unlink(pc->entries[vic].path);
        if (pc->total_disk_bytes >= pc->entries[vic].file_bytes) {
            pc->total_disk_bytes -= pc->entries[vic].file_bytes;
        } else {
            pc->total_disk_bytes = 0ULL;
        }
        pc->entries[vic] = pc->entries[--pc->n_entries];
        pc->stat_disk_evictions++;
    }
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
            } else {
                pc->total_disk_bytes = 0ULL;
            }
            pc->entries[i] = *ne;
            pc->total_disk_bytes += ne->file_bytes;
            index_evict_budget_locked(pc);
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
    index_evict_budget_locked(pc);
    return 0;
}

typedef struct pc_seg_view {
    const uint8_t *ptr;
    size_t         len;
} pc_seg_view_t;

static int pc_write_v2_stream_fd(int fd, uint8_t *stage, size_t stage_cap,
                                 const pc_seg_view_t *segs, size_t n_segs,
                                 size_t zero_pad_bytes) {
    size_t fill = 0u;
    for (size_t s = 0u; s < n_segs; s++) {
        const uint8_t *src = segs[s].ptr;
        size_t rem = segs[s].len;
        while (rem > 0u) {
            size_t take = stage_cap - fill;
            if (take > rem) take = rem;
            memcpy(stage + fill, src, take);
            fill += take;
            src  += take;
            rem  -= take;
            if (fill == stage_cap) {
                if (write_all_fd(fd, stage, stage_cap) != 0) return -1;
                fill = 0u;
            }
        }
    }
    while (zero_pad_bytes > 0u) {
        size_t take = stage_cap - fill;
        if (take > zero_pad_bytes) take = zero_pad_bytes;
        memset(stage + fill, 0, take);
        fill += take;
        zero_pad_bytes -= take;
        if (fill == stage_cap) {
            if (write_all_fd(fd, stage, stage_cap) != 0) return -1;
            fill = 0u;
        }
    }
    if (fill > 0u) {
        if (write_all_fd(fd, stage, fill) != 0) return -1;
    }
    return 0;
}

static int pc_write_v2_odirect(const char *tmp_path,
                               const q4_pc_hdr_t *h,
                               const int32_t *tokens, uint32_t n_tokens,
                               const q4_prefix_state_t *state,
                               uint64_t *out_file_bytes) {
    const uint64_t raw_len = (uint64_t)sizeof(*h)
                           + (uint64_t)n_tokens * sizeof(int32_t)
                           + state->kv_bytes + state->gdn_s_bytes
                           + state->gdn_conv_bytes + state->ple_conv_bytes
                           + state->aux_bytes;
    const uint64_t aligned_len = pc_align_up_4k(raw_len);
    const size_t   pad_bytes   = (size_t)(aligned_len - raw_len);

    void *raw_stage = NULL;
    size_t align = q4_page_align_bytes();
    if (align < Q4_STATE_V2_ALIGN) align = Q4_STATE_V2_ALIGN;
    if (posix_memalign(&raw_stage, align, PC_V2_IO_CHUNK) != 0 || !raw_stage) return -1;
    uint8_t *stage = (uint8_t *)raw_stage;

    pc_seg_view_t segs[7];
    size_t ns = 0u;
    segs[ns++] = (pc_seg_view_t){ (const uint8_t *)h, sizeof(*h) };
    if (n_tokens > 0u && tokens) {
        segs[ns++] = (pc_seg_view_t){ (const uint8_t *)tokens, (size_t)n_tokens * sizeof(int32_t) };
    }
    if (state->kv_bytes)       segs[ns++] = (pc_seg_view_t){ state->kv_data,       (size_t)state->kv_bytes };
    if (state->gdn_s_bytes)    segs[ns++] = (pc_seg_view_t){ state->gdn_s_data,    (size_t)state->gdn_s_bytes };
    if (state->gdn_conv_bytes) segs[ns++] = (pc_seg_view_t){ state->gdn_conv_data, (size_t)state->gdn_conv_bytes };
    if (state->ple_conv_bytes) segs[ns++] = (pc_seg_view_t){ state->ple_conv_data, (size_t)state->ple_conv_bytes };
    if (state->aux_bytes)      segs[ns++] = (pc_seg_view_t){ state->aux_data,      (size_t)state->aux_bytes };

    bool used_odirect = false;
    int fd = -1;
#if O_DIRECT != 0
    fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC | O_DIRECT, 0600);
    if (fd >= 0) used_odirect = true;
#endif
    if (fd < 0) {
        fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd < 0) { free(stage); return -1; }
    }

    int rc = pc_write_v2_stream_fd(fd, stage, PC_V2_IO_CHUNK, segs, ns, pad_bytes);
    if (rc != 0 && used_odirect) {
        /* Some virtual/overlay filesystems accept open(O_DIRECT) then EINVAL on write -> buffered fallback */
        close(fd);
        used_odirect = false;
        fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd >= 0) {
            rc = pc_write_v2_stream_fd(fd, stage, PC_V2_IO_CHUNK, segs, ns, pad_bytes);
        }
    }
    if (fd >= 0) {
        if (rc == 0) {
            (void)fdatasync(fd);
#ifdef POSIX_FADV_DONTNEED
            if (!used_odirect) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        }
        close(fd);
    }
    free(stage);
    if (rc != 0) return -1;
    if (out_file_bytes) *out_file_bytes = aligned_len;
    return 0;
}

typedef struct pc_od_reader {
    int      fd;
    bool     used_odirect;
    uint8_t *buf;
    size_t   cap;
    size_t   pos;
    size_t   valid;
} pc_od_reader_t;

static int pc_od_read_exact(pc_od_reader_t *r, void *dst, size_t len) {
    uint8_t *out = (uint8_t *)dst;
    size_t done = 0u;
    while (done < len) {
        if (r->pos < r->valid) {
            size_t avail = r->valid - r->pos;
            size_t take  = len - done;
            if (take > avail) take = avail;
            memcpy(out + done, r->buf + r->pos, take);
            r->pos += take;
            done   += take;
            continue;
        }
        r->pos = 0u;
        r->valid = 0u;
        ssize_t n = read(r->fd, r->buf, r->cap);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        r->valid = (size_t)n;
    }
    return 0;
}

static uint8_t *pc_od_alloc_and_read(pc_od_reader_t *r, uint64_t bytes) {
    if (bytes == 0ULL) return NULL;
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) return NULL;
    if (pc_od_read_exact(r, buf, (size_t)bytes) != 0) {
        free(buf);
        return NULL;
    }
    return buf;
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

void q4_prefix_mix_dense_overlay_fp(uint8_t base_fp_in[256],
                                    const uint8_t overlay_sha256[32]) {
    if (!base_fp_in || !overlay_sha256) return;
    base_fp_in[144] = 'Q';
    base_fp_in[145] = '4';
    base_fp_in[146] = 'S';
    base_fp_in[147] = 'C';
    memcpy(base_fp_in + 148, overlay_sha256, 32u);
}

static bool pc_hdr_matches_moe(const q4_pc_hdr_t *h, const q4_prefix_cache_t *pc) {
    uint8_t hr = h->moe_top_k ? h->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t hk = h->moe_k_train ? h->moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    uint8_t hc = h->moe_norm_cal;
    return (hr == pc->moe_top_k && hk == pc->moe_k_train && hc == pc->moe_norm_cal);
}

static bool pc_ram_entry_matches_ctx(const pc_ram_entry_t *re, const q4_prefix_cache_t *pc) {
    return memcmp(re->model_fp_sha256, pc->model_fp, 32u) == 0 &&
           re->moe_top_k    == pc->moe_top_k &&
           re->moe_k_train  == pc->moe_k_train &&
           re->moe_norm_cal == pc->moe_norm_cal;
}

static int pc_state_clone(const q4_prefix_state_t *src, q4_prefix_state_t *dst) {
    if (!src || !dst) return -1;
    memset(dst, 0, sizeof(*dst));
    dst->kv_format       = src->kv_format;
    dst->gdn_state_dtype = src->gdn_state_dtype;
    dst->seq_len         = src->seq_len;
    dst->mtp_seq_len     = src->mtp_seq_len;
    dst->df_ctx_len      = src->df_ctx_len;
    dst->df_epoch        = src->df_epoch;
    memcpy(dst->ngram_window, src->ngram_window, sizeof(dst->ngram_window));
    dst->has_rng         = src->has_rng;
    memcpy(dst->rng_state, src->rng_state, sizeof(dst->rng_state));
    dst->moe_top_k       = src->moe_top_k;
    dst->moe_k_train     = src->moe_k_train;
    dst->moe_norm_cal    = src->moe_norm_cal;
    dst->kv_bytes        = src->kv_bytes;
    dst->gdn_s_bytes     = src->gdn_s_bytes;
    dst->gdn_conv_bytes  = src->gdn_conv_bytes;
    dst->ple_conv_bytes  = src->ple_conv_bytes;
    dst->aux_bytes       = src->aux_bytes;

    if (src->kv_bytes) {
        if (!src->kv_data) goto oom;
        dst->kv_data = (uint8_t *)malloc((size_t)src->kv_bytes);
        if (!dst->kv_data) goto oom;
        memcpy(dst->kv_data, src->kv_data, (size_t)src->kv_bytes);
    }
    if (src->gdn_s_bytes) {
        if (!src->gdn_s_data) goto oom;
        dst->gdn_s_data = (uint8_t *)malloc((size_t)src->gdn_s_bytes);
        if (!dst->gdn_s_data) goto oom;
        memcpy(dst->gdn_s_data, src->gdn_s_data, (size_t)src->gdn_s_bytes);
    }
    if (src->gdn_conv_bytes) {
        if (!src->gdn_conv_data) goto oom;
        dst->gdn_conv_data = (uint8_t *)malloc((size_t)src->gdn_conv_bytes);
        if (!dst->gdn_conv_data) goto oom;
        memcpy(dst->gdn_conv_data, src->gdn_conv_data, (size_t)src->gdn_conv_bytes);
    }
    if (src->ple_conv_bytes) {
        if (!src->ple_conv_data) goto oom;
        dst->ple_conv_data = (uint8_t *)malloc((size_t)src->ple_conv_bytes);
        if (!dst->ple_conv_data) goto oom;
        memcpy(dst->ple_conv_data, src->ple_conv_data, (size_t)src->ple_conv_bytes);
    }
    if (src->aux_bytes) {
        if (!src->aux_data) goto oom;
        dst->aux_data = (uint8_t *)malloc((size_t)src->aux_bytes);
        if (!dst->aux_data) goto oom;
        memcpy(dst->aux_data, src->aux_data, (size_t)src->aux_bytes);
    }
    return 0;
oom:
    q4_prefix_state_free(dst);
    return -1;
}

static void ram_free_slot_locked(q4_prefix_cache_t *pc, uint32_t idx, bool count_evict) {
    if (idx >= pc->n_ram_entries) return;
    pc_ram_entry_t *re = &pc->ram[idx];
    free(re->tokens);
    q4_prefix_state_free(&re->state);
    if (pc->total_ram_bytes >= re->ram_bytes) pc->total_ram_bytes -= re->ram_bytes;
    else pc->total_ram_bytes = 0ULL;
    if (count_evict) pc->stat_ram_evictions++;
    uint32_t last = --pc->n_ram_entries;
    if (idx < last) {
        pc->ram[idx] = pc->ram[last];
    }
    memset(&pc->ram[last], 0, sizeof(pc->ram[last]));
}

static uint32_t ram_evict_all_locked(q4_prefix_cache_t *pc, bool count_evict) {
    uint32_t n = pc->n_ram_entries;
    while (pc->n_ram_entries > 0u) {
        ram_free_slot_locked(pc, pc->n_ram_entries - 1u, count_evict);
    }
    return n;
}

static bool ram_mem_pressure_evict_locked(q4_prefix_cache_t *pc) {
    if (pc->ram_min_avail_mb <= 0.0) return false;
    q4_sys_info_t si;
    q4_read_sys_info(&si);
    if (si.mem_avail_mb > 0.0 && si.mem_avail_mb < pc->ram_min_avail_mb) {
        (void)ram_evict_all_locked(pc, true);
        return true;
    }
    return false;
}

/* #643: Two-tier L0/L1 eviction policy for ram_max_slots >= 2:
 * Keep Q4_PC_ANCHOR_SYSTEM sticky in L0 while rotating non-SYSTEM turn anchors in L1+. */
static uint32_t ram_pick_victim_locked(const q4_prefix_cache_t *pc, uint8_t incoming_kind) {
    if (pc->ram_max_slots >= 2u && incoming_kind != (uint8_t)Q4_PC_ANCHOR_SYSTEM) {
        uint32_t non_sys_vic = UINT32_MAX;
        for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
            if (pc->ram[i].anchor_kind != (uint8_t)Q4_PC_ANCHOR_SYSTEM) {
                if (non_sys_vic == UINT32_MAX ||
                    pc->ram[i].last_used_ns < pc->ram[non_sys_vic].last_used_ns) {
                    non_sys_vic = i;
                }
            }
        }
        if (non_sys_vic != UINT32_MAX) return non_sys_vic;
    }
    uint32_t vic = 0u;
    for (uint32_t i = 1u; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].last_used_ns < pc->ram[vic].last_used_ns) vic = i;
    }
    return vic;
}

static bool ram_has_close_prethink_sibling_locked(const q4_prefix_cache_t *pc,
                                                  const int32_t *tokens,
                                                  uint32_t n_tokens) {
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        const pc_ram_entry_t *re = &pc->ram[i];
        if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK &&
            pc_ram_entry_matches_ctx(re, pc) &&
            re->n_tokens > 0u && re->n_tokens < n_tokens &&
            (n_tokens - re->n_tokens) <= 4u &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)re->n_tokens * sizeof(int32_t)) == 0) {
            return true;
        }
    }
    return false;
}

static void ram_put_common_locked(q4_prefix_cache_t *pc,
                                  const int32_t *tokens, uint32_t n_tokens,
                                  const uint8_t prefix_sha256[32],
                                  uint8_t anchor_kind,
                                  const q4_prefix_state_t *src_const,
                                  q4_prefix_state_t *src_move,
                                  uint64_t now_ns) {
    const q4_prefix_state_t *state = src_move ? (const q4_prefix_state_t *)src_move : src_const;
    if (!pc || pc->ram_max_slots == 0u || !tokens || n_tokens == 0u || !state) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }
    if (ram_mem_pressure_evict_locked(pc)) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }

    const uint64_t entry_bytes = (uint64_t)n_tokens * sizeof(int32_t)
                               + state->kv_bytes + state->gdn_s_bytes
                               + state->gdn_conv_bytes + state->ple_conv_bytes
                               + state->aux_bytes;
    /* Sanity cap: refuse caching any single entry > 512 MiB in RAM */
    if (entry_bytes > (512ULL << 20)) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }

    /* Check if identical key already resides in RAM LRU -> refresh in place */
    int32_t exist = -1;
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (re->n_tokens == n_tokens &&
            memcmp(re->prefix_sha256, prefix_sha256, 32u) == 0 &&
            pc_ram_entry_matches_ctx(re, pc) &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            exist = (int32_t)i;
            break;
        }
    }

    /* #643: When RAM is full, never let a trailing EXACT anchor within <=4 tokens evict its
     * own PRE_THINK sibling (or L0 SYSTEM anchor), since same-prompt hits use PRE_THINK! */
    if (exist < 0 && pc->n_ram_entries >= pc->ram_max_slots &&
        anchor_kind == (uint8_t)Q4_PC_ANCHOR_EXACT &&
        ram_has_close_prethink_sibling_locked(pc, tokens, n_tokens)) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }

    int32_t *tok_copy = (int32_t *)malloc((size_t)n_tokens * sizeof(int32_t));
    if (!tok_copy) {
        if (src_move) q4_prefix_state_free(src_move);
        return;
    }
    memcpy(tok_copy, tokens, (size_t)n_tokens * sizeof(int32_t));

    q4_prefix_state_t st_owned;
    if (src_move) {
        st_owned = *src_move;
        memset(src_move, 0, sizeof(*src_move));
        src_move->ngram_window[0] = src_move->ngram_window[1] = src_move->ngram_window[2] = -1;
    } else if (pc_state_clone(src_const, &st_owned) != 0) {
        free(tok_copy);
        return;
    }

    if (exist >= 0) {
        ram_free_slot_locked(pc, (uint32_t)exist, false);
    } else {
        while (pc->n_ram_entries >= pc->ram_max_slots && pc->n_ram_entries > 0u) {
            uint32_t vic = ram_pick_victim_locked(pc, anchor_kind);
            ram_free_slot_locked(pc, vic, true);
        }
    }

    pc_ram_entry_t *dst = &pc->ram[pc->n_ram_entries++];
    memset(dst, 0, sizeof(*dst));
    memcpy(dst->model_fp_sha256, pc->model_fp, 32u);
    memcpy(dst->prefix_sha256, prefix_sha256, 32u);
    dst->moe_top_k    = pc->moe_top_k;
    dst->moe_k_train  = pc->moe_k_train;
    dst->moe_norm_cal = pc->moe_norm_cal;
    dst->anchor_kind  = anchor_kind;
    dst->n_tokens     = n_tokens;
    dst->tokens       = tok_copy;
    dst->state        = st_owned;
    dst->ram_bytes    = entry_bytes;
    dst->last_used_ns = now_ns ? now_ns : q4_now_ns();
    pc->total_ram_bytes += entry_bytes;
}

uint32_t q4_prefix_select_default_ram_slots(bool serve_mode,
                                            bool explicit_set,
                                            uint32_t requested_slots,
                                            double mem_total_mb,
                                            double mem_avail_mb) {
    if (explicit_set) {
        return (requested_slots > Q4_PREFIX_CACHE_MAX_RAM_SLOTS)
             ? Q4_PREFIX_CACHE_MAX_RAM_SLOTS : requested_slots;
    }
    if (serve_mode &&
        mem_total_mb >= Q4_PREFIX_RAM_MIN_TOTAL_MB &&
        mem_avail_mb >= Q4_PREFIX_RAM_MIN_AVAIL_MB) {
        return 2u;
    }
    return 0u;
}

void q4_prefix_cache_set_ram_slots(q4_prefix_cache_t *pc, uint32_t max_ram_slots) {
    if (!pc) return;
    if (max_ram_slots > Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
        max_ram_slots = Q4_PREFIX_CACHE_MAX_RAM_SLOTS;
    }
    pthread_mutex_lock(&pc->mu);
    pc->ram_max_slots = max_ram_slots;
    while (pc->n_ram_entries > pc->ram_max_slots && pc->n_ram_entries > 0u) {
        uint32_t vic = ram_pick_victim_locked(pc, (uint8_t)Q4_PC_ANCHOR_EXACT);
        ram_free_slot_locked(pc, vic, true);
    }
    pthread_mutex_unlock(&pc->mu);
}

void q4_prefix_cache_set_mem_guard_mb(q4_prefix_cache_t *pc, double min_avail_mb) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->ram_min_avail_mb = (min_avail_mb > 0.0) ? min_avail_mb : 0.0;
    pthread_mutex_unlock(&pc->mu);
}

uint32_t q4_prefix_cache_check_mem_pressure(q4_prefix_cache_t *pc, double mem_avail_mb) {
    if (!pc) return 0u;
    double avail = mem_avail_mb;
    if (avail < 0.0) {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        avail = si.mem_avail_mb;
    }
    uint32_t evicted = 0u;
    pthread_mutex_lock(&pc->mu);
    double thresh = (pc->ram_min_avail_mb > 0.0) ? pc->ram_min_avail_mb : Q4_PREFIX_RAM_MIN_AVAIL_MB;
    if (avail >= 0.0 && avail < thresh && pc->n_ram_entries > 0u) {
        evicted = ram_evict_all_locked(pc, true);
    }
    pthread_mutex_unlock(&pc->mu);
    return evicted;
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
    for (uint32_t i = pc->n_ram_entries; i > 0u; i--) {
        if (!pc_ram_entry_matches_ctx(&pc->ram[i - 1u], pc)) {
            ram_free_slot_locked(pc, i - 1u, true);
        }
    }
    pthread_mutex_unlock(&pc->mu);
}

static q4_prefix_cache_t *pc_open_common(const char *dir_path,
                                         const uint8_t model_fp_sha256[32],
                                         uint32_t max_entries,
                                         uint32_t max_disk_mb,
                                         bool state_v2_mode,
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
    pc->moe_top_k        = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train      = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal     = moe_norm_cal;
    pc->max_entries      = max_entries ? max_entries : (state_v2_mode ? 64u : 32u);
    pc->state_v2_mode    = state_v2_mode;
    pc->ram_only_mode    = false;
    pc->max_disk_bytes   = (max_disk_mb > 0u) ? ((uint64_t)max_disk_mb * 1024ULL * 1024ULL) : 0ULL;
    pc->ram_max_slots    = 0u;
    pc->ram_min_avail_mb = Q4_PREFIX_RAM_MIN_AVAIL_MB;
    pthread_mutex_init(&pc->mu, NULL);

    /* Index existing matching .q4pc / .q4state checkpoint files across restarts (and unlink orphan *.tmp) */
    DIR *dp = opendir(pc->dir);
    if (dp) {
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            if (strstr(de->d_name, ".q4pc.tmp.") != NULL ||
                strstr(de->d_name, ".q4state.tmp.") != NULL ||
                has_suffix(de->d_name, ".tmp")) {
                char tfp[640];
                int twn = snprintf(tfp, sizeof(tfp), "%s/%s", pc->dir, de->d_name);
                if (twn > 0 && (size_t)twn < sizeof(tfp)) {
                    struct stat tst;
                    if (stat(tfp, &tst) == 0 && S_ISREG(tst.st_mode)) {
                        (void)unlink(tfp);
                    }
                }
                continue;
            }
            const bool is_q4pc    = has_suffix(de->d_name, ".q4pc");
            const bool is_q4state = has_suffix(de->d_name, ".q4state");
            if (!is_q4pc && !is_q4state) continue;
            if (state_v2_mode && !is_q4state) continue;
            if (!state_v2_mode && !is_q4pc) continue;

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
            bool hdr_v2 = false;
            bool ok = (read_all_fd(fd, &h, sizeof(h)) == 0) &&
                      pc_hdr_magic_ok(&h, &hdr_v2) &&
                      (hdr_v2 == state_v2_mode) &&
                      h.n_tokens > 0 &&
                      memcmp(h.model_fp_sha256, pc->model_fp, 32) == 0 &&
                      pc_hdr_matches_moe(&h, pc);
            close(fd);
            if (!ok) continue;

            uint64_t raw_sz = (uint64_t)sizeof(q4_pc_hdr_t) + (uint64_t)h.n_tokens * sizeof(int32_t)
                            + h.kv_bytes + h.gdn_s_bytes + h.gdn_conv_bytes
                            + h.ple_conv_bytes + h.aux_bytes;
            uint64_t expect_sz = hdr_v2 ? pc_align_up_4k(raw_sz) : raw_sz;
            if ((uint64_t)st.st_size != expect_sz) continue;

            pc_index_entry_t ie;
            memset(&ie, 0, sizeof(ie));
            snprintf(ie.path, sizeof(ie.path), "%s", fp);
            memcpy(ie.prefix_sha256, h.prefix_sha256, 32);
            ie.n_tokens     = h.n_tokens;
            ie.anchor_kind  = (uint8_t)h.anchor_kind;
            ie.file_bytes   = (uint64_t)st.st_size;
            ie.last_used_ns = h.created_ns ? h.created_ns : pc_next_ts_locked(pc);
            if (ie.last_used_ns > pc->last_ts_ns) pc->last_ts_ns = ie.last_used_ns;
            (void)index_add_or_update(pc, &ie);
        }
        closedir(dp);
    }
    return pc;
}

q4_prefix_cache_t *q4_prefix_cache_open_ex(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal) {
    return pc_open_common(dir_path, model_fp_sha256, max_entries, 0u, false,
                          moe_top_k, moe_k_train, moe_norm_cal);
}

q4_prefix_cache_t *q4_prefix_cache_open_v2(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint32_t max_disk_mb,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal) {
    return pc_open_common(dir_path, model_fp_sha256, max_entries,
                          max_disk_mb ? max_disk_mb : Q4_STATE_CACHE_DEF_MB, true,
                          moe_top_k, moe_k_train, moe_norm_cal);
}

q4_prefix_cache_t *q4_prefix_cache_open_ram_only(const uint8_t model_fp_sha256[32],
                                                 uint32_t max_ram_slots,
                                                 uint8_t moe_top_k,
                                                 uint8_t moe_k_train,
                                                 uint8_t moe_norm_cal) {
    q4_prefix_cache_t *pc = (q4_prefix_cache_t *)calloc(1, sizeof(*pc));
    if (!pc) return NULL;
    if (model_fp_sha256) memcpy(pc->model_fp, model_fp_sha256, 32);
    pc->moe_top_k        = moe_top_k ? moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_k_train      = moe_k_train ? moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    pc->moe_norm_cal     = moe_norm_cal;
    pc->max_entries      = 0u;
    pc->state_v2_mode    = false;
    pc->ram_only_mode    = true;
    pc->max_disk_bytes   = 0ULL;
    uint32_t rs          = max_ram_slots ? max_ram_slots : 2u;
    if (rs > Q4_PREFIX_CACHE_MAX_RAM_SLOTS) rs = Q4_PREFIX_CACHE_MAX_RAM_SLOTS;
    pc->ram_max_slots    = rs;
    pc->ram_min_avail_mb = Q4_PREFIX_RAM_MIN_AVAIL_MB;
    pthread_mutex_init(&pc->mu, NULL);
    return pc;
}

void q4_prefix_cache_set_max_disk_mb(q4_prefix_cache_t *pc, uint32_t max_disk_mb) {
    if (!pc) return;
    pthread_mutex_lock(&pc->mu);
    pc->max_disk_bytes = (max_disk_mb > 0u) ? ((uint64_t)max_disk_mb * 1024ULL * 1024ULL) : 0ULL;
    if (pc->max_disk_bytes > 0ULL) index_evict_budget_locked(pc);
    pthread_mutex_unlock(&pc->mu);
}

q4_prefix_cache_t *q4_prefix_cache_open(const char *dir_path,
                                        const uint8_t model_fp_sha256[32],
                                        uint32_t max_entries) {
    return q4_prefix_cache_open_ex(dir_path, model_fp_sha256, max_entries,
                                   (uint8_t)Q4_TOP_K_EXPERTS, (uint8_t)Q4_TOP_K_EXPERTS, Q4_MOE_CAL_OFF);
}

void q4_prefix_cache_close(q4_prefix_cache_t *pc) {
    if (!pc) return;
    (void)ram_evict_all_locked(pc, false);
    free(pc->entries);
    pthread_mutex_destroy(&pc->mu);
    free(pc);
}

static int pc_save_impl(q4_prefix_cache_t *pc,
                        const int32_t *tokens, uint32_t n_tokens,
                        q4_pc_anchor_kind_t anchor_kind,
                        const q4_prefix_state_t *state_const,
                        q4_prefix_state_t *state_move,
                        bool ram_only_override) {
    const q4_prefix_state_t *state = state_move ? (const q4_prefix_state_t *)state_move : state_const;
    if (!pc || !tokens || n_tokens == 0 || !state) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }
    /* #432 (nefon PR #8): never persist prefixes containing visual pad IDs (248056/248057)
     * because identical pad token IDs carry different pixel embeddings across turns. */
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }
    if ((state->kv_bytes && !state->kv_data) ||
        (state->gdn_s_bytes && !state->gdn_s_data) ||
        (state->gdn_conv_bytes && !state->gdn_conv_data) ||
        (state->ple_conv_bytes && !state->ple_conv_data) ||
        (state->aux_bytes && !state->aux_data)) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }

    const bool skip_disk = ram_only_override || pc->ram_only_mode || pc->dir[0] == '\0';
    uint8_t prefix_sha[32];
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), prefix_sha);

    int32_t norm_ng[3];
    norm_ng[0] = (n_tokens >= 3u) ? tokens[n_tokens - 3u] : state->ngram_window[0];
    norm_ng[1] = (n_tokens >= 2u) ? tokens[n_tokens - 2u] : state->ngram_window[1];
    norm_ng[2] = tokens[n_tokens - 1u];

    uint8_t sr = state->moe_top_k ? state->moe_top_k : pc->moe_top_k;
    uint8_t sk = state->moe_k_train ? state->moe_k_train : pc->moe_k_train;
    uint8_t sc = state->moe_top_k ? state->moe_norm_cal : pc->moe_norm_cal;

    if (skip_disk) {
        /* Wave-15B RAM-only L1 save (0 B flash wear for POST /api/prewarm & RAM-only caches!) */
        pthread_mutex_lock(&pc->mu);
        uint64_t ts = pc_next_ts_locked(pc);
        if (pc->ram_max_slots > 0u) {
            if (state_move) {
                memcpy(state_move->ngram_window, norm_ng, sizeof(norm_ng));
                state_move->moe_top_k    = sr ? sr : (uint8_t)Q4_TOP_K_EXPERTS;
                state_move->moe_k_train  = sk ? sk : (uint8_t)Q4_TOP_K_EXPERTS;
                state_move->moe_norm_cal = sc;
                ram_put_common_locked(pc, tokens, n_tokens, prefix_sha,
                                      (uint8_t)anchor_kind, NULL, state_move, ts);
            } else {
                q4_prefix_state_t norm_st = *state;
                memcpy(norm_st.ngram_window, norm_ng, sizeof(norm_ng));
                norm_st.moe_top_k    = sr ? sr : (uint8_t)Q4_TOP_K_EXPERTS;
                norm_st.moe_k_train  = sk ? sk : (uint8_t)Q4_TOP_K_EXPERTS;
                norm_st.moe_norm_cal = sc;
                ram_put_common_locked(pc, tokens, n_tokens, prefix_sha,
                                      (uint8_t)anchor_kind, &norm_st, NULL, ts);
            }
        } else if (state_move) {
            q4_prefix_state_free(state_move);
        }
        pc->stat_saves++;
        if (anchor_kind == Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_saves++;
        if (anchor_kind == Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_saves++;
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic           = pc->state_v2_mode ? Q4_MAGIC_STATE_V2 : Q4_MAGIC_PREFIX_CACHE;
    h.version         = pc->state_v2_mode ? Q4_STATE_V2_VER   : Q4_PREFIX_CACHE_VER;
    h.header_bytes    = sizeof(q4_pc_hdr_t);
    h.anchor_kind     = (uint32_t)anchor_kind;
    h.n_tokens        = n_tokens;
    h.kv_format       = state->kv_format;
    h.gdn_state_dtype = state->gdn_state_dtype;
    h.seq_len         = state->seq_len;
    h.mtp_seq_len     = state->mtp_seq_len;
    h.df_ctx_len      = state->df_ctx_len;
    h.df_epoch        = state->df_epoch;
    h.reserved0       = pc->state_v2_mode ? Q4_STATE_V2_ALIGN : 0u;
    memcpy(h.ngram_window, norm_ng, sizeof(norm_ng));
    h.has_rng         = state->has_rng ? 1u : 0u;
    if (state->has_rng) memcpy(h.rng_state, state->rng_state, sizeof(h.rng_state));
    if (sr == (uint8_t)Q4_TOP_K_EXPERTS && sk == (uint8_t)Q4_TOP_K_EXPERTS && sc == Q4_MOE_CAL_OFF) {
        h.moe_top_k = 0u; h.moe_k_train = 0u; h.moe_norm_cal = 0u;
    } else {
        h.moe_top_k = sr; h.moe_k_train = sk; h.moe_norm_cal = sc;
    }
    h.kv_bytes        = state->kv_bytes;
    h.gdn_s_bytes     = state->gdn_s_bytes;
    h.gdn_conv_bytes  = state->gdn_conv_bytes;
    h.ple_conv_bytes  = state->ple_conv_bytes;
    h.aux_bytes       = state->aux_bytes;
    pthread_mutex_lock(&pc->mu);
    h.created_ns      = pc_next_ts_locked(pc);
    pthread_mutex_unlock(&pc->mu);
    memcpy(h.model_fp_sha256, pc->model_fp, 32);
    memcpy(h.prefix_sha256, prefix_sha, 32);
    compute_payload_digest(tokens, n_tokens, state, h.payload_sha256);

    static const char hx[] = "0123456789abcdef";
    char hex16[17];
    for (int i = 0; i < 8; i++) {
        hex16[i * 2]     = hx[(h.prefix_sha256[i] >> 4) & 0xFu];
        hex16[i * 2 + 1] = hx[h.prefix_sha256[i] & 0xFu];
    }
    hex16[16] = '\0';

    char final_path[640], tmp_path[672];
    const char *tag = q4_pc_anchor_kind_to_str((uint8_t)anchor_kind);
    const char *ext = pc->state_v2_mode ? "q4state" : "q4pc";
    int fn;
    if (h.moe_top_k == 0u && h.moe_k_train == 0u && h.moe_norm_cal == 0u) {
        fn = snprintf(final_path, sizeof(final_path), "%s/%s_%u_%s.%s",
                      pc->dir, hex16, n_tokens, tag, ext);
    } else {
        fn = snprintf(final_path, sizeof(final_path), "%s/%s_%u_%s_k%u_%u_c%u.%s",
                      pc->dir, hex16, n_tokens, tag,
                      (unsigned)h.moe_top_k, (unsigned)h.moe_k_train, (unsigned)h.moe_norm_cal, ext);
    }
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d.%llu",
                      final_path, (int)getpid(), (unsigned long long)(h.created_ns & 0xFFFFu));
    if (fn <= 0 || (size_t)fn >= sizeof(final_path) || tn <= 0 || (size_t)tn >= sizeof(tmp_path)) {
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }

    uint64_t fsz = 0ULL;
    int rc = 0;
    if (pc->state_v2_mode) {
        rc = pc_write_v2_odirect(tmp_path, &h, tokens, n_tokens, state, &fsz);
    } else {
        int fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
        if (fd < 0) {
            if (state_move) q4_prefix_state_free(state_move);
            return -1;
        }
        rc = write_all_fd(fd, &h, sizeof(h));
        if (rc == 0) rc = write_all_fd(fd, tokens, (size_t)n_tokens * sizeof(int32_t));
        if (rc == 0 && state->kv_bytes)       rc = write_all_fd(fd, state->kv_data, (size_t)state->kv_bytes);
        if (rc == 0 && state->gdn_s_bytes)    rc = write_all_fd(fd, state->gdn_s_data, (size_t)state->gdn_s_bytes);
        if (rc == 0 && state->gdn_conv_bytes) rc = write_all_fd(fd, state->gdn_conv_data, (size_t)state->gdn_conv_bytes);
        if (rc == 0 && state->ple_conv_bytes) rc = write_all_fd(fd, state->ple_conv_data, (size_t)state->ple_conv_bytes);
        if (rc == 0 && state->aux_bytes)      rc = write_all_fd(fd, state->aux_data, (size_t)state->aux_bytes);
        close(fd);
        fsz = sizeof(q4_pc_hdr_t) + (uint64_t)n_tokens * sizeof(int32_t)
            + state->kv_bytes + state->gdn_s_bytes + state->gdn_conv_bytes
            + state->ple_conv_bytes + state->aux_bytes;
    }
    if (rc != 0 || rename(tmp_path, final_path) != 0) {
        (void)unlink(tmp_path);
        if (state_move) q4_prefix_state_free(state_move);
        return -1;
    }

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
    if (irc == 0 && pc->ram_max_slots > 0u) {
        if (state_move) {
            memcpy(state_move->ngram_window, h.ngram_window, sizeof(state_move->ngram_window));
            state_move->moe_top_k    = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
            state_move->moe_k_train  = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
            state_move->moe_norm_cal = h.moe_norm_cal;
            ram_put_common_locked(pc, tokens, n_tokens, h.prefix_sha256,
                                  (uint8_t)anchor_kind, NULL, state_move, h.created_ns);
        } else {
            q4_prefix_state_t norm_st = *state;
            memcpy(norm_st.ngram_window, h.ngram_window, sizeof(norm_st.ngram_window));
            norm_st.moe_top_k    = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
            norm_st.moe_k_train  = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
            norm_st.moe_norm_cal = h.moe_norm_cal;
            ram_put_common_locked(pc, tokens, n_tokens, h.prefix_sha256,
                                  (uint8_t)anchor_kind, &norm_st, NULL, h.created_ns);
        }
    } else if (state_move) {
        q4_prefix_state_free(state_move);
    }
    pc->stat_saves++;
    if (anchor_kind == Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_saves++;
    if (anchor_kind == Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_saves++;
    pthread_mutex_unlock(&pc->mu);
    return irc;
}

int q4_prefix_cache_save(q4_prefix_cache_t *pc,
                         const int32_t *tokens, uint32_t n_tokens,
                         q4_pc_anchor_kind_t anchor_kind,
                         const q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, state, NULL, false);
}

int q4_prefix_cache_save_move(q4_prefix_cache_t *pc,
                              const int32_t *tokens, uint32_t n_tokens,
                              q4_pc_anchor_kind_t anchor_kind,
                              q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, NULL, state, false);
}

int q4_prefix_cache_save_ram_only(q4_prefix_cache_t *pc,
                                  const int32_t *tokens, uint32_t n_tokens,
                                  q4_pc_anchor_kind_t anchor_kind,
                                  const q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, state, NULL, true);
}

int q4_prefix_cache_save_move_ram_only(q4_prefix_cache_t *pc,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       q4_pc_anchor_kind_t anchor_kind,
                                       q4_prefix_state_t *state) {
    return pc_save_impl(pc, tokens, n_tokens, anchor_kind, NULL, state, true);
}

bool q4_prefix_cache_has_exact(q4_prefix_cache_t *pc,
                               const int32_t *tokens, uint32_t n_tokens) {
    if (!pc || !tokens || n_tokens == 0u) return false;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return false;

    uint8_t want_sha[32];
    q4_sha256(tokens, (size_t)n_tokens * sizeof(int32_t), want_sha);

    bool found = false;
    pthread_mutex_lock(&pc->mu);
    uint64_t now = pc_next_ts_locked(pc);
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (re->n_tokens == n_tokens &&
            memcmp(re->prefix_sha256, want_sha, 32u) == 0 &&
            pc_ram_entry_matches_ctx(re, pc) &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)n_tokens * sizeof(int32_t)) == 0) {
            re->last_used_ns = now;
            found = true;
            break;
        }
    }
    if (!found) {
        for (uint32_t i = 0u; i < pc->n_entries; i++) {
            pc_index_entry_t *ie = &pc->entries[i];
            if (ie->n_tokens == n_tokens &&
                memcmp(ie->prefix_sha256, want_sha, 32u) == 0) {
                ie->last_used_ns = now;
                found = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&pc->mu);
    return found;
}

typedef struct pc_cand {
    uint32_t idx;
    uint32_t n_tokens;
    uint8_t  is_ram;
} pc_cand_t;

static int cmp_cand_asc(const void *pa, const void *pb) {
    const pc_cand_t *a = (const pc_cand_t *)pa;
    const pc_cand_t *b = (const pc_cand_t *)pb;
    if (a->n_tokens < b->n_tokens) return -1;
    if (a->n_tokens > b->n_tokens) return 1;
    return 0;
}

uint32_t q4_prefix_cache_peek_best_len(q4_prefix_cache_t *pc,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       uint32_t max_match_len) {
    if (!pc || !tokens || n_tokens == 0u) return 0u;
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0u;
    uint32_t cap_len = (max_match_len > 0u && max_match_len < n_tokens) ? max_match_len : n_tokens;

    pthread_mutex_lock(&pc->mu);
    if (pc->n_entries == 0u && pc->n_ram_entries == 0u) {
        pthread_mutex_unlock(&pc->mu);
        return 0u;
    }
    uint32_t max_cands = pc->n_entries + pc->n_ram_entries;
    pc_cand_t *cands = (pc_cand_t *)malloc((size_t)max_cands * sizeof(pc_cand_t));
    if (!cands) {
        pthread_mutex_unlock(&pc->mu);
        return 0u;
    }
    uint32_t nc = 0u;
    for (uint32_t i = 0u; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens > 0u && pc->entries[i].n_tokens <= cap_len) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->entries[i].n_tokens;
            cands[nc].is_ram   = 0u;
            nc++;
        }
    }
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].n_tokens > 0u && pc->ram[i].n_tokens <= cap_len &&
            pc_ram_entry_matches_ctx(&pc->ram[i], pc)) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->ram[i].n_tokens;
            cands[nc].is_ram   = 1u;
            nc++;
        }
    }
    if (nc > 1u) qsort(cands, nc, sizeof(pc_cand_t), cmp_cand_asc);

    q4_sha256_ctx_t sh;
    q4_sha256_init(&sh);
    uint32_t hashed_toks = 0u;
    uint8_t  cur_hash[32] = {0};
    uint32_t best_len = 0u;

    for (uint32_t c = 0u; c < nc; c++) {
        uint32_t c_ntok = cands[c].n_tokens;
        if (c_ntok > hashed_toks) {
            q4_sha256_update(&sh, tokens + hashed_toks,
                             (size_t)(c_ntok - hashed_toks) * sizeof(int32_t));
            hashed_toks = c_ntok;
            q4_sha256_final(&sh, cur_hash);
        }
        if (cands[c].is_ram) {
            const pc_ram_entry_t *re = &pc->ram[cands[c].idx];
            if (memcmp(cur_hash, re->prefix_sha256, 32u) == 0 &&
                re->tokens != NULL &&
                memcmp(re->tokens, tokens, (size_t)c_ntok * sizeof(int32_t)) == 0 &&
                c_ntok > best_len) {
                best_len = c_ntok;
            }
        } else {
            const pc_index_entry_t *ie = &pc->entries[cands[c].idx];
            if (memcmp(cur_hash, ie->prefix_sha256, 32u) == 0 &&
                ie->n_tokens > best_len) {
                best_len = ie->n_tokens;
            }
        }
    }
    free(cands);
    pthread_mutex_unlock(&pc->mu);
    return best_len;
}

bool q4_prefix_cache_note_live_hit(q4_prefix_cache_t *pc,
                                   const int32_t *tokens, uint32_t matched_len) {
    if (!pc || !tokens || matched_len == 0u) return false;
    if (q4_prefix_tokens_have_visual_pad(tokens, matched_len)) return false;
    uint8_t psha[32];
    q4_sha256(tokens, (size_t)matched_len * sizeof(int32_t), psha);
    bool touched = false;
    pthread_mutex_lock(&pc->mu);
    for (uint32_t i = 0u; i < pc->n_ram_entries; i++) {
        pc_ram_entry_t *re = &pc->ram[i];
        if (re->n_tokens == matched_len &&
            pc_ram_entry_matches_ctx(re, pc) &&
            memcmp(re->prefix_sha256, psha, 32u) == 0 &&
            re->tokens != NULL &&
            memcmp(re->tokens, tokens, (size_t)matched_len * sizeof(int32_t)) == 0) {
            re->last_used_ns = q4_now_ns();
            pc->stat_lookups++;
            pc->stat_hits++;
            pc->stat_ram_hits++;
            if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
            else if (re->anchor_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM) pc->stat_system_hits++;
            touched = true;
            break;
        }
    }
    pthread_mutex_unlock(&pc->mu);
    return touched;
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

static int pc_load_best_impl(q4_prefix_cache_t *pc,
                             const int32_t *tokens, uint32_t n_tokens,
                             uint32_t max_match_len,
                             q4_prefix_state_t *out_state,
                             q4_prefix_visit_fn visit_fn,
                             void *visit_user,
                             uint32_t *out_matched_len,
                             uint8_t *out_anchor_kind,
                             bool *out_from_ram) {
    if (out_matched_len) *out_matched_len = 0;
    if (out_anchor_kind) *out_anchor_kind = 0;
    if (out_from_ram)    *out_from_ram    = false;
    if (!pc || !tokens || n_tokens == 0 || (!out_state && !visit_fn)) return -1;
    if (out_state) {
        memset(out_state, 0, sizeof(*out_state));
        out_state->ngram_window[0] = out_state->ngram_window[1] = out_state->ngram_window[2] = -1;
    }
    /* #432 (nefon PR #8): cleanly bypass prefix-cache lookup on visual prompts */
    if (q4_prefix_tokens_have_visual_pad(tokens, n_tokens)) return 0;

    uint32_t cap_len = (max_match_len > 0 && max_match_len < n_tokens) ? max_match_len : n_tokens;

    pthread_mutex_lock(&pc->mu);
    pc->stat_lookups++;
    if (pc->n_ram_entries > 0u) {
        (void)ram_mem_pressure_evict_locked(pc);
    }
    if (pc->n_entries == 0 && pc->n_ram_entries == 0) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    uint32_t max_cands = pc->n_entries + pc->n_ram_entries;
    pc_cand_t *cands = (pc_cand_t *)malloc((size_t)max_cands * sizeof(pc_cand_t));
    if (!cands) { pthread_mutex_unlock(&pc->mu); return -1; }
    uint32_t nc = 0;
    for (uint32_t i = 0; i < pc->n_entries; i++) {
        if (pc->entries[i].n_tokens > 0 && pc->entries[i].n_tokens <= cap_len) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->entries[i].n_tokens;
            cands[nc].is_ram   = 0u;
            nc++;
        }
    }
    for (uint32_t i = 0; i < pc->n_ram_entries; i++) {
        if (pc->ram[i].n_tokens > 0 && pc->ram[i].n_tokens <= cap_len &&
            pc_ram_entry_matches_ctx(&pc->ram[i], pc)) {
            cands[nc].idx      = i;
            cands[nc].n_tokens = pc->ram[i].n_tokens;
            cands[nc].is_ram   = 1u;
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
    uint32_t disk_match_len = 0u;
    uint8_t  disk_match_hash[32] = {0};
    char     match_path[640] = {0};
    uint32_t match_idx = UINT32_MAX;
    uint32_t ram_match_idx = UINT32_MAX;
    uint32_t ram_match_len = 0u;

    for (uint32_t c = 0; c < nc; c++) {
        uint32_t c_ntok = cands[c].n_tokens;
        if (c_ntok > hashed_toks) {
            q4_sha256_update(&sh, tokens + hashed_toks,
                             (size_t)(c_ntok - hashed_toks) * sizeof(int32_t));
            hashed_toks = c_ntok;
            q4_sha256_final(&sh, cur_hash);
        }
        if (cands[c].is_ram) {
            pc_ram_entry_t *re = &pc->ram[cands[c].idx];
            if (memcmp(cur_hash, re->prefix_sha256, 32) == 0 &&
                re->tokens != NULL &&
                memcmp(re->tokens, tokens, (size_t)c_ntok * sizeof(int32_t)) == 0 &&
                (ram_match_idx == UINT32_MAX || c_ntok > ram_match_len)) {
                ram_match_idx = cands[c].idx;
                ram_match_len = c_ntok;
            }
        } else {
            pc_index_entry_t *ie = &pc->entries[cands[c].idx];
            if (memcmp(cur_hash, ie->prefix_sha256, 32) == 0 &&
                (match_idx == UINT32_MAX || ie->n_tokens > disk_match_len)) {
                snprintf(match_path, sizeof(match_path), "%s", ie->path);
                match_idx      = cands[c].idx;
                disk_match_len = ie->n_tokens;
                memcpy(disk_match_hash, cur_hash, 32);
            }
        }
    }
    free(cands);

    /* Fast path (#638/#643): if longest matching prefix is resident in RAM LRU -> 0 UFS reads,
     * 0 C SHA-256, and (with visit_fn) 0 malloc / 0 intermediate 78 MiB clone! */
    if (ram_match_idx != UINT32_MAX && ram_match_len >= disk_match_len) {
        pc_ram_entry_t *re = &pc->ram[ram_match_idx];
        uint32_t m_ntok = re->n_tokens;
        uint8_t  m_kind = re->anchor_kind;
        if (visit_fn) {
            int vrc = visit_fn(visit_user, &re->state, m_ntok, m_kind, true);
            if (vrc == 0) {
                uint64_t now = pc_next_ts_locked(pc);
                re->last_used_ns = now;
                if (match_idx != UINT32_MAX && disk_match_len == ram_match_len) {
                    pc->entries[match_idx].last_used_ns = now;
                }
                pc->stat_hits++;
                pc->stat_ram_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
                pthread_mutex_unlock(&pc->mu);
                if (out_matched_len) *out_matched_len = m_ntok;
                if (out_anchor_kind) *out_anchor_kind = m_kind;
                if (out_from_ram)    *out_from_ram    = true;
                return 1;
            }
            pthread_mutex_unlock(&pc->mu);
            return 0;
        } else {
            q4_prefix_state_t cloned;
            if (pc_state_clone(&re->state, &cloned) == 0) {
                uint64_t now = pc_next_ts_locked(pc);
                re->last_used_ns = now;
                if (match_idx != UINT32_MAX && disk_match_len == ram_match_len) {
                    pc->entries[match_idx].last_used_ns = now;
                }
                pc->stat_hits++;
                pc->stat_ram_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
                if (m_kind == (uint8_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
                pthread_mutex_unlock(&pc->mu);
                *out_state = cloned;
                if (out_matched_len) *out_matched_len = m_ntok;
                if (out_anchor_kind) *out_anchor_kind = m_kind;
                if (out_from_ram)    *out_from_ram    = true;
                return 1;
            }
        }
    }

    if (match_idx == UINT32_MAX) {
        pthread_mutex_unlock(&pc->mu);
        return 0;
    }

    const uint32_t match_len = disk_match_len;
    const uint8_t *match_hash = disk_match_hash;

    q4_pc_hdr_t h;
    int32_t *stored_toks = NULL;
    q4_prefix_state_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    bool data_ok = false;

    if (pc->state_v2_mode) {
        void *raw_stage = NULL;
        size_t align = q4_page_align_bytes();
        if (align < Q4_STATE_V2_ALIGN) align = Q4_STATE_V2_ALIGN;
        if (posix_memalign(&raw_stage, align, PC_V2_IO_CHUNK) != 0 || !raw_stage) {
            pthread_mutex_unlock(&pc->mu);
            return 0;
        }
        for (int attempt = 0; attempt < 2; attempt++) {
            pc_od_reader_t r;
            memset(&r, 0, sizeof(r));
            r.fd  = -1;
            r.buf = (uint8_t *)raw_stage;
            r.cap = PC_V2_IO_CHUNK;
#if O_DIRECT != 0
            if (attempt == 0) {
                r.fd = open(match_path, O_RDONLY | O_DIRECT);
                if (r.fd >= 0) r.used_odirect = true;
            }
#endif
            if (r.fd < 0) {
                r.fd = open(match_path, O_RDONLY);
                r.used_odirect = false;
                if (r.fd < 0) break;
            }
            bool hdr_v2 = false;
            int hrc = pc_od_read_exact(&r, &h, sizeof(h));
            if (hrc != 0) {
                bool retry_buf = r.used_odirect;
                close(r.fd);
                if (retry_buf && attempt == 0) continue;
                break;
            }
            bool hdr_ok = pc_hdr_magic_ok(&h, &hdr_v2) && hdr_v2 &&
                          h.n_tokens == match_len &&
                          memcmp(h.model_fp_sha256, pc->model_fp, 32) == 0 &&
                          memcmp(h.prefix_sha256, match_hash, 32) == 0 &&
                          pc_hdr_matches_moe(&h, pc);
            if (!hdr_ok) {
                close(r.fd);
                break;
            }
            stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
            if (!stored_toks ||
                pc_od_read_exact(&r, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0 ||
                memcmp(stored_toks, tokens, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
                free(stored_toks); stored_toks = NULL;
                close(r.fd);
                break;
            }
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

            data_ok = true;
            if (h.kv_bytes)                { tmp.kv_data       = pc_od_alloc_and_read(&r, h.kv_bytes);       if (!tmp.kv_data) data_ok = false; }
            if (data_ok && h.gdn_s_bytes)  { tmp.gdn_s_data    = pc_od_alloc_and_read(&r, h.gdn_s_bytes);    if (!tmp.gdn_s_data) data_ok = false; }
            if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = pc_od_alloc_and_read(&r, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
            if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = pc_od_alloc_and_read(&r, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
            if (data_ok && h.aux_bytes)    { tmp.aux_data      = pc_od_alloc_and_read(&r, h.aux_bytes);      if (!tmp.aux_data) data_ok = false; }
#ifdef POSIX_FADV_DONTNEED
            if (!r.used_odirect) (void)posix_fadvise(r.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            close(r.fd);
            break;
        }
        free(raw_stage);
    } else {
        int fd = open(match_path, O_RDONLY);
        if (fd < 0) {
            pthread_mutex_unlock(&pc->mu);
            return 0;
        }
        /* v2.0 BS-S1: Zero-copy mmap(MAP_PRIVATE) + MADV_SEQUENTIAL visitor read for v1 .q4pc
         * when not promoting into RAM LRU (eliminates ~80-150 MiB malloc + double copy!). */
        if (visit_fn != NULL && pc->ram_max_slots == 0u) {
            struct stat mst;
            if (fstat(fd, &mst) == 0 && S_ISREG(mst.st_mode) &&
                mst.st_size >= (off_t)sizeof(q4_pc_hdr_t)) {
                size_t map_sz = (size_t)mst.st_size;
                void *mapped = mmap(NULL, map_sz, PROT_READ, MAP_PRIVATE, fd, 0);
                close(fd);
                if (mapped != MAP_FAILED) {
#ifdef MADV_SEQUENTIAL
                    (void)madvise(mapped, map_sz, MADV_SEQUENTIAL);
#endif
                    const uint8_t *base = (const uint8_t *)mapped;
                    memcpy(&h, base, sizeof(h));
                    bool hdr_v2 = false;
                    uint64_t tok_bytes = (uint64_t)h.n_tokens * sizeof(int32_t);
                    uint64_t expect_sz = (uint64_t)sizeof(q4_pc_hdr_t) + tok_bytes
                                       + h.kv_bytes + h.gdn_s_bytes + h.gdn_conv_bytes
                                       + h.ple_conv_bytes + h.aux_bytes;
                    bool hdr_ok = pc_hdr_magic_ok(&h, &hdr_v2) && !hdr_v2 &&
                                  h.n_tokens == match_len &&
                                  expect_sz == (uint64_t)map_sz &&
                                  memcmp(h.model_fp_sha256, pc->model_fp, 32) == 0 &&
                                  memcmp(h.prefix_sha256, match_hash, 32) == 0 &&
                                  pc_hdr_matches_moe(&h, pc);
                    if (hdr_ok) {
                        const int32_t *mtoks = (const int32_t *)(base + sizeof(h));
                        if (memcmp(mtoks, tokens, (size_t)tok_bytes) == 0) {
                            q4_prefix_state_t view;
                            memset(&view, 0, sizeof(view));
                            view.kv_format       = h.kv_format;
                            view.gdn_state_dtype = h.gdn_state_dtype;
                            view.seq_len         = h.seq_len;
                            view.mtp_seq_len     = h.mtp_seq_len;
                            view.df_ctx_len      = h.df_ctx_len;
                            view.df_epoch        = h.df_epoch;
                            memcpy(view.ngram_window, h.ngram_window, sizeof(view.ngram_window));
                            view.has_rng         = (h.has_rng != 0u);
                            if (view.has_rng) memcpy(view.rng_state, h.rng_state, sizeof(view.rng_state));
                            view.moe_top_k       = h.moe_top_k ? h.moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
                            view.moe_k_train     = h.moe_k_train ? h.moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
                            view.moe_norm_cal    = h.moe_norm_cal;
                            uint64_t off = (uint64_t)sizeof(h) + tok_bytes;
                            if (h.kv_bytes)       { view.kv_data       = (uint8_t *)(uintptr_t)(base + off); view.kv_bytes       = h.kv_bytes;       off += h.kv_bytes; }
                            if (h.gdn_s_bytes)    { view.gdn_s_data    = (uint8_t *)(uintptr_t)(base + off); view.gdn_s_bytes    = h.gdn_s_bytes;    off += h.gdn_s_bytes; }
                            if (h.gdn_conv_bytes) { view.gdn_conv_data = (uint8_t *)(uintptr_t)(base + off); view.gdn_conv_bytes = h.gdn_conv_bytes; off += h.gdn_conv_bytes; }
                            if (h.ple_conv_bytes) { view.ple_conv_data = (uint8_t *)(uintptr_t)(base + off); view.ple_conv_bytes = h.ple_conv_bytes; off += h.ple_conv_bytes; }
                            if (h.aux_bytes)      { view.aux_data      = (uint8_t *)(uintptr_t)(base + off); view.aux_bytes      = h.aux_bytes;      off += h.aux_bytes; }
                            uint8_t got_dig[32];
                            compute_payload_digest(mtoks, h.n_tokens, &view, got_dig);
                            if (memcmp(got_dig, h.payload_sha256, 32) == 0) {
                                int vrc = visit_fn(visit_user, &view, h.n_tokens, (uint8_t)h.anchor_kind, false);
                                (void)munmap(mapped, map_sz);
                                if (vrc != 0) {
                                    pthread_mutex_unlock(&pc->mu);
                                    return 0;
                                }
                                pc->entries[match_idx].last_used_ns = pc_next_ts_locked(pc);
                                pc->stat_hits++;
                                if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
                                if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
                                pthread_mutex_unlock(&pc->mu);
                                if (out_matched_len) *out_matched_len = h.n_tokens;
                                if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
                                if (out_from_ram)    *out_from_ram    = false;
                                return 1;
                            }
                        }
                    }
                    (void)munmap(mapped, map_sz);
                    pthread_mutex_unlock(&pc->mu);
                    return 0;
                }
                /* mmap failed -> reopen and fall through to portable read() path */
                fd = open(match_path, O_RDONLY);
                if (fd < 0) {
                    pthread_mutex_unlock(&pc->mu);
                    return 0;
                }
            }
        }
        bool hdr_v2 = false;
        bool hdr_ok = (read_all_fd(fd, &h, sizeof(h)) == 0) &&
                      pc_hdr_magic_ok(&h, &hdr_v2) && !hdr_v2 &&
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
        stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
        if (!stored_toks ||
            read_all_fd(fd, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0 ||
            memcmp(stored_toks, tokens, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
            free(stored_toks);
            close(fd);
            pthread_mutex_unlock(&pc->mu);
            return 0;
        }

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

        data_ok = true;
        if (h.kv_bytes)       { tmp.kv_data       = alloc_and_read(fd, h.kv_bytes);       if (!tmp.kv_data) data_ok = false; }
        if (data_ok && h.gdn_s_bytes)    { tmp.gdn_s_data    = alloc_and_read(fd, h.gdn_s_bytes);    if (!tmp.gdn_s_data) data_ok = false; }
        if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = alloc_and_read(fd, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
        if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = alloc_and_read(fd, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
        if (data_ok && h.aux_bytes)      { tmp.aux_data      = alloc_and_read(fd, h.aux_bytes);      if (!tmp.aux_data) data_ok = false; }
        close(fd);
    }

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

    if (visit_fn) {
        int vrc = visit_fn(visit_user, &tmp, h.n_tokens, (uint8_t)h.anchor_kind, false);
        if (vrc != 0) {
            q4_prefix_state_free(&tmp);
            pthread_mutex_unlock(&pc->mu);
            return 0;
        }
        uint64_t now_hit = pc_next_ts_locked(pc);
        pc->entries[match_idx].last_used_ns = now_hit;
        if (pc->ram_max_slots > 0u) {
            /* Zero-copy move promotion into RAM LRU after visitor finishes! */
            ram_put_common_locked(pc, tokens, h.n_tokens, h.prefix_sha256,
                                  (uint8_t)h.anchor_kind, NULL, &tmp, now_hit);
        } else {
            q4_prefix_state_free(&tmp);
        }
        pc->stat_hits++;
        if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
        if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
        pthread_mutex_unlock(&pc->mu);
        if (out_matched_len) *out_matched_len = h.n_tokens;
        if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
        if (out_from_ram)    *out_from_ram    = false;
        return 1;
    }

    uint64_t now_hit = pc_next_ts_locked(pc);
    pc->entries[match_idx].last_used_ns = now_hit;
    if (pc->ram_max_slots > 0u) {
        ram_put_common_locked(pc, tokens, h.n_tokens, h.prefix_sha256,
                              (uint8_t)h.anchor_kind, &tmp, NULL, now_hit);
    }
    pc->stat_hits++;
    if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_PRE_THINK) pc->stat_pre_think_hits++;
    if (h.anchor_kind == (uint32_t)Q4_PC_ANCHOR_SYSTEM)    pc->stat_system_hits++;
    pthread_mutex_unlock(&pc->mu);

    *out_state = tmp;
    if (out_matched_len) *out_matched_len = h.n_tokens;
    if (out_anchor_kind) *out_anchor_kind = (uint8_t)h.anchor_kind;
    if (out_from_ram)    *out_from_ram    = false;
    return 1;
}

int q4_prefix_cache_load_best(q4_prefix_cache_t *pc,
                              const int32_t *tokens, uint32_t n_tokens,
                              uint32_t max_match_len,
                              q4_prefix_state_t *out_state,
                              uint32_t *out_matched_len,
                              uint8_t *out_anchor_kind) {
    return pc_load_best_impl(pc, tokens, n_tokens, max_match_len,
                             out_state, NULL, NULL,
                             out_matched_len, out_anchor_kind, NULL);
}

int q4_prefix_cache_load_best_cb(q4_prefix_cache_t *pc,
                                 const int32_t *tokens, uint32_t n_tokens,
                                 uint32_t max_match_len,
                                 q4_prefix_visit_fn visit_fn,
                                 void *visit_user,
                                 uint32_t *out_matched_len,
                                 uint8_t *out_anchor_kind,
                                 bool *out_from_ram) {
    return pc_load_best_impl(pc, tokens, n_tokens, max_match_len,
                             NULL, visit_fn, visit_user,
                             out_matched_len, out_anchor_kind, out_from_ram);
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
    out->ram_entries      = pc->n_ram_entries;
    out->ram_max_slots    = pc->ram_max_slots;
    out->ram_bytes        = pc->total_ram_bytes;
    out->ram_hits         = pc->stat_ram_hits;
    out->ram_evictions    = pc->stat_ram_evictions;
    out->system_saves     = pc->stat_system_saves;
    out->system_hits      = pc->stat_system_hits;
    out->max_disk_bytes   = pc->max_disk_bytes;
    out->disk_evictions   = pc->stat_disk_evictions;
    out->state_v2_mode    = pc->state_v2_mode;
    out->ram_only_mode    = pc->ram_only_mode;
    pthread_mutex_unlock(&m->mu);
}

/* ============================================================================
 * #1047 Phase A: Standalone .q4state v2 Atomic Spill & Verified Restore
 * Reuses q4_pc_hdr_t (Q4_MAGIC_STATE_V2, 4096 B), 1 MiB O_DIRECT chunking,
 * and FIPS 180-4 SHA-256 verification without requiring a prefix cache dir.
 * ============================================================================ */
int q4_state_file_write_atomic_ex(const char *path,
                                  const uint8_t model_fp_sha256[32],
                                  const int32_t *tokens, uint32_t n_tokens,
                                  const q4_prefix_state_t *st,
                                  uint64_t *out_file_bytes) {
    if (out_file_bytes) *out_file_bytes = 0ULL;
    if (!path || !path[0] || !model_fp_sha256 || !st) return -1;
    if (n_tokens > 0u && !tokens) return -1;
    if ((st->kv_bytes       && !st->kv_data) ||
        (st->gdn_s_bytes    && !st->gdn_s_data) ||
        (st->gdn_conv_bytes && !st->gdn_conv_data) ||
        (st->ple_conv_bytes && !st->ple_conv_data) ||
        (st->aux_bytes      && !st->aux_data)) {
        return -1;
    }

    /* Ensure parent directory exists if path contains a directory prefix. */
    const char *slash = strrchr(path, '/');
    if (slash && slash > path) {
        size_t dlen = (size_t)(slash - path);
        if (dlen < 512u) {
            char dirbuf[512];
            memcpy(dirbuf, path, dlen);
            dirbuf[dlen] = '\0';
            if (ensure_dir_recursive(dirbuf) != 0) return -1;
        }
    }

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    h.magic           = Q4_MAGIC_STATE_V2;
    h.version         = Q4_STATE_V2_VER;
    h.header_bytes    = (uint32_t)sizeof(q4_pc_hdr_t);
    h.anchor_kind     = (uint32_t)Q4_PC_ANCHOR_EXACT;
    h.n_tokens        = n_tokens;
    h.kv_format       = st->kv_format;
    h.gdn_state_dtype = st->gdn_state_dtype;
    h.seq_len         = st->seq_len;
    h.mtp_seq_len     = st->mtp_seq_len;
    h.df_ctx_len      = st->df_ctx_len;
    h.df_epoch        = st->df_epoch;
    memcpy(h.ngram_window, st->ngram_window, sizeof(h.ngram_window));
    h.has_rng         = st->has_rng ? 1u : 0u;
    if (st->has_rng) memcpy(h.rng_state, st->rng_state, sizeof(h.rng_state));
    h.moe_top_k       = st->moe_top_k ? st->moe_top_k : (uint8_t)Q4_TOP_K_EXPERTS;
    h.moe_k_train     = st->moe_k_train ? st->moe_k_train : (uint8_t)Q4_TOP_K_EXPERTS;
    h.moe_norm_cal    = st->moe_norm_cal;
    h.kv_bytes        = st->kv_bytes;
    h.gdn_s_bytes     = st->gdn_s_bytes;
    h.gdn_conv_bytes  = st->gdn_conv_bytes;
    h.ple_conv_bytes  = st->ple_conv_bytes;
    h.aux_bytes       = st->aux_bytes;
    memcpy(h.model_fp_sha256, model_fp_sha256, 32u);

    const uint8_t empty = 0u;
    q4_sha256((tokens && n_tokens > 0u) ? (const void *)tokens : &empty,
              (size_t)n_tokens * sizeof(int32_t), h.prefix_sha256);
    compute_payload_digest(tokens, n_tokens, st, h.payload_sha256);

    const size_t path_len = strlen(path);
    const size_t tmp_cap  = path_len + 48u;
    char *tmp_path = (char *)malloc(tmp_cap);
    if (!tmp_path) return -1;
    int tn = snprintf(tmp_path, tmp_cap, "%s.tmp.%ld", path, (long)getpid());
    if (tn <= 0 || (size_t)tn >= tmp_cap) {
        free(tmp_path);
        return -1;
    }

    uint64_t fbytes = 0ULL;
    if (pc_write_v2_odirect(tmp_path, &h, tokens, n_tokens, st, &fbytes) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    if (rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        free(tmp_path);
        return -1;
    }
    free(tmp_path);
    if (out_file_bytes) *out_file_bytes = fbytes;
    return 0;
}

int q4_state_file_write_atomic(const char *path,
                               const uint8_t model_fp_sha256[32],
                               const int32_t *tokens, uint32_t n_tokens,
                               const q4_prefix_state_t *st) {
    return q4_state_file_write_atomic_ex(path, model_fp_sha256, tokens, n_tokens, st, NULL);
}

int q4_state_file_read_verified(const char *path,
                                const uint8_t model_fp_sha256[32],
                                q4_prefix_state_t *out_st,
                                int32_t **out_tokens,
                                uint32_t *out_n_tokens) {
    if (out_st)       memset(out_st, 0, sizeof(*out_st));
    if (out_tokens)   *out_tokens   = NULL;
    if (out_n_tokens) *out_n_tokens = 0u;
    if (!path || !path[0] || !out_st) return -1;

    void *raw_stage = NULL;
    size_t align = q4_page_align_bytes();
    if (align < Q4_STATE_V2_ALIGN) align = Q4_STATE_V2_ALIGN;
    if (posix_memalign(&raw_stage, align, PC_V2_IO_CHUNK) != 0 || !raw_stage) return -1;

    q4_pc_hdr_t h;
    memset(&h, 0, sizeof(h));
    int32_t *stored_toks = NULL;
    q4_prefix_state_t tmp;
    memset(&tmp, 0, sizeof(tmp));
    bool data_ok = false;

    for (int attempt = 0; attempt < 2; attempt++) {
        pc_od_reader_t r;
        memset(&r, 0, sizeof(r));
        r.fd  = -1;
        r.buf = (uint8_t *)raw_stage;
        r.cap = PC_V2_IO_CHUNK;
#if O_DIRECT != 0
        if (attempt == 0) {
            r.fd = open(path, O_RDONLY | O_DIRECT);
            if (r.fd >= 0) r.used_odirect = true;
        }
#endif
        if (r.fd < 0) {
            r.fd = open(path, O_RDONLY);
            r.used_odirect = false;
            if (r.fd < 0) break;
        }

        struct stat st_stat;
        if (fstat(r.fd, &st_stat) != 0 || st_stat.st_size < (off_t)sizeof(q4_pc_hdr_t)) {
            close(r.fd);
            break;
        }
        const uint64_t fsize = (uint64_t)st_stat.st_size;

        int hrc = pc_od_read_exact(&r, &h, sizeof(h));
        if (hrc != 0) {
            bool retry_buf = r.used_odirect;
            close(r.fd);
            if (retry_buf && attempt == 0) continue;
            break;
        }

        bool is_v2 = false;
        bool hdr_ok = pc_hdr_magic_ok(&h, &is_v2) && is_v2;
        if (hdr_ok && model_fp_sha256) {
            if (memcmp(h.model_fp_sha256, model_fp_sha256, 32u) != 0) hdr_ok = false;
        }
        if (hdr_ok && h.n_tokens > 2097152u) hdr_ok = false;

        /* Overflow-safe bounds check against actual file size BEFORE allocating! */
        if (hdr_ok) {
            const uint64_t tok_b = (uint64_t)h.n_tokens * sizeof(int32_t);
            const uint64_t s[6]  = {
                tok_b, h.kv_bytes, h.gdn_s_bytes,
                h.gdn_conv_bytes, h.ple_conv_bytes, h.aux_bytes
            };
            uint64_t need = (uint64_t)sizeof(q4_pc_hdr_t);
            for (int i = 0; i < 6; i++) {
                if (s[i] > fsize || need > fsize - s[i]) { hdr_ok = false; break; }
                need += s[i];
            }
        }
        if (!hdr_ok) {
            close(r.fd);
            break;
        }

        if (h.n_tokens > 0u) {
            stored_toks = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
            if (!stored_toks ||
                pc_od_read_exact(&r, stored_toks, (size_t)h.n_tokens * sizeof(int32_t)) != 0) {
                free(stored_toks); stored_toks = NULL;
                close(r.fd);
                break;
            }
        }

        /* Verify token-prefix digest before allocating large state payload buffers */
        {
            uint8_t got_pre[32];
            const uint8_t empty = 0u;
            q4_sha256((stored_toks && h.n_tokens > 0u) ? (const void *)stored_toks : &empty,
                      (size_t)h.n_tokens * sizeof(int32_t), got_pre);
            if (memcmp(got_pre, h.prefix_sha256, 32u) != 0) {
                free(stored_toks); stored_toks = NULL;
                close(r.fd);
                break;
            }
        }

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

        data_ok = true;
        if (h.kv_bytes)                  { tmp.kv_data       = pc_od_alloc_and_read(&r, h.kv_bytes);       if (!tmp.kv_data)       data_ok = false; }
        if (data_ok && h.gdn_s_bytes)    { tmp.gdn_s_data    = pc_od_alloc_and_read(&r, h.gdn_s_bytes);    if (!tmp.gdn_s_data)    data_ok = false; }
        if (data_ok && h.gdn_conv_bytes) { tmp.gdn_conv_data = pc_od_alloc_and_read(&r, h.gdn_conv_bytes); if (!tmp.gdn_conv_data) data_ok = false; }
        if (data_ok && h.ple_conv_bytes) { tmp.ple_conv_data = pc_od_alloc_and_read(&r, h.ple_conv_bytes); if (!tmp.ple_conv_data) data_ok = false; }
        if (data_ok && h.aux_bytes)      { tmp.aux_data      = pc_od_alloc_and_read(&r, h.aux_bytes);      if (!tmp.aux_data)      data_ok = false; }
#ifdef POSIX_FADV_DONTNEED
        if (!r.used_odirect) (void)posix_fadvise(r.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(r.fd);
        break;
    }
    free(raw_stage);

    if (data_ok) {
        uint8_t got_dig[32];
        compute_payload_digest(stored_toks, h.n_tokens, &tmp, got_dig);
        if (memcmp(got_dig, h.payload_sha256, 32u) != 0) data_ok = false;
    }

    if (!data_ok) {
        free(stored_toks);
        q4_prefix_state_free(&tmp);
        return -1;
    }

    *out_st = tmp;
    if (out_tokens) {
        *out_tokens = stored_toks;
    } else {
        free(stored_toks);
    }
    if (out_n_tokens) *out_n_tokens = h.n_tokens;
    return 0;
}

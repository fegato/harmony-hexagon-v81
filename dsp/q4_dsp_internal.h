/* q4_dsp_internal.h - Internal module interfaces for libq4_dsp_skel.so (Hexagon v81)
 * and portable host-ref parity library (libq4_host_ref.so / test_golden_host).
 * Bound directly to canonical C11 ABI headers include/q4_format.h & include/q4_ipc.h.
 */
#ifndef Q4_DSP_INTERNAL_H
#define Q4_DSP_INTERNAL_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "q4_format.h"
#include "q4_ipc.h"
#include "q4_iq_tables.h"

#ifndef Q4_STEP_FLAG_EMBD_OVERRIDE
#define Q4_STEP_FLAG_EMBD_OVERRIDE  (1u << 18)
#endif
#ifndef Q4_STEP_FLAG_MROPE_3D
#define Q4_STEP_FLAG_MROPE_3D       (1u << 19)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_DSP_MAX_WORKERS          12u
#define Q4_HVX_VEC_BYTES            Q4_ALIGN_HVX     /* 128 B */
#define Q4_HMX_CROUTON_BYTES        Q4_ALIGN_CROTON  /* 2048 B */
#define Q4_VTCM_PINNED_BYTES        (96u * 1024u)
#define Q4_VTCM_EXPERT_SLOT_FULL    (2176u * 1024u)  /* 2x2176 KiB ping-pong on 8MB VTCM */
#define Q4_DEFAULT_WATCHDOG_PCYCLES 2112000000ULL    /* ~1.0s @ 2,112 MHz SM8850 */
#define Q4_SHORTLIST_TOP_K          512u             /* Arm 10 (#246 Probe b: 100.0% R@1 @ K=512 on M=256!) */
#define Q4_MAX_LAYERS_TOTAL         41u              /* 40 trunk + 1 MTP blk.40 */

static inline uintptr_t q4_align_up_ptr(uintptr_t x, uintptr_t a) {
    return (x + (a - 1u)) & ~(a - 1u);
}

/* Exact IEEE-754 binary16 <-> binary32 & BF16 helpers (non-FTZ, preserve subnormals). */
static inline float q4_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            uint32_t scale_u = 0x33800000u; /* 2^-24 exact */
            float scale_f;
            memcpy(&scale_f, &scale_u, 4);
            float mag = (float)man * scale_f;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t q4_f32_to_f16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? ((mant >> 13) | 1u) : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t rb = 1u << (shift - 1u);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > rb || (rem == rb && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x0400u) {
            m = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
}

static inline float q4_bf16_to_f32_bits(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t q4_f32_to_bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

static inline uint64_t q4_read_pcycles(void) {
#ifdef __hexagon__
    uint64_t c;
    __asm__ volatile("%0 = c15:14" : "=r"(c));
    return c;
#else
    return 0ULL;
#endif
}

/* Exact Hexagon v68+/v81 uDMA Type 0 1D descriptor (MUST live in DDR on SM8850!). */
typedef struct __attribute__((aligned(32))) q4_udma_desc0_s {
    uint32_t next;
    uint32_t length    :24;
    uint32_t desctype  :2;
    uint32_t dstcomp   :1;
    uint32_t srccomp   :1;
    uint32_t dstbypass :1;
    uint32_t srcbypass :1;
    uint32_t order     :1;
    uint32_t dstate    :1;
    uint32_t src;
    uint32_t dst;
    uint32_t pad2d[4];
} q4_udma_desc0_t;

_Static_assert(sizeof(q4_udma_desc0_t) == 32, "q4_udma_desc0_t must be 32 bytes");

/* Hexagon v81 2D 40-bit extended-VA User-DMA descriptor (desc_type=10, verified 62.46 GB/s
 * on SM8850 across 7.50 GiB simultaneous sid=13 VA in #129/#131!). MUST live in DDR (64B stride). */
#define Q4_UDMA_DESC_TYPE_2D_VA40  10u
#define Q4_UDMA_VA40_MAX_BYTES     0x00F00000u /* 15 MiB safe contiguous row_size */

typedef struct __attribute__((aligned(32))) q4_udma_desc2d_v81_s {
    uint32_t next;             /* 32-bit DSP VA of next DDR descriptor (NULL if last) */
    uint32_t dst_stride : 24;
    uint32_t desc_size  : 2;   /* 1 = 2D (32 B descriptor) */
    uint32_t dst_comp   : 1;
    uint32_t src_comp   : 1;
    uint32_t dst_bypass : 1;
    uint32_t src_bypass : 1;
    uint32_t order      : 1;
    uint32_t done       : 1;
    uint32_t src;              /* bits [31:0] of source DSP VA */
    uint32_t dst;              /* bits [31:0] of dest DSP VA */
    uint32_t desc_type  : 8;   /* 10 = 2D 40-bit extended VA (v81+) */
    uint32_t src_upper  : 8;   /* bits [39:32] of source VA */
    uint32_t dst_upper  : 8;   /* bits [39:32] of dest VA */
    uint32_t allocation : 2;
    uint32_t reserved0  : 2;
    uint32_t transform  : 4;
    uint32_t row_size   : 24;  /* bytes per row (<= Q4_UDMA_VA40_MAX_BYTES) */
    uint32_t nrows_lo   : 8;   /* bits [7:0] of row count (1 for 1D contiguous) */
    uint32_t nrows_hi   : 8;   /* bits [15:8] of row count (0 for 1D contiguous) */
    uint32_t src_stride : 24;
    uint32_t offset     : 24;
    uint32_t reserved1  : 8;
} q4_udma_desc2d_v81_t;

_Static_assert(sizeof(q4_udma_desc2d_v81_t) == 32, "q4_udma_desc2d_v81_t must be 32 bytes");

/* Runtime-parameterized 8 MB VTCM overlays sharing [96 KiB .. usable_size). */
typedef struct {
    uint8_t *expert_buf[2];
    uint32_t expert_buf_bytes;
    int      whole_expert_mode;
    uint8_t *x_moe;
    uint32_t x_moe_bytes;
    uint8_t *y_moe;
    uint32_t y_moe_bytes;
    uint8_t *inter;
    uint32_t inter_bytes;
    uint8_t *hmx_act;
    uint8_t *hmx_wgt;
    uint8_t *hmx_out;
    uint8_t *worker_scratch;
    uint32_t worker_stride;
} q4_vtcm_mode_moe_t;

typedef struct {
    uint8_t *s_tile;
    uint32_t s_tile_bytes;
    uint32_t heads_per_tile;
    uint8_t *wy_scratch;
    uint32_t wy_bytes;
    uint8_t *wgt_buf[2];
    uint32_t wgt_buf_bytes;
    uint8_t *act_scratch;
    uint32_t act_bytes;
    uint8_t *hmx_crotons;
    uint8_t *conv_hist;
} q4_vtcm_mode_gdn_t;

typedef struct {
    uint8_t *kv_buf[2];
    uint32_t kv_buf_bytes;
    uint8_t *idx_scratch;
    uint32_t idx_bytes;
    uint8_t *wgt_buf[2];
    uint32_t wgt_buf_bytes;
    uint8_t *q_flash;
    uint32_t q_flash_bytes;
    uint8_t *hmx_crotons;
} q4_vtcm_mode_qsa_t;

typedef struct {
    void              *raw_ptr;
    uint32_t           raw_size;
    uint32_t           res_ctx_id;
    uint8_t           *base;
    uint32_t           usable_size;

    q4_vtcm_luts_t     luts;
    uint32_t          *hmx_bias_id;
    uint32_t          *hmx_bias_dyn;
    uint8_t           *benes_ctrls;
    q4_udma_desc0_t   *udma_descs;     /* Reserved slot; live uDMA descriptors live in DDR! */
    uint32_t           udma_max_descs;
    uint8_t           *pinned_scratch;
    uint32_t           pinned_stride;

    uint8_t           *overlay_base;
    uint32_t           overlay_bytes;
    q4_vtcm_mode_moe_t moe;
    q4_vtcm_mode_gdn_t gdn;
    q4_vtcm_mode_qsa_t qsa;
} q4_vtcm_arena_t;

int  q4_vtcm_acquire(q4_vtcm_arena_t *a, uint32_t want_bytes, uint32_t min_bytes, int request_hmx);
void q4_vtcm_release(q4_vtcm_arena_t *a);
void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16);
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32);

/* DMA / prefetch engine (dma_engine.c) */
typedef enum {
    Q4_DMA_BACKEND_L2FETCH = 0,
    Q4_DMA_BACKEND_UDMA    = 1
} q4_dma_backend_t;

typedef struct {
    q4_dma_backend_t backend;
    int              udma_enabled;
    q4_udma_desc0_t *desc_ring; /* DDR-resident 64B aligned on SM8850! */
    uint32_t         max_descs;
} q4_dma_ctx_t;

void     q4_dma_init(q4_dma_ctx_t *d, uint32_t max_descs, int enable_udma);
void     q4_dma_destroy(q4_dma_ctx_t *d);
int      q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              const void *src_ddr, uint32_t bytes, int bypass_l2);
int      q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                        void *dst_vtcm, const void *src_ddr, uint32_t bytes, int bypass_l2);
int      q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                                   uint64_t src_va64, uint32_t bytes, int bypass_l2);
int      q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                             void *dst_vtcm, uint64_t src_va64, uint32_t bytes, int bypass_l2);
uint32_t q4_dma_poll(const q4_dma_ctx_t *d);
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d);
void     q4_dma_l2fetch_1d(const void *ptr, uint32_t bytes);
void     q4_dma_l2fetch_2d(const void *ptr, uint32_t width, uint32_t height, uint32_t stride);
#ifdef __hexagon__
void     q4_dcache_invalidate(const void *ptr, size_t bytes);
void     q4_dcache_clean(const void *ptr, size_t bytes);
void     q4_dcache_flush_inv(const void *ptr, size_t bytes);
#else
static inline void q4_dcache_invalidate(const void *ptr, size_t bytes) { (void)ptr; (void)bytes; }
static inline void q4_dcache_clean(const void *ptr, size_t bytes)      { (void)ptr; (void)bytes; }
static inline void q4_dcache_flush_inv(const void *ptr, size_t bytes)  { (void)ptr; (void)bytes; }
#endif

/* Resolved runtime tensor view (O(1) lookup, zero strcmp at runtime!) */
typedef struct {
    const uint8_t  *data;
    const q4_tensor_desc_t *desc;
    uint32_t        plane_off[Q4_MAX_PLANES];
    uint32_t        k_cols;     /* dims[0] */
    uint32_t        n_rows;     /* dims[1] (1 for 1D tensors) */
    uint32_t        flags;
    uint32_t        fwht_seed;
    uint16_t        qtype;
    uint16_t        fwht_block_size;
    uint8_t         layout_mode;
    int8_t          scale_exp_bias;
} q4_tensor_view_t;

/* Optional host-ref on-demand expert read callback (used by test_golden_host). */
typedef const uint8_t *(*q4_host_expert_load_fn)(void *user, uint32_t layer_id,
                                                 uint32_t expert_id,
                                                 const q4_expert_desc_t *ed,
                                                 uint8_t *scratch_buf,
                                                 size_t scratch_cap);

/* Optional host-ref on-demand row read callback (token_embd / DFlash2 codebooks). */
typedef int (*q4_host_row_load_fn)(void *user, uint32_t tensor_id,
                                   uint32_t row_idx, float *out_f32, uint32_t n_cols);

/* Optional host-ref / 1M paged KV + UFS spill hooks (NULL = direct flat qsa_k/v_vaddr). */
typedef int (*q4_host_kv_store_fn)(void *user, uint32_t slot, uint32_t pos,
                                   const float *k_512, const float *v_512);
typedef int (*q4_host_kv_load_fn)(void *user, uint32_t slot, uint32_t pos,
                                  uint32_t kh, float *k_256_out, float *v_256_out);

/* Per-layer QSA indexer runtime state (10 trunk + 1 MTP = 11 instances). */
typedef struct {
    float   *ix_pooled;      /* [(ix_cap_blocks) * 128] FP32 (lazily grown or external) */
    uint32_t ix_cap_blocks;  /* Allocated block capacity (grows lazily up to 1M/4+1) */
    float    ix_tail[3 * Q4_QSA_IDX_DIM];
    float    ix_dead[Q4_QSA_IDX_DIM];
    uint32_t ix_len;         /* Number of cells committed to indexer */
    /* Snapshot for non-mutating speculative verify */
    float    snap_tail[3 * Q4_QSA_IDX_DIM];
    float    snap_dead[Q4_QSA_IDX_DIM];
    uint32_t snap_len;
    int      owns_pooled;
    int      pooled_is_fp16; /* 1 if external qsa_k_idx_vaddr stores FP16 blocks */
} q4_qsa_idx_state_t;

/* Non-mutating verify replay record (saves ~60 MiB DDR checkpoint writes!). */
typedef struct {
    uint32_t batch_k;
    uint32_t pos_start;
    int      active;
    /* Per GDN layer (30): save qkv[K, 8192] + k[K, 2048] + v[K, 4096] + gate[K, 32] + beta[K, 32] */
    float   *gdn_qkv;      /* [30, max_k, 8192] (for conv_hist replay) */
    float   *gdn_kv_norm;  /* [30, max_k, 2048 + 4096] (L2-normed k + silu v) */
    float   *gdn_gb;       /* [30, max_k, 64] (g[32], beta[32]) */
    /* PLE layer-1 normd[K, 8192] for ple_hist commit */
    float   *ple_normd;    /* [max_k, 8192] */
    /* QSA indexer incoming raw keys (FP16-rounded) [10, max_k, 128] */
    float   *qsa_ki;       /* [10, max_k, 128] */
    uint32_t max_k;
} q4_verify_shadow_t;

/* Debug capture callback / single-slot dump state */
typedef struct {
    uint32_t point;
    uint32_t layer_id;
    uint8_t *buf;
    uint64_t cap;
    uint32_t written;
    int      captured;
    /* Optional hook for host-ref golden verification (captures any tensor on-the-fly) */
    void (*on_tensor)(void *user, const char *name, uint32_t layer_id,
                      const void *data, size_t bytes);
    void *user;
} q4_debug_hook_t;

/* Quantized activation buffer (group-64 INT8 + scales + group sums for zero-bias vrmpy). */
typedef struct {
    int8_t  *q;       /* [K] 128B aligned */
    float   *d;       /* [K/64] FP32 scale per group of 64 */
    int32_t *sum_q;   /* [K/64] sum_{j=0..63} q[g*64+j] */
    uint32_t k;
} q4_act_q8_g64_t;

/* Forward-declared worker dispatch */
typedef void (*q4_work_fn_t)(void *arg, uint32_t worker_id, uint32_t n_workers);
typedef struct q4_dsp_session q4_dsp_session_t;

/* Complete model runtime context bound during Q4_OP_INIT (shared by DSP & host-ref). */
typedef struct q4_engine_ctx_s {
    q4_dsp_session_t       *sess;
    const q4_rm_header_t   *rm_hdr;
    const q4_tensor_desc_t *tensor_dir;
    const q4_expert_desc_t *expert_dir;
    const q4_dflash2_header_t *df_hdr;
    const q4_tensor_desc_t *df_tensor_dir;
    q4_mem_region_t        *regions;
    q4_state_desc_t        *state;
    q4_miss_mailbox_t      *miss_mb;

    /* O(1) tensor dispatch tables */
    q4_tensor_view_t        global_t[Q4_TID_MAX + 1u];
    q4_tensor_view_t        layer_t[Q4_MAX_LAYERS_TOTAL][96]; /* covers IDs 0..95 */
    q4_tensor_view_t        df_global_t[32];                 /* IDs 100..131 -> idx - 100 */
    q4_tensor_view_t        df_layer_t[Q4_DF_LAYERS][32];

    /* Precomputed float64 RoPE inv_freq tables */
    double                  qsa_inv_freq[32];  /* N_ROT=64 -> 32 pairs */
    double                  df_inv_freq[64];   /* N_ROT=128 -> 64 pairs */

    /* Map trunk layer_id -> compact GDN (0..29) or QSA (0..9, MTP=10) slot index */
    int8_t                  gdn_slot[Q4_MAX_LAYERS_TOTAL];
    int8_t                  qsa_slot[Q4_MAX_LAYERS_TOTAL];
    q4_qsa_idx_state_t      qsa_idx[Q4_QSA_LAYERS + 1u];

    /* Reusable scratch buffers (allocated once at init, NEVER inside token loop!) */
    uint32_t                max_batch_k;
    float                  *buf_R;       /* [max_k, 8192] 4-stream residual */
    float                  *buf_hn;      /* [max_k, 8192] HC normed residual */
    float                  *buf_hc_lo;   /* [max_k, 260]  HC down+inject */
    float                  *buf_hc_u;    /* [max_k, 8192] HC up */
    float                  *buf_mixed;   /* [max_k, 2048] mixer / MoE input */
    float                  *buf_out;     /* [max_k, 2048] mixer / MoE output */
    float                  *buf_qkvz;    /* [max_k, 12288] GDN qkv+z / QSA q+gate */
    float                  *buf_tmp_a;   /* [max_k, 8192] general scratch (PLE/GDN/QSA) */
    float                  *buf_tmp_b;   /* [max_k, 8192] general scratch */
    float                  *buf_tmp_c;   /* [max_k, 4096] general scratch */
    float                  *buf_moe_g;   /* [max_k, 512] MoE gate */
    float                  *buf_moe_u;   /* [max_k, 512] MoE up */
    float                  *buf_moe_y;   /* [max_k, 2048] single expert output */
    float                  *buf_r_mtp;   /* [8192] last MTP post-MoE 4-stream residual */
    float                  *buf_fwht_rot;/* [max_k, 8192] reusable FWHT scratch (0 malloc/tok!) */
    size_t                  buf_fwht_cap_elems;
    float                  *buf_gdn_gb;  /* [max_k, 160] reusable GDN gate/beta scratch */
    void                   *buf_moe_grp; /* reusable moe_group_t[256] (~85 KiB, 0 malloc/layer!) */
    size_t                  buf_moe_grp_bytes;
    float                  *worker_dq;   /* [Q4_DSP_MAX_WORKERS, 12288] per-worker row dequant tmp */
    int8_t                 *act_q8_buf;  /* [act_q8_cap_k, 12288] quantized activation pool */
    float                  *act_d_buf;   /* [act_q8_cap_k, 384] group-32/64 scales */
    int32_t                *act_sum_buf; /* [act_q8_cap_k, 384] group-32/64 sums */
    uint32_t                act_q8_cap_k;/* >= max(max_batch_k, 8) (safe for DFlash2 B=8!) */
    uint32_t                scalar_fallbacks;        /* exported via q4_prof_t.reserved[0] */
    uint32_t                tile32_scalar_fallbacks; /* exported via q4_prof_t.reserved[1] */
    uint8_t                *host_exp_scratch[2]; /* Host-ref expert staging (2x2.2MB) */
    size_t                  host_exp_cap;

    q4_verify_shadow_t      shadow;
    q4_debug_hook_t         dbg;

    /* Optional host-ref I/O hooks (NULL on live cDSP) */
    q4_host_expert_load_fn  host_exp_fn;
    void                   *host_exp_user;
    q4_host_row_load_fn     host_row_fn;
    void                   *host_row_user;
    q4_host_kv_store_fn     host_kv_store_fn;
    q4_host_kv_load_fn      host_kv_load_fn;
    void                   *host_kv_user;

    /* DFlash2 ring KV state pointer aliases (from state descriptor) */
    uint64_t               *df_ring_tags; /* [2064] (epoch << 32) | pos */
    int                     owns_df_tags;
    /* L2/DMA coherence bitmasks across the 30 FP32 GDN layers (bits 0..29). */
    uint32_t                gdn_s_l2_dirty;
    uint32_t                gdn_s_dma_written;
    /* Guard: 1 while moe_fused.c owns vtcm->moe.expert_buf[0/1] + hw uDMA channel. */
    int                     dma_busy_moe;
#ifdef __hexagon__
    /* Lazy live-silicon Deep-HMX W8A16/U8xS8 parity gate: 0=untested, 1=ok, -1=fallback_fp16 */
    int                     hmx_i8_verified;
#endif
    int                     ready;
} q4_engine_ctx_t;

/* Session & worker helpers (q4_dsp_main.c on DSP, shim in q4_engine.c on host) */
void             q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg);
uint32_t         q4_session_n_workers(const q4_dsp_session_t *sess);
uint64_t         q4_session_watchdog_limit(const q4_dsp_session_t *sess);
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *sess);
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *sess);
int              q4_session_lock_hmx(q4_dsp_session_t *sess);
void             q4_session_unlock_hmx(q4_dsp_session_t *sess);
int              q4_session_abort_requested(const q4_dsp_session_t *sess);

/* Engine lifecycle & forward API (q4_engine.c) */
int  q4_engine_init(q4_engine_ctx_t *ctx, q4_dsp_session_t *sess,
                    q4_mem_region_t *regions, q4_state_desc_t *state,
                    q4_miss_mailbox_t *miss_mb, uint32_t max_batch_k);
void q4_engine_destroy(q4_engine_ctx_t *ctx);
int  q4_engine_reset_state(q4_engine_ctx_t *ctx);
int  q4_engine_forward_trunk(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_engine_commit_state(q4_engine_ctx_t *ctx, uint32_t n_keep);
int  q4_engine_lm_head(q4_engine_ctx_t *ctx, const float *x_final, uint32_t n_rows,
                       uint32_t flags, float *logits_out, uint32_t *argmax_out,
                       uint32_t *top16_ids_out, float *top16_vals_out, q4_prof_t *prof);

/* Reusable math primitives (q4_engine.c) */
void q4_rms_norm_f32(float *out, const float *x, const float *w, uint32_t d,
                     float eps, int plus_one, int use_ref);
void q4_grouped_rms_norm_f32(float *out, const float *x, const float *w,
                             uint32_t groups, uint32_t d, float eps, int plus_one, int use_ref);
void q4_l2_norm_f32(float *out, const float *x, uint32_t d, float eps, int use_ref);
void q4_rope_neox_f32(float *x, uint32_t rot_dim, const double *inv_freq,
                      int32_t pos_t, int32_t pos_h, int32_t pos_w, int is_mrope);
void q4_rope_neox_sincos_f32(uint32_t rot_dim, const double *inv_freq,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w, int is_mrope,
                             float *cos_out, float *sin_out, int use_ref);
void q4_rope_neox_apply_f32(float *heads, uint32_t n_heads, uint32_t head_stride_f32,
                            uint32_t rot_dim, const float *cos_tab, const float *sin_tab,
                            int use_ref);
void q4_hc_read(q4_engine_ctx_t *ctx, const float *R, uint32_t batch_k,
                const q4_tensor_view_t *w_norm,
                const q4_tensor_view_t *w_down_inj,
                const q4_tensor_view_t *w_down,
                const q4_tensor_view_t *w_inj,
                const q4_tensor_view_t *w_up,
                uint32_t flags, float *mixed_out, float *inj_out);
void q4_hc_write(float *R, const float *block_out, const float *inj, uint32_t batch_k,
                 int use_ref);
int  q4_tensor_load_f32(const q4_tensor_view_t *tv, float *dst, uint32_t max_elems);
void q4_dbg_emit(q4_engine_ctx_t *ctx, uint32_t point, uint32_t layer_id,
                 const char *name, const void *data, size_t bytes);

/* Exact scalar C11 dequantizer & FWHT reference (q4_dequant_ref.c) */
size_t q4_tile32_bytes(uint16_t qtype, uint32_t k_cols);
size_t q4_trellis32_tile_bytes(uint16_t qtype);
void   q4_quantize_q8_g512_pack(const float *x, uint32_t k, uint32_t *x_pack_out, float *d_out);
int    q4_dequant_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                          int8_t scale_exp_bias, const uint8_t *base,
                          const uint32_t *plane_off, uint32_t row_idx,
                          uint32_t n_cols, float *out_f32);
float  q4_dot_row_ref(uint16_t qtype, uint8_t layout_mode, uint32_t qmode,
                      int8_t scale_exp_bias, const uint8_t *base,
                      const uint32_t *plane_off, uint32_t row_idx,
                      uint32_t n_cols, const float *x_f32, float *tmp_row_f32);
int    q4_fwht_apply_ref(float *x, uint32_t n_elems, uint32_t block_size,
                         uint32_t flags, uint32_t fwht_seed);
void   q4_quantize_q8_g64_ref(const float *x, uint32_t k, int8_t *q_out,
                              float *d_out, int32_t *sum_out);
void   q4_quantize_q8_g32_ref(const float *x, uint32_t k, int8_t *q_out,
                              float *d_out, int32_t *sum_out);
void   q4_pack_w1_sign_f32(const float *x, uint32_t k, uint8_t *bits_out);
float  q4_fp8_e4m3_to_f32(uint8_t bits);

/* Unified parallel matrix multiply / matvec dispatcher (q4_matmul.c) */
void q4_linear_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                   const float *X, uint32_t batch_k,
                   uint32_t row_start, uint32_t row_count,
                   uint32_t flags, float *Y, uint32_t y_stride);
void q4_linear_vtcm_t32_prequant(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                                 const uint8_t *vtcm_base, uint32_t row_count,
                                 const int8_t *xq, const float *xd, const int32_t *xsum,
                                 uint32_t batch_k, uint32_t flags, float *Y, uint32_t y_stride);
void q4_prepare_act_t32_g64(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                            const float *X, uint32_t batch_k, uint32_t flags,
                            const int8_t **out_xq, const float **out_xd,
                            const int32_t **out_xsum, int stage_vtcm);
void q4_prepare_act_fnti8_g512(q4_engine_ctx_t *ctx, const float *X, uint32_t batch_k,
                               uint32_t k_cols, uint16_t fwht_blk, uint32_t tflags,
                               uint32_t fwht_seed, uint32_t step_flags,
                               uint32_t *xp_out, float *xd_out);
void q4_linear_fnti8_gate_up_prequant(q4_engine_ctx_t *ctx, uint16_t q_gate, uint16_t q_up,
                                      int8_t scale_exp_bias,
                                      const uint8_t *base_gate, const uint8_t *base_up,
                                      uint32_t k_cols, uint32_t inter,
                                      const uint32_t *xp, const float *xd,
                                      uint32_t batch_k, float *y_gate, float *y_up);
void q4_linear_pair_shared_x(q4_engine_ctx_t *ctx,
                             const q4_tensor_view_t *W0, uint32_t rows0, float *Y0, uint32_t ys0,
                             const q4_tensor_view_t *W1, uint32_t rows1, float *Y1, uint32_t ys1,
                             const float *X, uint32_t batch_k, uint32_t flags);
void q4_linear_col_slice_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W,
                             const float *X, uint32_t batch_k,
                             uint32_t col_start, uint32_t col_count,
                             uint32_t flags, float *Y, int accumulate);
void q4_linear_raw_f32(q4_engine_ctx_t *ctx, uint16_t qtype, uint8_t layout_mode,
                       uint32_t tflags, uint16_t fwht_blk, uint32_t fwht_seed,
                       int8_t scale_exp_bias, const uint8_t *base,
                       const uint32_t *plane_off, uint32_t k_cols, uint32_t n_rows,
                       const float *X, uint32_t batch_k, uint32_t step_flags,
                       float *Y, uint32_t y_stride);
int  q4_lm_head_shortlist_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                              const q4_tensor_view_t *W_1bit,
                              const q4_tensor_view_t *W_rnorm,
                              const float *x_row, uint32_t step_flags,
                              uint32_t top_m, float *logits_out,
                              uint32_t *top16_ids, float *top16_vals,
                              uint32_t *argmax_out);
int  q4_lm_head_shortlist_batch_f32(q4_engine_ctx_t *ctx, const q4_tensor_view_t *W_full,
                                    const q4_tensor_view_t *W_1bit,
                                    const q4_tensor_view_t *W_rnorm,
                                    const float *x_rows, uint32_t n_rows,
                                    uint32_t step_flags, uint32_t top_m,
                                    float *logits_out, uint32_t *top16_ids_out,
                                    float *top16_vals_out, uint32_t *argmax_out);

/* Gated DeltaNet (deltanet_hmx.c) */
int      q4_deltanet_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                   const float *x_in, uint32_t batch_k,
                                   uint32_t step_flags, float *y_out, q4_prof_t *prof);
int      q4_deltanet_commit(q4_engine_ctx_t *ctx, uint32_t n_keep);
int      q4_deltanet_state_save(const q4_state_desc_t *st, void *ckpt_dst);
int      q4_deltanet_state_restore(q4_state_desc_t *st, const void *ckpt_src);
uint64_t q4_deltanet_state_hash(const q4_state_desc_t *st);
/* Arm 12 (GDN_FAST=1): Exact 3-step factored 8x8 block WY inverse (I-N)(I+N^2)(I+N^4). */
void     q4_gdn_wy_inv_factored8_f32(const float *A_32x32, float *T_32x32, uint32_t bt);

/* Qwen Sparse Attention (qsa_attn.c) */
int  q4_qsa_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                          const float *x_in, uint32_t batch_k,
                          uint32_t pos_start, const int32_t *pos_3d,
                          uint32_t step_flags, float *y_out, q4_prof_t *prof);
int  q4_qsa_commit(q4_engine_ctx_t *ctx, uint32_t n_keep);

/* Fused MoE inside 8 MB VTCM (moe_fused.c) */
int  q4_moe_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                          const float *x_in, uint32_t batch_k,
                          uint32_t step_flags, float *y_out, q4_prof_t *prof);

/* Speculative drafters: Dec 7 MTP blk.40 & RadixArk DFlash2 (spec_draft.c) */
int  q4_load_token_embd_f32(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd,
                            uint32_t batch_k, float *emb_out);
int  q4_spec_mtp_step_ref(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                          uint32_t pos, uint32_t step_flags, float *R_out,
                          float *x_head_out, float *logits_out, q4_prof_t *prof);
int  q4_spec_mtp_catchup(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_mtp_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_dflash2_context(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_dflash2_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl);
int  q4_spec_dflash2_ingest_ref(q4_engine_ctx_t *ctx, const float *taps_flat,
                                const uint32_t *positions, uint32_t n_toks,
                                uint32_t step_flags);
int  q4_spec_dflash2_block_ref(q4_engine_ctx_t *ctx, const float *blk_embd,
                               uint32_t anchor_pos, uint32_t anchor_tok,
                               uint32_t ndraft, uint32_t step_flags,
                               float *fn_out, uint32_t *draft_toks_out,
                               float *draft_probs_out, float *unary_logits_out);

/* ---- Hand-scheduled Hexagon v81 VLIW assembly kernel prototypes ---- */
#ifdef __hexagon__
/* asm/hvx_dequant_iq.S */
uint32_t q4_hvx_stream_read_v81(const void *ptr, uint32_t n_bytes);
uint32_t q4_hvx_stream_read_nt_v81(const void *ptr, uint32_t n_bytes);
void     q4_hvx_vgather_u32_v81(uint32_t *dst_vtcm, const uint32_t *lut_vtcm,
                                uint32_t lut_mask_bytes, const uint32_t *byte_offsets,
                                uint32_t n_vecs);
int32_t  q4_hvx_dot_i8_i8_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);
int32_t  q4_hvx_dot_u8_i8_v81(const uint8_t *a_u8, const int8_t *b_i8, uint32_t n_bytes);
void     q4_hvx_dot_i8_g64_pairs_v81(const int8_t *w, const int8_t *x,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_u8_g64_pairs_v81(const uint8_t *w_u8, const int8_t *x_i8,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_i8_g32_quads_v81(const int8_t *w, const int8_t *x,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_u8_g32_quads_v81(const uint8_t *w_u8, const int8_t *x_i8,
                                     uint32_t n_vecs, int32_t *out_dots);
void     q4_hvx_dot_i8_g16_octs_v81(const int8_t *w, const int8_t *x,
                                    uint32_t n_vecs, int32_t *out_dots);
float    q4_hvx_dot_f16_f16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
float    q4_hvx_dot_bf16_bf16_v81(const uint16_t *a, const uint16_t *b, uint32_t n_elems);
float    q4_hvx_dot_bf16_f32_v81(const uint16_t *w_bf16, const float *x_f32, uint32_t n_elems);
float    q4_hvx_dot_f32_f32_v81(const float *a, const float *b, uint32_t n_elems);
void     q4_hvx_unpack_q4_0_i8_v81(int8_t *dst_i8, const uint8_t *src_qs, uint32_t n_bytes_in);
void     q4_hvx_unpack_q4_0_blk_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b, uint32_t n_blks);
void     q4_hvx_unpack_q4_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b, uint32_t n_blks);
void     q4_hvx_unpack_q5_k_u8_v81(uint8_t *dst_u8, const uint8_t *qs_128b,
                                   const uint8_t *qh_128b, uint32_t n_blks);
void     q4_hvx_unpack_q6_k_i8_v81(int8_t *dst_i8, const uint8_t *ql_128b,
                                   const uint8_t *qh_128b, uint32_t n_blks);
void     q4_hvx_unpack_iq4_xs_i8_v81(int8_t *dst_i8, const uint8_t *qs_128b,
                                     const int8_t *lut_128b, uint32_t n_blks);
void     q4_hvx_unpack_iq3_s_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_vtcm,
                                    const uint8_t *qs_128b, uint32_t qs_byte_off,
                                    uint32_t qh_lo_u32, uint32_t qh_hi_u32);
void     q4_hvx_vgather_u64_i8_v81(int8_t *dst_256i8_vtcm, const uint32_t *lut_lo_vtcm,
                                   const uint32_t *lut_hi_vtcm, uint32_t lut_mask,
                                   const uint32_t *off_32_u32, uint32_t *tmp_256_vtcm);
void     q4_hvx_apply_signs_256_v81(int8_t *dst_256i8, const uint8_t *signs_128b,
                                    uint32_t signs_byte_off);
int32_t  q4_hvx_xnor_popcnt_w1_v81(const uint8_t *w_bits, const uint8_t *x_bits, uint32_t n_bytes);
void     q4_hvx_unpack_tile32_w4_u8_v81(uint8_t *dst_256u8, const uint8_t *src_128b);
void     q4_hvx_unpack_tile32_w2_u8_v81(uint8_t *dst_512u8, const uint8_t *src_128b);
void     q4_hvx_unpack_tile32_w3_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_128b,
                                        const uint8_t *src_hi_128b, uint32_t odd_row);
void     q4_hvx_unpack_tile32_w6_u8_v81(uint8_t *dst_512u8, const uint8_t *src_lo_256b,
                                        const uint8_t *src_hi_128b);
void     q4_hvx_dot_t32_w4_g64_v81(const uint8_t *qr_128b, const int8_t *xq_128b,
                                   uint32_t n_chunks256, int32_t *out_dots);
void     q4_hvx_dot_t32_w6_g64_v81(const uint8_t *l4_128b, const uint8_t *h2_128b,
                                   const int8_t *xq_128b, uint32_t n_chunks512,
                                   int32_t *out_dots);
float    q4_hvx_scale_dot_g64_32_v81(const int32_t *dots_128b, const int32_t *xsum_128b,
                                     const uint16_t *sr_128b, const float *xd_128b,
                                     int32_t bias_c, uint32_t n_vec32_and_hi);
void     q4_hvx_dot_t32_q8_2048_4rows_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng_128b);
void     q4_hvx_dot_t32_q8_k256_4rows_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, int32_t *out_32i32_128b);
void     q4_hvx_gemv_t32_q8_k256_32rows_v81(const int8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_256_128b,
                                            const float *xd_4,
                                            float inv_sh,
                                            float *out_32f);
float    q4_hvx_dot_f16_f32_v81(const uint16_t *wh_128b, const float *xf_128b,
                                uint32_t k_mult64);
void     q4_hvx_dot_t32_w4_2048_4rows_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng_128b);
void     q4_hvx_dot_t32_w4_k256_4rows_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                          const int8_t *xq_128b, int32_t *out_32i32_128b);
void     q4_hvx_dot_t32_w6_2048_4rows_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng_128b);
void     q4_hvx_dot_t32_w2_2048_4rows_v81(const uint8_t *qr0_128b, const int8_t *xq_128b,
                                          uint32_t n_blocks_2048, int32_t *out_4x_ng);
void     q4_hvx_dot_t32_w3_2048_4rows_v81(const uint8_t *lo0_128b, const uint8_t *hi_pair0_128b,
                                          const int8_t *xq_128b, uint32_t n_blocks_2048,
                                          int32_t *out_4x_ng);
/* C1: Lockstep K=2 & K=4 2-row TILE32 Q8/W4/W6 kernels (write token-major 4-row dots4). */
void     q4_hvx_dot_t32_q8_2048_2rows_k2_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_q8_2048_2rows_k4_v81(const int8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w4_2048_2rows_k2_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w4_2048_2rows_k4_v81(const uint8_t *qr0_128b, uint32_t row_stride_bytes,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w6_2048_2rows_k2_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_dot_t32_w6_2048_2rows_k4_v81(const uint8_t *l4_0_128b, const uint8_t *h2_0_128b,
                                             const int8_t *xq0_128b, uint32_t xq_stride_bytes,
                                             uint32_t n_blocks_2048, int32_t *out_base_128b);
void     q4_hvx_scale_dot_g64_k2048_4rows_v81(const int32_t *dots_4x32_128b,
                                              const int32_t *xsum_32_128b,
                                              const uint16_t *sr0_256b_128b,
                                              const float *xd_32_128b,
                                              int32_t bias_c, float *out4);
void     q4_hvx_unpack_tile32_w4_f16_magic_v81(uint16_t *dst_256f16, const uint8_t *src_128b);
void     q4_hvx_unpack_iq4nl_i8_v81(int8_t *dst_256i8, const uint8_t *src_128b,
                                    const int8_t *lut_128b);
int32_t  q4_hvx_dot_i8_i8_nop_v81(const int8_t *a, const int8_t *b, uint32_t n_bytes);

/* asm/hvx_dequant_iq.S — Arm 7 Harmony v3 FNT-i8 TRELLIS32 */
void     q4_hvx_gemv_trellis32_fnti8_v81(const uint8_t *tile_ptr, uint32_t k,
                                         const uint32_t *x_pack_128,
                                         float dx_inv_sh, float *out_32f_acc,
                                         const uint16_t *bmask_64_128b);
void     q4_hvx_unpack_trellis32_fnti8_half_s8_v81(const uint8_t *half_ptr, uint32_t k,
                                                   int8_t *out_step_8k_128b,
                                                   const uint16_t *bmask_64_128b);
void     q4_hvx_dot_fnt_unpacked_tile_v81(const int8_t *unp_h0_8k_128b,
                                          const int8_t *unp_h1_8k_128b,
                                          const uint8_t *sc_ptr_64b,
                                          const uint32_t *x_pack_128,
                                          float dx_inv_sh,
                                          float *out_32f_acc);
void     q4_hvx_dot_fnt_unpacked_tile_m4_v81(const int8_t *unp_h0_8k_128b,
                                             const int8_t *unp_h1_8k_128b,
                                             const uint8_t *sc_ptr_64b,
                                             const uint32_t *const xp4[4],
                                             const float dx4[4],
                                             float *const y4[4]);
void     q4_hvx_gemv_t32_q8_k512_32rows_v81(const int8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const float *xd_8,
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_w4_k256_32rows_v81(const uint8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_256_128b,
                                            const void *const xds_2ptrs[2],
                                            float inv_sh,
                                            float *y_out_32);
void     q4_hvx_gemv_t32_w4_k512_32rows_v81(const uint8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const xds_2ptrs[2],
                                            float inv_sh,
                                            float *y_out_32);
void     q4_hvx_gemv_t32_w2_k512_32rows_v81(const uint8_t *tile_q0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const xds_2ptrs[2],
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_w3_k512_32rows_v81(const uint8_t *tile_lo0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const hi_xd_xs_3ptrs[3],
                                            float inv_sh,
                                            float *out_32f);
void     q4_hvx_gemv_t32_w6_k512_32rows_v81(const uint8_t *tile_l4_0_128b,
                                            const uint16_t *tile_sr0_128b,
                                            const int8_t *xq_512_128b,
                                            const void *const h2_xd_xs_3ptrs[3],
                                            float inv_sh,
                                            float *out_32f);
extern const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128)));

/* asm/hmx_gemm_v81.S */
void     q4_hmx_gemm_32x32_hf_v81(const void *act_vtcm, uint32_t act_ctrl,
                                  const void *wgt_vtcm, uint32_t wgt_ctrl,
                                  void *out_vtcm, uint32_t out_ctrl,
                                  const void *bias_vtcm);
void     q4_hmx_gemm_32xK_hf_v81(const void *act_vtcm, const void *wgt_vtcm,
                                 void *out_vtcm, const void *bias_vtcm,
                                 uint32_t k_dim);
void     q4_hmx_gemm_32xK_hf_nop_v81(const void *act_vtcm, const void *wgt_vtcm,
                                     void *out_vtcm, const void *bias_vtcm,
                                     uint32_t k_dim);
void     q4_hmx_pack_row_32xK_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm, uint32_t k_dim);
void     q4_hmx_pack_col_Kx64_hf_v81(const uint16_t *src_rowmajor, void *dst_vtcm,
                                     uint32_t k_dim, uint32_t src_stride_elems);
void     q4_hmx_unpack_out_32x64_hf_v81(const void *src_vtcm_2crotons, uint16_t *dst_rowmajor,
                                        uint32_t dst_stride_elems);
void     q4_hmx_gemm_32xK_w8a16_v81(const void *act_vtcm, const void *wgt_vtcm,
                                    void *out_vtcm, const void *bias_256b, uint32_t k_dim);
void     q4_hmx_gemm_32x32_u8s8_deep_v81(const void *act_2k, const void *wgt_2k,
                                         void *out_2k, const void *bias_256b);
void     q4_hmx_gemm_32x64_g64_dual_v81(const void *act_ng4k, const void *wgt_ng4k,
                                        void *out_ng4k, const void *bias_ng512,
                                        uint32_t n_groups);
void     q4_hmx_gemm_32x64_g64_dual_nop_v81(const void *act_ng4k, const void *wgt_ng4k,
                                            void *out_ng4k, const void *bias_ng512,
                                            uint32_t n_groups);
void     q4_hvx_u8_to_sym_s8_v81(int8_t *dst_128b, const uint8_t *src_128b,
                                 int32_t bias_c, uint32_t n_vecs);
void     q4_hmx_pack_wgt_32x64_s8_v81(const int8_t *src_32x64_128b, void *dst_2k_128b,
                                      int32_t *sum_32_128b, uint32_t *l1_32_128b);
void     q4_hmx_pack_wgt_32x64_s8_strided_v81(const int8_t *src_r0_c0_64b,
                                              uint32_t row_stride_bytes_128b,
                                              void *dst_2k_128b,
                                              int32_t *sum_32_128b,
                                              uint32_t *l1_32_128b);
void     q4_hmx_epilogue_rowpair_f32_v81(const uint16_t *out_g0_rp_left,
                                         const float *sc_w_g0_64,
                                         const float *sx_a_ng,
                                         const float *sx_b_ng,
                                         uint32_t ng_and_acc_flag,
                                         float *y_a_64,
                                         float *y_b_64_or_null);
void     q4_hmx_fill_i8_bias_v81(uint32_t *dst_256b, const int32_t *sum_w,
                                 const uint32_t *l1_w, float *sc_eff_32,
                                 const uint32_t *h32_or_null, uint32_t inv_sh_bits);
void     q4_hmx_quant_act_i8_row_v81(const float *src_f32, uint32_t ng,
                                     uint16_t *dst_u16, float *sx_out);
int      q4_hmx_i8_selftest_vtcm(q4_vtcm_arena_t *vtcm, float *max_err_out, uint32_t *fmask_out);

/* asm/hvx_elem_v81.S */
float    q4_hvx_sum_sq_f32_v81(const float *x, uint32_t n_elems);
void     q4_hvx_rmsnorm_scale_f32_v81(float *out, const float *x, const float *w,
                                      float inv_rms, uint32_t n_elems);
void     q4_hvx_rmsnorm_scale_p1_f32_v81(float *out, const float *x, const float *w,
                                         float inv_rms, uint32_t n_elems);
void     q4_hvx_vec_add_f32_v81(float *out, const float *a, const float *b, uint32_t n_elems);
void     q4_hvx_vec_axpy_f32_v81(float *y, const float *x, float alpha, uint32_t n_elems);
void     q4_hvx_vec_scale_f32_v81(float *y, float alpha, uint32_t n_elems);
void     q4_hvx_vec_scale_axpy_f32_v81(float *acc, const float *v, float alpha, float beta,
                                       uint32_t n_elems);
void     q4_hvx_dequant_i8_g64_256_v81(const int8_t *ks_256, const float *sk_4,
                                       float *out_256_128b);
void     q4_hvx_dequant_v4_g64_256_v81(const uint8_t *vs_128, const float *sv_half_4,
                                       const float *vc_256_or_null, float *v_out_256_128b);
void     q4_hvx_fwht64_f32_v81(float *x, uint32_t n_blocks);
void     q4_hvx_hc_mix4_f32_v81(float *out, const float *hn, const float *u,
                                uint32_t stride_bytes, uint32_t n_elems);
void     q4_hvx_sigmoid_f32_v81(float *out, const float *x, uint32_t n_elems);
void     q4_hvx_sigmoid_mul_f32_v81(float *out, const float *x, const float *gate,
                                    uint32_t n_elems);
void     q4_hvx_silu_f32_v81(float *out, const float *x, uint32_t n_elems);
void     q4_hvx_silu_mul_f32_v81(float *gate_inout, const float *up, uint32_t n_elems);
void     q4_hvx_gdn_kv_f32_v81(const float *S_128x128, const float *k_128, float *kv_128);
void     q4_hvx_gdn_state_step_f32_v81(float *S_128x128, const float *q_128,
                                       const float *k_128, const float *delta_128,
                                       float g, float *o_out_128);
void     q4_hvx_gdn_state_step_dual_f32_v81(float *S_128x128, const float *q_128,
                                            const float *k_128, const float *delta_128,
                                            float g, float *o_out_128,
                                            const float *k_next_128, float *kv_next_128);
float    q4_hvx_quant_f32_to_f16_scaled_v81(const float *src_f32, uint16_t *dst_f16,
                                            uint32_t n_elems);
void     q4_hvx_copy_64k_v81(void *dst_128b, const void *src_128b);
void     q4_hvx_gdn_gemm_8x64_f32_v81(const float *S_col_128b, const float *X_8x128_128b,
                                      float *Y_8x64_128b, uint32_t y_stride_bytes);
void     q4_hvx_gdn_rank8_update_f32_v81(float *S_col_128b, const float *K_8x128_128b,
                                         const float *V_8x64_128b, float decay);
void     q4_hvx_rmsnorm_f32_v81(float *out, const float *x, const float *w,
                                uint32_t d, float inv_d, float eps);
void     q4_hvx_rmsnorm_p1_f32_v81(float *out, const float *x, const float *w,
                                   uint32_t d, float inv_d, float eps);
void     q4_hvx_l2_norm_f32_v81(float *out, const float *x, uint32_t d,
                                float inv_d, float eps);
void     q4_hvx_quant_q8_g64_v81(const float *x, uint32_t k_mult128,
                                 int8_t *q_out, float *d_out, int32_t *sum_out);
void     q4_hvx_quant_q8_g512_pack_v81(const float *x, uint32_t k_mult512,
                                       uint32_t *x_pack_out, float *d_out);
void     q4_hvx_hc_write4_f32_v81(float *R_4xD, const float *bo_D,
                                  float g0, float g1, float g2, float g3,
                                  uint32_t d_elems);
void     q4_hvx_qsa_gqa8_online_step_f32_v81(const float *q_8x256_128b,
                                             const float *k_256_128b,
                                             const float *v_256_128b,
                                             float scale,
                                             float *ml_buf_256b,
                                             float *acc_8x256_128b);
void     q4_hvx_qsa_idx_score_4h_f32_v81(const float *qi_4x128, const float *kb_blocks,
                                         uint32_t n_blocks, float *scores_out);
void     q4_hvx_qsa_gated_out_f32_v81(float *dst, const float *acc, const float *gate,
                                      float inv_l, uint32_t n_mult32);
void     q4_hvx_softmax_f32_v81(const float *logits, float *probs_out, uint32_t n_mult32);
void     q4_hvx_kv_amax8_f32_v81(const float *x512, const float *vc_or_null,
                                 float *out_vc_or_null, float *amax8);
void     q4_hvx_kv_quant_k8_512_v81(const float *x512, const float *sk8, int8_t *kd512);
void     q4_hvx_kv_quant_v4_512_v81(const float *v512, const float *vc_or_null,
                                    const float *sv8, uint8_t *vd256);
void     q4_hvx_f32_to_bf16_512_v81(const float *src512, uint16_t *dst512);
void     q4_hvx_bf16_to_f32_256_v81(const uint16_t *src256, float *dst256);
void     q4_hvx_ple_conv4_silu_res_f32_v81(float *rt, const float *gt, const float *kw_4xN,
                                           const float *const taps[4], float *conv_out_or_null,
                                           uint32_t n_mult32);
uint32_t q4_hvx_argmax_f32_v81(const float *row, uint32_t n_mult32);
void     q4_hvx_rope_neox64_f32_v81(float *heads, uint32_t n_heads,
                                    uint32_t head_stride_bytes,
                                    const float *cos32_128b, const float *sin32_128b);
void     q4_hvx_rope_neox128_f32_v81(float *heads, uint32_t n_heads,
                                     uint32_t head_stride_bytes,
                                     const float *cos64_128b, const float *sin64_128b);
void     q4_hvx_sincos_f32_v81(const float *ang_128b, float *cos_128b,
                               float *sin_128b, uint32_t n_elems);
void     q4_hvx_gqa8_step_d128_f16kv_v81(const float *q_8x128,
                                         const uint16_t *k_f16_128, const uint16_t *v_f16_128,
                                         float scale, float *acc_8x128,
                                         float *m_max_32, float *l_sum_32);
void     q4_hvx_gqa8_step_d128_f32_v81(const float *q_8x128,
                                       const float *k_f32_128, const float *v_f32_128,
                                       float scale, float *acc_8x128,
                                       float *m_max_32, float *l_sum_32);
void     q4_hvx_conv1d4_silu_f32_v81(float *out,
                                     const float *t0, const float *t1,
                                     const float *t2, const float *t3,
                                     const float *cw_interleaved, uint32_t n_ch);
void     q4_hvx_df_conv2_f32_v81(float *ob, const float *const ptrs[5],
                                 const float *d0, const float *d1);
#endif /* __hexagon__ */

extern const uint8_t q4_vrdelta_ctrl_in[128]  __attribute__((aligned(128)));
extern const uint8_t q4_vdelta_ctrl_in[128]   __attribute__((aligned(128)));
extern const uint8_t q4_vrdelta_ctrl_out[128] __attribute__((aligned(128)));
extern const uint8_t q4_vdelta_ctrl_out[128]  __attribute__((aligned(128)));

#ifdef __cplusplus
}
#endif
#endif /* Q4_DSP_INTERNAL_H */

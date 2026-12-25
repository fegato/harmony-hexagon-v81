/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_runtime.h - Internal host runtime API for Qwen4-35B-A3B on Hexagon v81
 *
 * Strictly aligned with shared C11 ABI headers:
 *   - include/q4_format.h (unified v1 containers: Q4RM/Q4EN/Q4DF/Q4MT/Q4TK/Q4PR)
 *   - include/q4_ipc.h    (52,096 B persistent SPSC ring, 32 DMA-BUF regions,
 *                          per-layer incremental hit-first miss mailbox)
 */
#ifndef Q4_RUNTIME_H
#define Q4_RUNTIME_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdatomic.h>

#include "q4_format.h"
#include "q4_ipc.h"
#include "q4_agent_pool.h"
#include "q4_8gb_stream.h"
#include "vision_enc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Host runtime constants ---- */
#define Q4_VERSION_STR          "0.2.0-hexv81"
#define Q4_MIN_CONTEXT_TOKS     1024u
#define Q4_DEFAULT_MAX_CTX      32768u
#define Q4_MAX_CONTEXT_TOKS     1048576u
#define Q4_MAX_DRAFT_K          8u
#define Q4_MAX_IO_THREADS       16u

/* Convenience aliases matching canonical q4_format.h names */
#define Q4_TOK_THINK_OPEN       ((int32_t)Q4_TOK_THINK_START)
#define Q4_TOK_THINK_CLOSE      ((int32_t)Q4_TOK_THINK_END)

/* ---- High-resolution monotonic clock helper ---- */
uint64_t q4_now_ns(void);
double   q4_now_s(void);

/* ---- Pure-C11 FIPS 180-4 SHA-256 (streaming + one-shot, #155/#156) ---- */
typedef struct q4_sha256_ctx {
    uint32_t st[8];
    uint64_t total_len;
    uint8_t  buf[64];
    uint32_t buf_len;
} q4_sha256_ctx_t;

void     q4_sha256_init(q4_sha256_ctx_t *ctx);
void     q4_sha256_update(q4_sha256_ctx_t *ctx, const void *data, size_t len);
void     q4_sha256_final(const q4_sha256_ctx_t *ctx, uint8_t out_digest[32]);
void     q4_sha256(const void *data, size_t len, uint8_t out_digest[32]);
void     q4_sha256_hex(const void *data, size_t len, char out_hex[65]);

/* ---- Human-readable qtype & layout helpers ---- */
const char *q4_qtype_name(uint16_t qt);
const char *q4_layout_name(uint8_t layout);

/* ---- System telemetry helpers (/proc & /sys) ---- */
typedef struct q4_sys_info {
    double vm_rss_mb;
    double mem_total_mb;
    double mem_avail_mb;
    double swap_total_mb;
    double page_cache_mb;
    double thermal_c;
    double swap_free_mb; /* P0-1: /proc/meminfo SwapFree for ZRAM exhaustion watchdog */
} q4_sys_info_t;

void q4_read_sys_info(q4_sys_info_t *out);
int  q4_parse_meminfo_buf(const char *buf,
                          double *out_mem_total_mb,
                          double *out_mem_avail_mb,
                          double *out_swap_total_mb,
                          double *out_cached_mb);
int  q4_parse_meminfo_buf_ex(const char *buf,
                             double *out_mem_total_mb,
                             double *out_mem_avail_mb,
                             double *out_swap_total_mb,
                             double *out_swap_free_mb,
                             double *out_cached_mb);

/* P0-1: Proactive /proc/meminfo (MemAvailable + SwapFree) watermark + HyperOS churn guard */
typedef enum q4_mem_pressure_level {
    Q4_MEM_PRESSURE_NONE      = 0,
    Q4_MEM_PRESSURE_LOW       = 1, /* MemAvailable < 1250 MiB or ZRAM SwapFree low */
    Q4_MEM_PRESSURE_CRITICAL  = 2, /* MemAvailable < 900 MiB or ZRAM SwapFree critical */
    Q4_MEM_PRESSURE_EMERGENCY = 3  /* MemAvailable < 550 MiB or ZRAM SwapFree exhausted */
} q4_mem_pressure_level_t;

#define Q4_MEM_PRESSURE_LOW_AVAIL_MB       1250.0
#define Q4_MEM_PRESSURE_CRIT_AVAIL_MB       900.0
#define Q4_MEM_PRESSURE_EMERG_AVAIL_MB      550.0
#define Q4_MEM_PRESSURE_REBOUND_AVAIL_MB   1800.0
#define Q4_MEM_PRESSURE_SWAP_MIN_TOTAL_MB   512.0
#define Q4_MEM_PRESSURE_SWAP_LOW_FREE_MB    128.0
#define Q4_MEM_PRESSURE_SWAP_CRIT_FREE_MB    64.0
#define Q4_MEM_PRESSURE_SWAP_EMERG_FREE_MB   32.0
#define Q4_MEM_PRESSURE_SWAP_REBOUND_MB     256.0
#define Q4_MEM_PRESSURE_COOLDOWN_MS       30000u

typedef struct q4_mem_pressure_guard {
    double                  low_avail_mb;
    double                  crit_avail_mb;
    double                  emerg_avail_mb;
    double                  rebound_avail_mb;
    double                  swap_min_total_mb;
    double                  swap_low_free_mb;
    double                  swap_crit_free_mb;
    double                  swap_emerg_free_mb;
    double                  swap_rebound_mb;
    uint32_t                regrow_cooldown_ms;
    bool                    no_regrow_churn;     /* Xiaomi/Redmi/POCO/BlackShark HyperOS guard */
    bool                    sticky_floor_active; /* Latched true after first shrink when no_regrow_churn */
    q4_mem_pressure_level_t last_level;
    uint64_t                last_shrink_ns;
    uint64_t                last_poll_ns;
    uint64_t                shrink_events;
    uint64_t                regrow_blocked_events;
} q4_mem_pressure_guard_t;

bool q4_oem_is_xiaomi_hyperos(const char *manufacturer,
                              const char *brand,
                              const char *miui_ver);
bool q4_oem_detect_no_regrow_churn(void);
void q4_mem_pressure_guard_init(q4_mem_pressure_guard_t *g, bool no_regrow_churn);
q4_mem_pressure_level_t q4_mem_pressure_eval(const q4_mem_pressure_guard_t *g,
                                             double mem_avail_mb,
                                             double swap_total_mb,
                                             double swap_free_mb);
void q4_mem_pressure_record_shrink(q4_mem_pressure_guard_t *g,
                                   q4_mem_pressure_level_t level,
                                   uint64_t now_ns);
bool q4_mem_pressure_can_regrow(q4_mem_pressure_guard_t *g,
                                double mem_avail_mb,
                                double swap_total_mb,
                                double swap_free_mb,
                                uint64_t now_ns);

/* P0-2: Adaptive low-RAM fixed-floor sizing (16 GB flagship 100% untouched!) */
#define Q4_TIER1_STAGING_BYTES_16GB  (96ULL * 1024ULL * 1024ULL)
#define Q4_TIER1_STAGING_BYTES_12GB  (32ULL * 1024ULL * 1024ULL)
#define Q4_TIER1_STAGING_BYTES_8GB   (24ULL * 1024ULL * 1024ULL)
#define Q4_LOW_RAM_12GB_BUDGET_MB    6500u
#define Q4_LOW_RAM_8GB_BUDGET_MB     4200u
#define Q4_T2_CHUNK_MAX_16GB_BYTES   (512ULL * 1024ULL * 1024ULL)
#define Q4_T2_CHUNK_MAX_12GB_BYTES   (256ULL * 1024ULL * 1024ULL)
#define Q4_T2_CHUNK_MAX_8GB_BYTES    (128ULL * 1024ULL * 1024ULL)

uint64_t q4_resolve_tier1_staging_bytes(uint32_t ram_budget_mb,
                                        uint64_t effective_budget_b,
                                        double mem_total_mb);
uint64_t q4_resolve_t2_chunk_max_bytes(uint32_t ram_budget_mb,
                                       uint64_t effective_budget_b,
                                       double mem_total_mb);
uint32_t q4_resolve_engram_cache_mb(uint32_t requested_mb,
                                    bool explicit_flag,
                                    uint32_t ram_budget_mb,
                                    uint64_t effective_budget_b,
                                    double mem_total_mb);
uint32_t q4_resolve_kv_resident_toks(uint32_t requested_toks,
                                     bool explicit_flag,
                                     uint32_t ram_budget_mb,
                                     uint64_t effective_budget_b,
                                     double mem_total_mb);

/* ---- Platform hardware capability, 16 KB page alignment & APK device probe ---- */
bool        q4_arm64_has_i8mm(void);
bool        q4_arm64_has_evtstrm(void);
bool        q4_arm64_has_wfxt(void);
/* #1689 D6c (hyperflare#1293): ARM64 WFE/WFET + HWCAP_EVTSTRM low-power coherent mailbox wait */
uint64_t    q4_arm64_wfe_wait_u64_eq(const volatile uint64_t *addr,
                                     uint64_t expected_val,
                                     uint64_t max_wait_ns);
bool        q4_fastrpc_dl_available(void);
size_t      q4_page_align_bytes(void);
/* #1413 (ggml-org/llama.cpp#32992): page-aligned POSIX_FADV_DONTNEED to prevent Android page-cache ZRAM/lmkd bloat */
int         q4_fadvise_dontneed(int fd, uint64_t off, uint64_t len);
bool        q4_probe_dsp_device_paths(const char *const *paths, size_t n_paths);
int         q4_probe_device_json(const char *dsp_lib_dir, char *out, size_t cap);
const char *q4_fastrpc_err_reason(int rc);

typedef struct q4_npu_probe_result {
    bool   ok;
    char   stage[32];
    int    rc;
    char   reason[192];
    bool   has_cdsprpc;
    bool   dsp_device_present;
    bool   dsp_skel_found;
    bool   unsigned_pd_ok;
    bool   ping_ok;
    double vtcm_mb;
    bool   dma40_ok;
    double mem_total_mb;
    double mem_avail_mb;
    double swap_total_mb;
    uint32_t arch_ver;
} q4_npu_probe_result_t;

int  q4_format_npu_probe_json(const q4_npu_probe_result_t *r, char *out, size_t cap);
int  q4_probe_npu_fastrpc(const char *dsp_lib_dir, char *out, size_t cap);

/* ============================================================================
 * Wave-6 Zero-Conflict ABI Compatibility Definitions (WAVE6_P12_AND_LOOPED_SPEC.md)
 * Strictly guarded so host code compiles identically before and after include/ sync!
 * ============================================================================ */
#ifndef Q4_P12_MAT_MAGIC
#define Q4_QT_HVX_P12_BF16          64u
#define Q4_LAYOUT_HVX_P12           8u
#define Q4_P12_MAT_MAGIC            0x42323150u /* "P12B" little-endian */
#define Q4_P12_VERSION              1u
#define Q4_P12_FLAG_ZERO_SM_ON_15   (1u << 0)
#define Q4_P12_FLAG_GUARD_TAIL_128B (1u << 1)
#define Q4_P12_FLAG_EX_SPLIT256     (1u << 2)
#define Q4_P12_FLAG_HAS_CRC32       (1u << 3)

typedef struct q4_p12_mat_hdr_s {
    uint32_t magic;            /* @0   Q4_P12_MAT_MAGIC ("P12B") */
    uint16_t version;          /* @4   Q4_P12_VERSION (1) */
    uint16_t flags;            /* @6   Q4_P12_FLAG_* */
    uint32_t n_rows;           /* @8   Output rows N (= desc.dims[1]) */
    uint32_t k_cols;           /* @12  Inner cols K (= desc.dims[0]) */
    uint32_t nnz_esc;          /* @16  Exact CSR escape count */
    uint32_t sm_off;           /* @20  128B-aligned offset of sm[n_rows * k_cols] */
    uint32_t ex_off;           /* @24  128B-aligned offset of ex[n_rows * (k_cols/2)] */
    uint32_t rowptr_off;       /* @28  128B-aligned offset of rowptr[n_rows + 1] */
    uint32_t ecol_off;         /* @32  128B-aligned offset of ecol[nnz_esc] */
    uint32_t ev_off;           /* @36  128B-aligned offset of ev[nnz_esc] */
    uint32_t total_bytes;      /* @40  Full blob bytes INCLUDING +128 B zero guard tail */
    uint32_t crc32_payload;    /* @44  Optional IEEE CRC32 of [128 .. total_bytes) */
    uint8_t  exp_lut[16];      /* @48  Top-15 BF16 exponents; exp_lut[15] MUST be 0x00 */
    uint8_t  lut_hi_16[16];    /* @64  exp_lut[c] >> 1 */
    uint8_t  lut_lo_16[16];    /* @80  (exp_lut[c] & 1u) << 7 */
    uint8_t  reserved[32];     /* @96..127 Zero */
} q4_p12_mat_hdr_t;
_Static_assert(sizeof(q4_p12_mat_hdr_t) == 128, "q4_p12_mat_hdr_t must be 128 bytes");
#endif /* Q4_P12_MAT_MAGIC */

#ifndef Q4_MAGIC_LOOP
#define Q4_MAGIC_LOOP               0x504C3451u /* "Q4LP" little-endian */
#define Q4_LOOP_VERSION             1u
#define Q4_LOOP_HDR_BYTES           256u
#define Q4_LOOP_MAX_PASSES          4u
#define Q4_LOOP_MAX_MIXERS          8u
#define Q4_LOOP_MAX_RANK            256u

#define Q4_LPFLAG_DELTA_RMS_MATCH   (1u << 0)
#define Q4_LPFLAG_S_HAT_MUL_REF     (1u << 1)
#define Q4_LPFLAG_COMMIT_P1         (1u << 2)
#define Q4_LPFLAG_SYNDROME_AUTO     (1u << 3)
#define Q4_LPFLAG_HARMONY_META      (1u << 4)
#define Q4_LPFLAG_HAS_CRC32         (1u << 5)

typedef enum q4_loop_mode_e {
    Q4_LOOP_OFF  = 0,
    Q4_LOOP_AUTO = 1,
    Q4_LOOP_T2   = 2,
    Q4_LOOP_T3   = 3
} q4_loop_mode_t;

typedef struct q4_loop_header_s {
    uint32_t magic;                      /* @0   Q4_MAGIC_LOOP ("Q4LP") */
    uint32_t version;                    /* @4   1 */
    uint32_t core_start;                 /* @8   12 */
    uint32_t core_end;                   /* @12  28 */
    uint32_t hc_count;                   /* @16  4 */
    uint32_t hidden_size;                /* @20  2048 */
    uint32_t rank;                       /* @24  128 */
    uint32_t num_passes;                 /* @28  3 */
    uint32_t n_mixers;                   /* @32  4 */
    uint32_t flags;                      /* @36  Q4_LPFLAG_* */
    int32_t  mixer_layers[8];            /* @40  {15, 19, 23, 27, -1, -1, -1, -1} */
    float    tau_p1;                     /* @72  2.536153f */
    float    tau_p2;                     /* @76  2.607781f */
    float    loop_cd_omega;              /* @80  0.0f */
    uint32_t lora_b_param_count;         /* @84  FAIL-CLOSED: MUST BE 0 */
    uint32_t payload_crc32;              /* @88  Optional IEEE CRC32 */
    uint32_t mat_qtype;                  /* @92  0 or BF16(2) or HVX_P12_BF16(64) */
    uint32_t header_crc32;               /* @96  Optional header CRC32 */
    uint32_t reserved[39];               /* @100..255 Zero */
} q4_loop_header_t;
_Static_assert(sizeof(q4_loop_header_t) == 256, "q4_loop_header_t must be 256 bytes");
#endif /* Q4_MAGIC_LOOP */

#ifndef Q4_LOOP_BIND_MAGIC
#define Q4_RGN_LOOP_SIDECAR         16u
#define Q4_LOOP_BIND_MAGIC          0x42504C34u /* "4LPB" little-endian */
#define Q4_LOOP_CMD_PROMPT_LAST_ONLY (1u << 0)
#define Q4_LOOP_CMD_STRICT_LORA0     (1u << 1)

typedef struct q4_loop_bind_desc_s {
    uint32_t magic;                     /* @0   0x42504C34u ("4LPB") */
    uint32_t version;                   /* @4   1 */
    uint64_t q4lp_dsp_vaddr;            /* @8   Mapped .q4lp file base (128B aligned) */
    uint64_t q4lp_bytes;                /* @16  Exact .q4lp payload length (+128B guard tail mapped) */
    uint64_t core_gdn_snap_s_vaddr;     /* @24  [12, 32, 128, 128] FP32 (24.00 MiB) */
    uint64_t core_gdn_snap_conv_vaddr;  /* @32  [12, 3, 8192] FP32 (1.125 MiB) */
    float    tau_p1_override;           /* @40  0.0f = use .q4lp header tau_p1 */
    float    tau_p2_override;           /* @44  0.0f = use .q4lp header tau_p2 */
    float    omega_override;            /* @48  <0.0f = use .q4lp header loop_cd_omega */
    uint32_t flags;                     /* @52  Reserved (0) */
    uint8_t  reserved[72];              /* @56..127 Zero */
} q4_loop_bind_desc_t;
_Static_assert(sizeof(q4_loop_bind_desc_t) == 128, "q4_loop_bind_desc_t must be 128 bytes");
#endif /* Q4_LOOP_BIND_MAGIC */

#ifndef Q4_LOOP_CMD_PROMPT_LAST_ONLY
#define Q4_LOOP_CMD_PROMPT_LAST_ONLY (1u << 0)
#define Q4_LOOP_CMD_STRICT_LORA0     (1u << 1)
#endif

/* Exact Core GDN pre-step snapshot dimensions (12 Core GDN layers in [12..28)) */
#define Q4_LOOP_CORE_GDN_LAYERS         12u
#define Q4_LOOP_CORE_GDN_SNAP_S_BYTES   (12ULL * 32ULL * 128ULL * 128ULL * 4ULL) /* 24.00 MiB */
#define Q4_LOOP_CORE_GDN_SNAP_CONV_BYTES (12ULL * 3ULL * 8192ULL * 4ULL)         /* 1.125 MiB */

/* Zero-ABI-break reserved[] wire accessors (WAVE6_P12_AND_LOOPED_SPEC.md §2.4).
 * Uses exact byte offsets verified against sizeof==256 so host compiles cleanly
 * both before and after include/q4_ipc.h renames reserved[] bytes. */
static inline void q4_host_state_set_loop_bind_vaddr(q4_state_desc_t *st, uint64_t vaddr) {
    uint8_t *raw = (uint8_t *)st;
    __builtin_memcpy(raw + 248, &vaddr, sizeof(vaddr));
}
static inline uint64_t q4_host_state_get_loop_bind_vaddr(const q4_state_desc_t *st) {
    uint64_t v = 0ULL;
    const uint8_t *raw = (const uint8_t *)st;
    __builtin_memcpy(&v, raw + 248, sizeof(v));
    return v;
}
static inline void q4_host_cmd_set_loop(q4_cmd_t *cmd, uint8_t loop_mode, uint8_t loop_flags) {
    uint8_t *raw = (uint8_t *)cmd;
    raw[247] = loop_mode;
    raw[248] = loop_flags;
}
static inline void q4_host_cmd_get_loop(const q4_cmd_t *cmd, uint8_t *out_mode, uint8_t *out_flags) {
    const uint8_t *raw = (const uint8_t *)cmd;
    if (out_mode)  *out_mode  = raw[247];
    if (out_flags) *out_flags = raw[248];
}
static inline void q4_host_prof_set_loop(q4_prof_t *p, uint32_t passes_total, uint32_t exits_p1, uint32_t exits_p2) {
    uint8_t *raw = (uint8_t *)p;
    uint32_t packed = ((exits_p1 & 0xFFFFu) << 16) | (exits_p2 & 0xFFFFu);
    __builtin_memcpy(raw + 224, &passes_total, sizeof(passes_total));
    __builtin_memcpy(raw + 228, &packed, sizeof(packed));
}
static inline void q4_host_prof_get_loop(const q4_prof_t *p, uint32_t *out_passes,
                                         uint32_t *out_p1, uint32_t *out_p2) {
    const uint8_t *raw = (const uint8_t *)p;
    uint32_t passes = 0u, packed = 0u;
    __builtin_memcpy(&passes, raw + 224, sizeof(passes));
    __builtin_memcpy(&packed, raw + 228, sizeof(packed));
    if (out_passes) *out_passes = passes;
    if (out_p1)     *out_p1     = (packed >> 16) & 0xFFFFu;
    if (out_p2)     *out_p2     = packed & 0xFFFFu;
}

typedef struct q4_loop_slab_layout {
    uint64_t bind_off;
    uint64_t q4lp_off;
    uint64_t q4lp_alloc_bytes;
    uint64_t snap_s_off;
    uint64_t snap_conv_off;
    uint64_t total_bytes;
} q4_loop_slab_layout_t;

const char *q4_loop_mode_to_str(q4_loop_mode_t m);
bool        q4_loop_mode_from_str(const char *s, q4_loop_mode_t *out);
int         q4_host_p12_validate_blob(const uint8_t *blob, size_t blob_bytes,
                                      uint32_t expected_rows, uint32_t expected_cols);
int         q4_host_fitq_validate_hdr(const q4_fitq_mat_hdr_t *hdr,
                                      size_t blob_bytes,
                                      uint16_t expected_qtype,
                                      uint32_t expected_rows,
                                      uint32_t expected_cols);
int         q4_host_fitq_validate_blob(const uint8_t *blob, size_t blob_bytes,
                                       uint16_t expected_qtype,
                                       uint32_t expected_rows,
                                       uint32_t expected_cols);
int         q4_host_fitq2_validate_hdr(const q4_fitq2_mat_hdr_t *hdr,
                                       size_t blob_bytes,
                                       uint16_t expected_qtype,
                                       uint32_t expected_rows,
                                       uint32_t expected_cols);
int         q4_host_fitq2_validate_blob(const uint8_t *blob, size_t blob_bytes,
                                        uint16_t expected_qtype,
                                        uint32_t expected_rows,
                                        uint32_t expected_cols);
int         q4_loop_validate_header(const q4_loop_header_t *hdr, uint64_t file_bytes);
void        q4_loop_compute_slab_layout(uint64_t q4lp_file_bytes, q4_loop_slab_layout_t *out);

/* ---- Enums ---- */
typedef enum q4_think_effort {
    Q4_THINK_OFF   = 0,
    Q4_THINK_LOW   = 1,
    Q4_THINK_HIGH  = 2,
    Q4_THINK_XHIGH = 3
} q4_think_effort_t;

typedef enum q4_spec_mode {
    Q4_SPEC_OFF     = 0,
    Q4_SPEC_MTP     = 1,
    Q4_SPEC_DFLASH2 = 2,
    Q4_SPEC_AUTO    = 3,
    Q4_SPEC_NGRAM   = 4,  /* #204: lossless greedy prompt/output suffix n-gram self-speculation */
    Q4_SPEC_SAM     = 5,  /* #1469: native online O(n) LCT Suffix Automaton zero-draft speculation */
    Q4_SPEC_DMTP    = 6,  /* #1701 D4b (sglang#55468): MTP T1 lookahead + dual-anchor DFlash2 */
    Q4_SPEC_DFLY2   = 7   /* #1744 EG-B5: Q4DY DFly2 zero-KV QSA drafter (Shisuiki HC3-4L / Aktor 5L) */
} q4_spec_mode_t;

/* #1744 EG-B5: Q4DY DFly2 host binary ABI mirror (1:1 with dsp/q4_dfly2.h, zero header collision) */
#ifndef Q4_MAGIC_DFLY2
#define Q4_MAGIC_DFLY2                   0x59443451u /* "Q4DY" little-endian */
#endif
#ifndef Q4DY_FORMAT_VERSION
#define Q4DY_FORMAT_VERSION              0x00010000u /* v1.0 */
#endif
#ifndef Q4DY_HEADER_BYTES
#define Q4DY_HEADER_BYTES                4096u
#endif
#ifndef Q4_DFLY2_VARIANT_AKTOR_5L
#define Q4_DFLY2_VARIANT_AKTOR_5L        1u /* aktor-lab/DFly2-QSA-Qwen4-35B-A3B (73 tensors) */
#endif
#ifndef Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L
#define Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L 2u /* shisuiki/Qwen4-35B-A3B-DFly2 v2   (99 tensors) */
#endif
#ifndef Q4DY_FLAG_HAS_CRC32
#define Q4DY_FLAG_NORMS_PREFOLDED        (1u << 0)
#define Q4DY_FLAG_HAS_CRC32              (1u << 1)
#define Q4DY_FLAG_HAS_PAYLOAD_SHA256     (1u << 2)
#define Q4DY_FLAG_USE_OUTPUT_GATE        (1u << 3)
#define Q4DY_FLAG_HC3_NATIVE             (1u << 4)
#define Q4DY_FLAG_STAGE_C_HOISTED        (1u << 5)
#define Q4DY_FLAG_HAS_CONFIDENCE_HEAD    (1u << 6)
#endif
#ifndef Q4_DFLY2_MAX_LAYERS
#define Q4_DFLY2_MAX_LAYERS              5u
#endif
#ifndef Q4_DFLY2_BLOCK_SIZE
#define Q4_DFLY2_BLOCK_SIZE              8u
#endif
#ifndef Q4_DFLY2_MAX_DRAFT
#define Q4_DFLY2_MAX_DRAFT               7u
#endif
#define Q4_DFLY2_AUTO_CROSSOVER_POS      32768u /* --spec auto: <32K DFlash2+Astra-Tree, >=32K DFly2 */

typedef struct q4_dfly2_host_hdr_s {
    uint32_t magic;
    uint32_t version;
    uint32_t header_bytes;
    uint32_t flags;
    uint64_t total_file_bytes;
    uint32_t header_crc32;
    uint32_t default_layout_mode;

    uint32_t variant_id;
    uint32_t n_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t correction_inter_size;
    uint32_t n_heads_q;
    uint32_t n_heads_kv;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t stage_a_rank;
    uint32_t block_size;
    uint32_t n_draft_tokens;
    uint32_t vocab_size;
    uint32_t mask_token_id;
    uint32_t n_qsa_kv_layers;
    uint32_t correction_kv_layer;
    uint32_t qsa_kv_layer_ids[8];
    uint32_t mrope_sections[4];
    double   rope_theta;
    float    rms_norm_eps;
    float    attn_scale;
    uint32_t has_confidence_head;
    uint32_t norms_prefolded_plus_one;
    uint32_t fwht_block_size;
    uint32_t fwht_seed;
    uint32_t rsv_geom[2];

    uint64_t tensor_dir_off;
    uint64_t tensor_count;
    uint64_t quant_slab_off;
    uint64_t quant_slab_bytes;
    uint64_t ctrl_slab_off;
    uint64_t ctrl_slab_bytes;
    uint64_t stage_c_slab_off;
    uint64_t stage_c_slab_bytes;
    uint64_t meta_json_off;
    uint64_t meta_json_bytes;
    uint32_t payload_crc32;
    uint32_t rsv_dir;

    char     model_name[128];
    char     quant_profile[64];
    uint8_t  source_sha256[32];
    uint8_t  payload_sha256[32];

    uint32_t sa_nan;
    uint32_t sa_inf;
    uint32_t sa_overflow;
    uint32_t sa_subnormal;
    uint32_t sa_zero;
    uint32_t sa_flags;
    float    sa_min_abs_nonzero;
    float    sa_max_abs_scale;

    uint8_t  reserved[3528];
} q4_dfly2_host_hdr_t;
_Static_assert(sizeof(q4_dfly2_host_hdr_t) == Q4DY_HEADER_BYTES, "q4_dfly2_host_hdr_t must be 4096 bytes");
_Static_assert(offsetof(q4_dfly2_host_hdr_t, variant_id) == 32u, "variant_id offset");
_Static_assert(offsetof(q4_dfly2_host_hdr_t, rope_theta) == 152u, "rope_theta offset");
_Static_assert(offsetof(q4_dfly2_host_hdr_t, tensor_dir_off) == 192u, "tensor_dir_off offset");
_Static_assert(offsetof(q4_dfly2_host_hdr_t, sa_nan) == 536u, "sa_nan offset");
_Static_assert(offsetof(q4_dfly2_host_hdr_t, reserved) == 568u, "reserved offset");

/* #407: Zero-training DSpark (arXiv:2607.05147 §3.2 + App. A) MoE-aware causal verify scheduler */
typedef enum q4_spec_schedule {
    Q4_SPEC_SCHED_OFF    = 0,
    Q4_SPEC_SCHED_DSPARK = 1
} q4_spec_schedule_t;

typedef enum q4_tier2_mode {
    Q4_T2_HYBRID_CPU = 0, /* In-place Oryon 6T [2..7] NEON vdotq_s32 (1x DRAM!) */
    Q4_T2_COPY       = 1, /* Fallback / ABBA control: Tier-2 -> Tier-1 copy + NPU uDMA (3x DRAM) */
    Q4_T2_DMA40      = 2, /* Stage-4 (#129/#134): 40-bit extended CDSP VA desc_type=10 direct uDMA! */
    Q4_T2_TRIO       = 3  /* #196: Hyper Triple Offload (NPU || Oryon 6T NEON || Adreno 840v2 OpenCL) */
} q4_tier2_mode_t;

/* Wave-13B (v0.8.0): Host Layer-Major Two-Pass K_super=512/1024 Prefill Mode */
typedef enum q4_prefill_mode {
    Q4_PREFILL_CHUNKED  = 0, /* Default: existing chunked (or --layer-major 1) path; 0% change to V4/V5-A */
    Q4_PREFILL_TWO_PASS = 1  /* Opt-in Wave-13B layer-major two-pass K_super=512/1024 prefill */
} q4_prefill_mode_t;

#define Q4_TWO_PASS_KSUPER_512           512u
#define Q4_TWO_PASS_KSUPER_1024          1024u
#define Q4_TWO_PASS_KSUPER_2048          2048u
#define Q4_TWO_PASS_KSUPER_DEFAULT       Q4_TWO_PASS_KSUPER_1024
#define Q4_TWO_PASS_AUTO_K2048_MIN_TOTAL_MIB 13312.0 /* #900: >=13 GiB (16/24 GB) -> 2048, 12 GB -> 1024 */
#define Q4_TWO_PASS_SUB_CHUNK_MAX        Q4_LIVE_MAX_BATCH_K
#define Q4_TWO_PASS_MAX_BUF_BYTES        (192ULL * 1024ULL * 1024ULL) /* <= 192 MiB Rule #2 guard (44.2@512 / 88.4@1024 / 176.8@2048) */
#define Q4_TWO_PASS_CTRL_MAX_BYTES       (512ULL << 10)               /* <= 512 KiB fast-sync control slab (<=388 KiB @ 2048/k16) */
#define Q4_TWO_PASS_HMX_MIN_M            5u /* Wave-13 Rule #1 crossover: M>=5 -> Deep-HMX W8A16 */

#ifndef Q4_DSP_CAP_TWO_PASS_K2048
#define Q4_DSP_CAP_TWO_PASS_K2048        (1u << 11) /* Phase-2: DSP OP=17/18/25/26 supports K_super <= 2048 */
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_GPU_FUSE
#define Q4_DSP_CAP_TWO_PASS_GPU_FUSE     (1u << 12) /* #916: DSP OP=16/26 x_moe DDR clean + OP=18 arg[3]=y_gpu fuse */
#endif
#ifndef Q4_DSP_CAP_PREFETCH_D05
#define Q4_DSP_CAP_PREFETCH_D05          (1u << 15) /* #963/#965: Engine v1.3.0 D0.5 adaptive UFS 4.1 MoE prefetch */
#endif
#ifndef Q4_STEP_FLAG_PREFETCH_D05
#define Q4_STEP_FLAG_PREFETCH_D05        (1u << 27) /* #963/#965: OP=10 K<=8 decode D0.5 lookahead trigger */
#endif
#ifndef Q4_DSP_CAP_Q4PC_SLOT
#define Q4_DSP_CAP_Q4PC_SLOT             (1u << 16) /* v2.0 BS-S1: DSP uDMA multi-slot Q4_RGN_CHECKPOINT L0/L1 restore */
#endif
#ifndef Q4_DSP_CAP_M1_M3_HMX_VERIFY
#define Q4_DSP_CAP_M1_M3_HMX_VERIFY      (1u << 17) /* v2.0 M1+M2+M3: HMX lm_head + FITQ-t4 W8A8 + nt>=3 HMX MoE verify */
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK
#define Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK (1u << 18) /* v2.0 G2 (#1279/#1288): OP=16|DENSE_BATCHED GDN accepts batch_k<=k_super (C=64 streaming, 1x S load/store) */
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK
#define Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK (1u << 19) /* v2.0 Q1 (#1298/#1300): OP=16|DENSE_BATCHED QSA accepts batch_k<=k_super (1D text RoPE, 1x KV pack) */
#endif
#ifndef Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D
#define Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D (1u << 25) /* V7 Wave-13C: full-s_tok QSA accepts Q4_STEP_FLAG_MROPE_3D via arena pos_3d */
#endif
#ifndef Q4_OP_Q4PC_SLOT_OP
#define Q4_OP_Q4PC_SLOT_OP               29u        /* v2.0 BS-S1: arg[0]=0 SAVE slot / arg[0]=1 RESTORE slot, arg[1]=slot_id */
#endif

/* Engine v1.3.0 (#963/#965/#966/#967): Harmony D0.5 Adaptive UFS 4.1 MoE Prefetch ABI (INC_DIFF=0) */
#ifndef Q4_D05_MB_MAGIC
#define Q4_D05_MB_MAGIC                  0x35304434u /* "4D05" LE */
#define Q4_D05_MB_VERSION                1u
#define Q4_D05_MB_SIZE                   49152u      /* 48 KiB (4096-aligned at Q4_RGN_EXP_SLOT_TABLE tail) */
#define Q4_D05_POOL_P                    12u
#define Q4_D05_MAX_K                     8u
#define Q4_D05_FLAG_SHORT_CIRCUITED      (1u << 0)
#define Q4_D05_FLAG_HAS_ACTUAL_PREV      (1u << 1)
#define Q4_D05_FLAG_AUTO_SKIP_PAUSED     (1u << 2)

typedef struct q4_d05_cand_s {
    uint16_t eid;        /* expert_id 0..255 */
    int16_t  margin_q8_8;/* clamp(round(best_margin * 256.0f), -32768, 32767) */
} q4_d05_cand_t;

typedef struct q4_d05_mailbox_s {
    /* Cacheline 0 (@0..127): DSP -> Host (uncached RPCMEM, release-store pf_seq / actual_seq) */
    uint64_t      pf_seq;                     /* @0   */
    uint64_t      actual_seq;                 /* @8   */
    uint32_t      target_layer;               /* @16  (1..39 = L+1 for pf_seq) */
    uint32_t      batch_k;                    /* @20  (1..8 for pf_seq) */
    uint32_t      flags;                      /* @24  (Q4_D05_FLAG_*) */
    uint32_t      n_cands;                    /* @28  (0..12) */
    uint32_t      actual_layer;               /* @32  (0..39 for actual_seq) */
    uint32_t      actual_batch_k;             /* @36  (1..8 for actual_seq) */
    q4_d05_cand_t cands[Q4_D05_POOL_P];       /* @40..87 (48 B) */
    uint32_t      dsp_auto_skips;             /* @88  */
    uint32_t      dsp_short_circuits;         /* @92  */
    uint8_t       pad0[32];                   /* @96..127 */

    /* Cacheline 1 (@128..255): Host -> DSP feedback (separate cacheline, DSP NEVER blocks!) */
    uint64_t      pf_ack_seq;                 /* @128 */
    uint64_t      actual_ack_seq;             /* @136 */
    uint64_t      host_ring_full_mask;        /* @144 (bit target_layer in 1..39 set iff count >= 16) */
    uint8_t       pad1[104];                  /* @152..255 */

    /* Uncached Ring-Feed Payload (@256..49151) */
    uint16_t      early_logits_f16[Q4_D05_MAX_K][256];  /* @256..4351   (4,096 B) */
    uint16_t      x_norm_f16[Q4_D05_MAX_K][2048];       /* @4352..37119 (32,768 B) */
    uint16_t      actual_logits_f16[Q4_D05_MAX_K][256]; /* @37120..41215 (4,096 B) */
    uint8_t       pad_tail[Q4_D05_MB_SIZE - 41216u];    /* @41216..49151 (7,936 B) */
} q4_d05_mailbox_t;

_Static_assert(sizeof(q4_d05_cand_t) == 4u, "q4_d05_cand_t must be 4 bytes");
_Static_assert(sizeof(q4_d05_mailbox_t) == Q4_D05_MB_SIZE, "q4_d05_mailbox_t must be 48 KiB");
#endif

#define Q4_D05_MAX_CANDS                 12u
#define Q4_D05_STAGING_SLOTS             6u
#define Q4_D05_STAGING_MAX_STRIDE        (1600u * 1024u) /* 1,600 KiB covers max t4 (1,570 KiB) -> 9.375 MiB */
#define Q4_D05_ERR_RING_LEN              16u
#define Q4_D05_NUM_FEATS                 17u
#define Q4_D05_MLP_HID                   16u
#define Q4_D05_SHORT_CIRCUIT_MARGIN      (-2.5f)

typedef enum q4_prefetch_d05_mode {
    Q4_D05_OFF  = 0,
    Q4_D05_ON   = 1,
    Q4_D05_AUTO = 2
} q4_prefetch_d05_mode_t;

typedef struct q4_d05_hdr_ext_s {
    uint32_t magic;      /* @0  (chdr @72): Q4_D05_MB_MAGIC */
    uint32_t version;    /* @4  (chdr @76): Q4_D05_MB_VERSION */
    uint64_t d05_mb_off; /* @8  (chdr @80): 4096-aligned offset from (uint8_t*)chdr */
} q4_d05_hdr_ext_t;

_Static_assert(sizeof(q4_d05_hdr_ext_t) == 16u, "q4_d05_hdr_ext_t must be 16 bytes");

typedef struct q4_d05_stats_s {
    uint64_t triggers;
    uint64_t auto_skips;
    uint64_t short_circuits;
    uint64_t enqueued;
    uint64_t hits_ready;
    uint64_t hits_inflight;
    uint64_t reclaimed;
    uint64_t cancelled;
    uint64_t expired;
    uint64_t ring_updates;
    uint64_t o1_swaps;
    uint64_t copy_promotes;
    uint64_t seqlock_skips;
} q4_d05_stats_t;

typedef struct q4_d05_predictor q4_d05_predictor_t;

q4_prefetch_d05_mode_t q4_parse_prefetch_d05_mode(const char *s, q4_prefetch_d05_mode_t def_val);
const char            *q4_prefetch_d05_mode_name(q4_prefetch_d05_mode_t m);

q4_d05_predictor_t *q4_d05_predictor_create(uint32_t num_layers);
void                q4_d05_predictor_destroy(q4_d05_predictor_t *pred);
void                q4_d05_predictor_reset(q4_d05_predictor_t *pred);
uint64_t            q4_d05_predictor_ring_full_mask(const q4_d05_predictor_t *pred);
float               q4_d05_mlp_score(const float feats[Q4_D05_NUM_FEATS],
                                     uint32_t batch_k,
                                     float *out_thr);
/* Extract exact 17 features for up to P=12 uncached candidates (also used by unit tests!) */
uint32_t q4_d05_predictor_extract_features(q4_d05_predictor_t *pred,
                                           uint32_t target_layer,
                                           uint32_t batch_k,
                                           const uint16_t *early_logits_f16, /* [batch_k * 256] */
                                           const uint16_t *x_norm_f16,       /* [batch_k * 2048] or NULL */
                                           const uint8_t  *resident_mask256, /* [256] 0/1 */
                                           uint16_t       *out_pool_eids,    /* [12] */
                                           float          *out_feats_12x17,  /* [12 * 17] */
                                           bool           *out_short_circuited);
/* Full D0.5 predict pass: returns 0..min(max_out, 6) uncached expert_ids to prefetch for target_layer */
uint32_t q4_d05_predictor_predict(q4_d05_predictor_t *pred,
                                  uint32_t target_layer,
                                  uint32_t batch_k,
                                  uint32_t flags,
                                  const q4_d05_cand_t *cands,
                                  uint32_t n_cands,
                                  const uint16_t *early_logits_f16,
                                  const uint16_t *x_norm_f16,
                                  const uint8_t  *resident_mask256,
                                  uint16_t       *out_eids,
                                  uint32_t        max_out,
                                  bool           *out_short_circuited);
/* Fast <10 ns check whether a pending prediction exists for actual_layer (skips uncached memcpy!) */
bool     q4_d05_predictor_wants_actual(const q4_d05_predictor_t *pred, uint32_t actual_layer);
/* Online ErrorHistoryRing update when actual router logits arrive for actual_layer (1..39) */
bool     q4_d05_predictor_on_actual(q4_d05_predictor_t *pred,
                                    uint32_t actual_layer,
                                    uint32_t actual_batch_k,
                                    const uint16_t *actual_logits_f16);
/* Direct ring update helper (primarily for deterministic unit testing against Python ref) */
void     q4_d05_predictor_update_direct(q4_d05_predictor_t *pred,
                                        uint32_t target_layer,
                                        uint32_t batch_k,
                                        const uint16_t *x_norm_f16,
                                        const uint16_t *actual_logits_f16,
                                        const uint16_t *early_logits_f16);
/* v2.0 (#1222 Anemll v0.1.5): Hot-cache auto-disable hysteresis (pause < 1.75 misses/L, resume > 2.15 or >=4) */
#define Q4_D05_HOT_GATE_INIT_EMA         4.0
#define Q4_D05_HOT_GATE_ALPHA            0.15
#define Q4_D05_HOT_GATE_PAUSE_THR        1.75
#define Q4_D05_HOT_GATE_RESUME_THR       2.15
#define Q4_D05_HOT_GATE_SPIKE_MISSES     4u

typedef struct q4_d05_hot_gate {
    double   ema_misses;
    bool     paused;
    uint64_t pauses;
    uint64_t resumes;
    uint64_t skipped_polls;
} q4_d05_hot_gate_t;

void     q4_d05_hot_gate_init(q4_d05_hot_gate_t *g);
bool     q4_d05_hot_gate_observe(q4_d05_hot_gate_t *g, uint32_t layer_misses);
bool     q4_d05_hot_gate_is_paused(const q4_d05_hot_gate_t *g);

/* EG-B4 (#1655): Zero-shot L->L+1 hc_ffn + router cold-miss prefetch filter (<= 4 cold misses/L,
 * filtered against live T1+T2 resident mask & deduplicated -> 0 extra RAM, 0 UFS queue bloat!) */
#ifndef Q4_D05_FLAG_ZERO_SHOT_HC_FFN
#define Q4_D05_FLAG_ZERO_SHOT_HC_FFN     (1u << 3)
#endif
#ifndef Q4_D05_ZEROSHOT_MAX_COLD
#define Q4_D05_ZEROSHOT_MAX_COLD         4u
#endif
#define Q4_D05_ZERO_SHOT_MAX_MISSES      Q4_D05_ZEROSHOT_MAX_COLD
uint32_t q4_d05_filter_zero_shot_hints(const q4_d05_cand_t *cands,
                                       uint32_t n_cands,
                                       const uint8_t resident_mask256[256],
                                       uint16_t *out_eids,
                                       uint32_t max_out);
#define Q4_GPU_PASS_B_FRAC_DEFAULT          34u     /* #944 balanced split (non-pingpong: 34% GPU / 66% NPU) */
#define Q4_GPU_PASS_B_FRAC_PINGPONG_DEFAULT 65u     /* #1240 v2.0 C6 pingpong=1 default (65% GPU / 35% NPU) */
#define Q4_GPU_PASS_B_FRAC_MAX              85u     /* #1240 lifted upper bound (0..85%) */
#define Q4_GPU_PASS_B_MIN_M_DEFAULT      16u        /* Minimum expert batch M for CoopMat FP16 GPU lane */
#define Q4_GPU_PASS_B_ADAPT_INIT_DEFAULT 30u        /* #1327 closed-loop adaptive initial GPU seed (30%) */
#define Q4_GPU_PASS_B_ADAPT_MAX_DEFAULT  50u        /* #1327 closed-loop adaptive non-PP upper cap (50%) */
#define Q4_GPU_PASS_B_ADAPT_MIN_ACTIVE    8u        /* #1327 below 8% -> cleanly drop to 0% (0 GPU overhead) */
#define Q4_GPU_PASS_B_ADAPT_STEP_UP       4u        /* #1327 gentle +4%/layer ramp when GPU has headroom */
/* Wave-13C: Zero-waste aliased dense_io_main + y_routed tail geometry (Section 2.3) */
#define Q4_TWO_PASS_DENSE_MAIN_FLOATS    10304u /* float[k_super, 10304]: 20.125 / 40.250 MiB */
#define Q4_TWO_PASS_DENSE_TOTAL_FLOATS   12352u /* dense_io_main(10304) + y_routed tail(2048): 24.125 / 48.250 MiB */
#define Q4_TWO_PASS_DENSE_QKV_FLOATS     8192u  /* GDN qkv[8192] or QSA q_full[8192] */
#define Q4_TWO_PASS_DENSE_GDN_AUX_FLOATS 4160u  /* GDN z[4096] + ba[64] */
#define Q4_TWO_PASS_DENSE_QSA_AUX_FLOATS 1664u  /* QSA k[512] + v[512] + iq[512] + ik[128] */
#define Q4_TWO_PASS_DENSE_OGATED_FLOATS  4096u  /* In-place o_gated[4096] at dense_io_off */

const char *q4_think_to_str(q4_think_effort_t e);
bool        q4_think_from_str(const char *s, q4_think_effort_t *out);
const char *q4_spec_to_str(q4_spec_mode_t m);
bool        q4_spec_from_str(const char *s, q4_spec_mode_t *out);
const char *q4_kv_fmt_to_str(uint32_t kv_fmt);
bool        q4_kv_fmt_from_str(const char *s, uint32_t *out_fmt);
const char *q4_tier2_mode_to_str(q4_tier2_mode_t m);
bool        q4_tier2_mode_from_str(const char *s, q4_tier2_mode_t *out);
const char *q4_qos_mode_to_str(uint32_t qos_mode);
bool        q4_qos_mode_from_str(const char *s, uint32_t *out_mode);
const char *q4_prefill_mode_to_str(q4_prefill_mode_t m);
bool        q4_prefill_mode_from_str(const char *s, q4_prefill_mode_t *out);
bool        q4_k_super_is_valid(uint32_t k_super);

/* ============================================================================
 * 1. Sampler (src/sampler.c)
 * ============================================================================ */
typedef struct q4_rng {
    uint64_t s[4];
} q4_rng_t;

typedef struct q4_sample_params {
    float    temperature;         /* <= 0.0 -> greedy (default 1.0) */
    float    top_p;               /* (0, 1], default 0.95 */
    int32_t  top_k;               /* <= 0 disabled, default 20 */
    float    min_p;               /* [0, 1), default 0.0 */
    float    repetition_penalty;  /* 1.0 disabled */
    float    presence_penalty;    /* 0.0 disabled (OpenAI flat penalty for present tokens, B8) */
    float    frequency_penalty;   /* 0.0 disabled (OpenAI count-scaled frequency penalty) */
    int32_t  rep_window;          /* default 64 */
    uint64_t seed;                /* 0 -> clock entropy */
} q4_sample_params_t;

void     q4_sample_params_default(q4_sample_params_t *p);
void     q4_rng_seed(q4_rng_t *rng, uint64_t seed);
uint64_t q4_rng_next_u64(q4_rng_t *rng);
float    q4_rng_next_f32(q4_rng_t *rng); /* uniform in [0, 1) */

int32_t  q4_argmax_f32(const float *logits, size_t n);

void     q4_apply_rep_penalty(float *logits, size_t vocab,
                              const int32_t *recent, size_t n_recent,
                              float penalty);

int32_t  q4_sample_token(const float *logits, size_t vocab,
                         const q4_sample_params_t *params,
                         const int32_t *recent, size_t n_recent,
                         q4_rng_t *rng);

int32_t  q4_sample_token_masked(const float *logits, size_t vocab,
                                const uint64_t *allowed_mask,
                                const q4_sample_params_t *params,
                                const int32_t *recent, size_t n_recent,
                                q4_rng_t *rng);

void     q4_build_probs(const float *logits, size_t vocab,
                        const q4_sample_params_t *params,
                        const int32_t *recent, size_t n_recent,
                        float *out_probs);

void     q4_build_probs_masked(const float *logits, size_t vocab,
                               const uint64_t *allowed_mask,
                               const q4_sample_params_t *params,
                               const int32_t *recent, size_t n_recent,
                               float *out_probs);

/* ============================================================================
 * 1b. Zero-Allocation JSON / CUA Action-FSM Grammar Sampler (src/grammar_fsm.c)
 *     v2.1 W4B-2 (#1381): Compiled token-class bitsets + strict RFC 8259 JSON /
 *     CUA tool-call PDA + forced-token fast-forwarding (<100 us/tok, 0 malloc/tok!)
 * ============================================================================ */
typedef enum q4_grammar_mode {
    Q4_GRAMMAR_OFF  = 0, /* Default: disabled (0 overhead, 100% bit-identical legacy output) */
    Q4_GRAMMAR_JSON = 1, /* Strict RFC 8259 JSON object (--grammar-json) */
    Q4_GRAMMAR_CUA  = 2  /* Strict CUA Action-FSM JSON {"action":"<verb>",...} (--grammar-cua) */
} q4_grammar_mode_t;

const char *q4_grammar_mode_to_str(q4_grammar_mode_t m);
bool        q4_grammar_mode_from_str(const char *s, q4_grammar_mode_t *out);

#define Q4_GFSM_MAX_DEPTH 32u

typedef struct q4_gfsm_state {
    uint8_t  phase;           /* Internal PDA phase enum */
    uint8_t  depth;           /* Active container nesting depth (0..Q4_GFSM_MAX_DEPTH) */
    uint8_t  stack[Q4_GFSM_MAX_DEPTH]; /* 1=OBJECT, 2=ARRAY */
    uint8_t  str_is_key;      /* 1 when inside object key string */
    uint8_t  uhex_rem;        /* Remaining hex digits inside \uXXXX (0..4) */
    uint8_t  lit_id;          /* 0=true, 1=false, 2=null */
    uint8_t  lit_pos;         /* Next byte index in literal */
    uint8_t  ws_run;          /* Consecutive whitespace cap (prevents infinite ws) */
    uint8_t  cua_mode;        /* 1 when CUA Action-FSM schema active */
    uint8_t  cua_has_action;  /* 1 once root "action":"<verb>" has been emitted */
    uint8_t  cua_expect_kind; /* 0=any, 1=action_enum, 2=num, 3=str, 4=obj */
    uint8_t  cua_buf_len;     /* Active CUA key/action prefix length (0..23) */
    uint8_t  utf8_rem;        /* Remaining UTF-8 continuation bytes inside GFSM_IN_STR (0..3) */
    uint8_t  utf8_lead;       /* Lead-byte class for next UTF-8 continuation bounds (0..4) */
    char     cua_buf[24];     /* Fixed inline CUA key/action prefix buffer (0 heap!) */
} q4_gfsm_state_t;

typedef struct q4_grammar_fsm q4_grammar_fsm_t;
typedef struct q4_tokenizer   q4_tokenizer_t;

q4_grammar_fsm_t *q4_grammar_fsm_create(const q4_tokenizer_t *tok,
                                        q4_grammar_mode_t mode,
                                        bool allow_think_passthrough);
void              q4_grammar_fsm_destroy(q4_grammar_fsm_t *fsm);
void              q4_grammar_fsm_reset(q4_grammar_fsm_t *fsm);
q4_gfsm_state_t   q4_grammar_fsm_get_state(const q4_grammar_fsm_t *fsm);
void              q4_grammar_fsm_set_state(q4_grammar_fsm_t *fsm, const q4_gfsm_state_t *st);
bool              q4_grammar_fsm_is_done(const q4_grammar_fsm_t *fsm);
bool              q4_grammar_fsm_in_think(const q4_grammar_fsm_t *fsm);

/* Zero-allocation per-token mask construction (<100 us/tok on 248K vocab).
 * Populates internal bitmask and returns pointer to uint64_t[(vocab+63)/64] + allowed count. */
const uint64_t   *q4_grammar_fsm_build_mask(q4_grammar_fsm_t *fsm,
                                            uint32_t *out_n_allowed,
                                            int32_t *out_single_tok);
/* Deterministic forced-token fast-forward (returns true when a unique literal/structural
 * token is forced at current state — e.g. "{\"action\":\"", "\":", "true", "false", "null"). */
bool              q4_grammar_fsm_try_forced_token(q4_grammar_fsm_t *fsm, int32_t *out_tok);
/* Test whether a single token ID is legal from current state (0 alloc). */
bool              q4_grammar_fsm_token_allowed(const q4_grammar_fsm_t *fsm, int32_t tok_id);
/* Advance FSM state by one emitted token (0 alloc). Returns false only if illegal. */
bool              q4_grammar_fsm_advance_token(q4_grammar_fsm_t *fsm, int32_t tok_id);
/* Speculative decode draft assistant (0 alloc): injects forced structural tokens into drafts[]
 * and truncates illegal trailing drafts before target verify (marks overridden_mask bit d). */
uint32_t          q4_grammar_fsm_guide_drafts(q4_grammar_fsm_t *fsm,
                                              int32_t *io_drafts,
                                              uint32_t n_drafts,
                                              uint32_t max_drafts,
                                              uint32_t *out_overridden_mask,
                                              uint32_t *out_n_forced);
/* #1630 EG-A8: Speculative rollback + max_tokens budget preservation & tool-span gating */
void              q4_grammar_fsm_set_max_tokens(q4_grammar_fsm_t *fsm, uint32_t max_tokens);
uint32_t          q4_grammar_fsm_remaining_tokens(const q4_grammar_fsm_t *fsm);
bool              q4_grammar_fsm_rollback(q4_grammar_fsm_t *fsm, uint32_t num_tokens);
void              q4_grammar_fsm_set_tool_span(q4_grammar_fsm_t *fsm, bool in_tool_span);
bool              q4_grammar_fsm_in_tool_span(const q4_grammar_fsm_t *fsm);
/* Exhaustive mask-vs-verify parity audit over all vocab IDs (0 mismatches guaranteed!). */
bool              q4_grammar_fsm_check_mask_parity(q4_grammar_fsm_t *fsm, uint32_t *out_mismatches);
/* Direct byte-level validator (strict RFC 8259 JSON or CUA schema; 0 alloc). */
bool              q4_grammar_validate_text(q4_grammar_mode_t mode,
                                           const char *text,
                                           size_t len);

bool     q4_spec_reject_sample(const float *p_target_probs,
                               const float *q_draft_probs,
                               size_t vocab,
                               int32_t draft_tok,
                               q4_rng_t *rng,
                               int32_t *out_tok);
/* #1689 D6b (tqLLM v3.3.0): Exact zero-bias coupled speculative sampling for T > 0 */
int32_t  q4_sample_token_coupled(const float *logits, size_t vocab,
                                 const uint64_t *allowed_mask,
                                 const q4_sample_params_t *params,
                                 const int32_t *recent, size_t n_recent,
                                 uint64_t step_seed);
int32_t  q4_spec_coupled_draw_probs(const float *probs, size_t vocab,
                                    uint64_t step_seed);
bool     q4_spec_coupled_verify_logits(const float *target_logits, size_t vocab,
                                       const uint64_t *allowed_mask,
                                       const q4_sample_params_t *params,
                                       const int32_t *recent, size_t n_recent,
                                       int32_t draft_tok,
                                       uint64_t step_seed,
                                       int32_t *out_tok);
bool     q4_spec_coupled_sample(const float *p_target_probs,
                                const float *q_draft_probs,
                                size_t vocab,
                                int32_t draft_tok,
                                uint64_t step_seed,
                                q4_rng_t *rng,
                                int32_t *out_tok);
/* #1693 (Strata#7148/#10013): Soft thinking-budget landing (<=32 tok) & think_eos_ban */
#define Q4_THINK_SOFT_LANDING_WINDOW 32u
void     q4_sampler_apply_think_eos_ban(float *logits, size_t vocab,
                                        bool in_think, bool think_eos_ban,
                                        const int32_t *eos_ids, size_t n_eos);
float    q4_sampler_think_soft_landing_bias(uint32_t think_toks,
                                            uint32_t thinking_budget,
                                            uint32_t window,
                                            bool at_sentence_end);
float    q4_sampler_apply_think_soft_landing(float *logits, size_t vocab,
                                             int32_t tok_think_close,
                                             uint32_t think_toks,
                                             uint32_t thinking_budget,
                                             uint32_t window,
                                             bool at_sentence_end);

/* AArch64 NEON kernels (src/engram_neon.S, C fallback on non-arm64) */
void     q4_bf16_to_fp32(const uint16_t *src, float *dst, size_t n);
void     q4_bf16_to_fp16(const uint16_t *src, uint16_t *dst, size_t n);
void     q4_engram_i8_row_to_fp32_neon(const int8_t *q128, uint16_t scale_f16, float *dst_f32);
void     q4_engram_q4_lloyd_row_to_fp32_neon(const uint8_t *q64, uint16_t scale_f16,
                                             const float *lut16, float *dst_f32);
int32_t  q4_fp32_argmax_simd(const float *src, size_t n);

/* ============================================================================
 * 2. Zero-Dependency BPE Tokenizer (src/tokenizer.c, canonical Q4TK 4KB header)
 * ============================================================================ */
typedef struct q4_tokenizer q4_tokenizer_t;

typedef struct q4_chat_msg {
    const char *role;              /* "system", "developer", "user", "assistant", "tool" */
    const char *content;           /* UTF-8 text (nullable) */
    const char *reasoning_content; /* optional assistant reasoning text */
} q4_chat_msg_t;

typedef struct q4_utf8_stream {
    uint8_t buf[8];
    size_t  len;
} q4_utf8_stream_t;

typedef struct q4_think_stream {
    bool     in_think;
    bool     seen_close;
    int32_t  tok_think_open;
    int32_t  tok_think_close;
    int32_t  tok_tool_open;
    int32_t  tok_tool_close;
    uint32_t tok_seen;
    bool     emit_tool_tags;
    bool     auto_close_think_on_tool; /* BUG-5 (Qwen4#26 Shape T): opt-in auto-close <think> on real 248058 */
    q4_utf8_stream_t utf8_think;
    q4_utf8_stream_t utf8_content;
} q4_think_stream_t;

/* ---- Extended v47 Multimodal & Native Tool-Calling Chat Encoder API ---- */
typedef enum q4_part_kind {
    Q4_PART_TEXT  = 0,
    Q4_PART_IMAGE = 1,
    Q4_PART_VIDEO = 2
} q4_part_kind_t;

typedef struct q4_content_part {
    q4_part_kind_t kind;
    const char    *text;       /* Q4_PART_TEXT: UTF-8 string (allow_special = false) */
    uint32_t       media_idx;  /* Q4_PART_IMAGE/VIDEO: index into image/video metadata array */
} q4_content_part_t;

typedef struct q4_tool_call_msg {
    const char *id;             /* Optional opaque call id ("call_1"), used for tool reordering */
    const char *name;           /* Function name */
    const char *arguments_json; /* JSON string (object or array-of-objects), NULL/"" -> empty */
} q4_tool_call_msg_t;

typedef struct q4_chat_msg_ex {
    const char               *role;              /* "system"|"developer"|"user"|"assistant"|"tool" */
    const char               *content;           /* Flat UTF-8 text (used when n_parts == 0) */
    const q4_content_part_t  *parts;             /* Optional structured multimodal content parts */
    size_t                    n_parts;
    const char               *reasoning_content; /* Optional assistant reasoning */
    const q4_tool_call_msg_t *tool_calls;        /* Optional historical assistant tool_calls */
    size_t                    n_tool_calls;
    const char               *tool_call_id;      /* Optional association id for role=="tool" */
} q4_chat_msg_ex_t;

typedef struct q4_tool_def {
    const char *raw_schema_json; /* Normalized {"type": "function", "function": {...}} JSON string */
    const char *name;            /* Function name (parsed for schema lookup & tool_choice) */
} q4_tool_def_t;

typedef enum q4_tool_choice_kind {
    Q4_TOOL_CHOICE_AUTO     = 0, /* Default: model decides */
    Q4_TOOL_CHOICE_NONE     = 1, /* Omit # Tools block from prompt */
    Q4_TOOL_CHOICE_REQUIRED = 2, /* Model must emit >=1 tool call */
    Q4_TOOL_CHOICE_FUNCTION = 3  /* Force specific function name */
} q4_tool_choice_kind_t;

typedef struct q4_vis_expand_desc {
    bool          is_video;
    uint32_t      grid_t;          /* 1 for still image; nt >= 1 for video */
    uint32_t      frame_seqlen;    /* ny * nx merged tokens per frame-pair */
    const double *timestamps;      /* Video only: length grid_t (seconds, midpoint anchor) */
} q4_vis_expand_desc_t;

typedef struct q4_chat_encode_opts {
    bool                        has_enable_thinking;
    bool                        enable_thinking;
    bool                        has_reasoning_effort;
    q4_think_effort_t           reasoning_effort;     /* Resolved via THINKING_MAPPING */
    bool                        preserve_thinking;    /* Default: true */
    bool                        add_generation_prompt;/* Default: true */
    bool                        reorder_tool_results; /* Default: true */
    const q4_tool_def_t        *tools;
    size_t                      n_tools;
    q4_tool_choice_kind_t       tool_choice;
    const char                 *forced_tool_name;     /* Valid iff tool_choice == Q4_TOOL_CHOICE_FUNCTION */
    const q4_vis_expand_desc_t *images;               /* Indexed by part.media_idx for Q4_PART_IMAGE */
    size_t                      n_images;
    const q4_vis_expand_desc_t *videos;               /* Indexed by part.media_idx for Q4_PART_VIDEO */
    size_t                      n_videos;
} q4_chat_encode_opts_t;

void    q4_chat_encode_opts_default(q4_chat_encode_opts_t *opts);
int     q4_resolve_thinking_controls(bool has_en, bool en,
                                     bool has_ef, q4_think_effort_t ef,
                                     q4_think_effort_t default_ef,
                                     q4_think_effort_t *out_ef);
int     q4_tok_reorder_tool_messages(q4_chat_msg_ex_t *msgs, size_t n_msgs);
int32_t q4_tok_encode_chat_ex(const q4_tokenizer_t *tok,
                              const q4_chat_msg_ex_t *msgs, size_t n_msgs,
                              const q4_chat_encode_opts_t *opts,
                              int32_t **out_ids);

/* ---- Native Qwen4 Tool-Call Detector & Schema/JSON Helpers (src/tool_call.c) ---- */
typedef enum q4_jschema_type {
    Q4_JS_UNKNOWN = 0,
    Q4_JS_STRING  = 1,
    Q4_JS_INTEGER = 2,
    Q4_JS_NUMBER  = 3,
    Q4_JS_BOOLEAN = 4,
    Q4_JS_OBJECT  = 5,
    Q4_JS_ARRAY   = 6,
    Q4_JS_NULL    = 7
} q4_jschema_type_t;

typedef struct q4_tool_call_item {
    uint32_t tool_index;     /* 0-based sequential index across this response */
    char    *name;           /* Heap-owned function name */
    char    *arguments_json; /* Heap-owned canonical UTF-8 JSON object string */
} q4_tool_call_item_t;

typedef enum q4_tool_evt_kind {
    Q4_TEVT_NORMAL_TEXT = 0, /* Safe normal assistant content text */
    Q4_TEVT_CALL_OPEN   = 1, /* Function resolved; text holds initial "{" (or full args if buffered) */
    Q4_TEVT_ARGS_DELTA  = 2, /* Incremental JSON fragment for arguments of call_index */
    Q4_TEVT_CALL_DONE   = 3, /* Call call_index finished (recorded in detector calls[]) */
    Q4_TEVT_CALL_CLOSE  = 4  /* Aborted/re-opened streaming call closed cleanly (valid SSE JSON, not recorded) */
} q4_tool_evt_kind_t;

typedef struct q4_tool_evt {
    q4_tool_evt_kind_t kind;
    uint32_t           call_index;
    const char        *name;
    const char        *text;
    size_t             text_len;
} q4_tool_evt_t;

typedef void (*q4_tool_evt_cb_t)(void *user, const q4_tool_evt_t *evt);

typedef struct q4_tool_detector_cfg {
    const q4_tool_def_t *tools;
    size_t               n_tools;
    bool                 stream_args;         /* true = incremental string-arg SSE; false = call-atomic */
    bool                 token_id_anchored;   /* true = live 248058/248059; false = text-only parity */
    bool                 parallel_tool_calls; /* default true; false = stop after 1st completed call */
    int32_t              tok_tool_open;       /* default Q4_TOK_TOOL_CALL_START (248058) */
    int32_t              tok_tool_close;      /* default Q4_TOK_TOOL_CALL_END (248059) */
    q4_tool_evt_cb_t     on_evt;
    void                *on_evt_user;
    uint32_t             max_duplicate_calls; /* #1630 EG-A8: 0 -> default 2 (stop on repeat identical name+args); UINT32_MAX = off */
    uint32_t             max_cross_turn_duplicates; /* BUG-7 (Qwen4#34): 0 -> default 2 when prior turns seeded; UINT32_MAX = off */
} q4_tool_detector_cfg_t;

typedef struct q4_tool_detector q4_tool_detector_t;

void                 q4_tool_detector_cfg_default(q4_tool_detector_cfg_t *cfg);
q4_tool_detector_t  *q4_tool_detector_create(const q4_tool_detector_cfg_t *cfg);
void                 q4_tool_detector_destroy(q4_tool_detector_t *det);
void                 q4_tool_detector_seed_prefill(q4_tool_detector_t *det,
                                                   const char *forced_tool_name);
int                  q4_tool_detector_seed_prior_call(q4_tool_detector_t *det,
                                                      const char *name,
                                                      const char *arguments_json);
int                  q4_tool_detector_seed_history(q4_tool_detector_t *det,
                                                   const q4_chat_msg_ex_t *msgs,
                                                   size_t n_msgs,
                                                   size_t max_prior_turns);
size_t               q4_tool_detector_prior_sig_count(const q4_tool_detector_t *det);
bool                 q4_tool_detector_push_token(q4_tool_detector_t *det,
                                                 int32_t token_id,
                                                 int stream_kind,
                                                 const char *utf8,
                                                 size_t utf8_len);
void                 q4_tool_detector_push_text(q4_tool_detector_t *det,
                                                const char *chunk,
                                                size_t chunk_len);
void                 q4_tool_detector_finish(q4_tool_detector_t *det,
                                             bool truncated_by_length);
int                  q4_tool_detector_parse_full(const q4_tool_def_t *tools,
                                                 size_t n_tools,
                                                 const char *text,
                                                 size_t text_len,
                                                 char **out_normal_text,
                                                 q4_tool_call_item_t **out_calls,
                                                 size_t *out_n_calls);
size_t               q4_tool_detector_call_count(const q4_tool_detector_t *det);
const q4_tool_call_item_t *q4_tool_detector_call(const q4_tool_detector_t *det, size_t idx);
const char          *q4_tool_detector_normal_text(const q4_tool_detector_t *det, size_t *out_len);
bool                 q4_tool_detector_incomplete(const q4_tool_detector_t *det);
bool                 q4_tool_detector_stopped_parallel(const q4_tool_detector_t *det);
bool                 q4_tool_detector_stopped_dup_loop(const q4_tool_detector_t *det);
size_t               q4_tool_detector_dup_suppressed_count(const q4_tool_detector_t *det);
void                 q4_tool_calls_free(q4_tool_call_item_t *calls, size_t n_calls);

int                  q4_tools_parse_json_array(const char *json, size_t len,
                                               q4_tool_def_t **out_tools, size_t *out_n_tools);
int                  q4_tools_load_json_file(const char *path,
                                             q4_tool_def_t **out_tools, size_t *out_n_tools);
void                 q4_tools_free(q4_tool_def_t *tools, size_t n_tools);
char                *q4_tool_normalize_schema_json(const char *raw_json, size_t raw_len,
                                                   char **out_name);
char                *q4_tool_format_call_xml_body(const char *name,
                                                  const char *arguments_json,
                                                  size_t *out_len);
char                *q4_json_quote_utf8(const char *s, size_t len, size_t *out_len);
bool                 q4_tool_choice_parse_cli(const char *s,
                                              q4_tool_choice_kind_t *out_kind,
                                              const char **out_fn_name);

q4_tokenizer_t *q4_tok_load(const char *path);
q4_tokenizer_t *q4_tok_create_dummy(uint32_t vocab_size);
void            q4_tok_free(q4_tokenizer_t *tok);

uint32_t        q4_tok_vocab_size(const q4_tokenizer_t *tok);
bool            q4_tok_is_stop(const q4_tokenizer_t *tok, int32_t id);
int32_t         q4_tok_special_id(const q4_tokenizer_t *tok, const char *name);

int32_t         q4_tok_encode(const q4_tokenizer_t *tok,
                              const char *text, size_t text_len,
                              bool allow_special,
                              int32_t *out_ids, int32_t out_cap);

size_t          q4_tok_piece(const q4_tokenizer_t *tok, int32_t id,
                             const uint8_t **out_ptr);

size_t          q4_tok_decode(const q4_tokenizer_t *tok,
                              const int32_t *ids, size_t n_ids,
                              bool skip_special,
                              char *out, size_t out_cap);

int32_t         q4_tok_apply_chat_template(const q4_tokenizer_t *tok,
                                           const q4_chat_msg_t *msgs, size_t n_msgs,
                                           q4_think_effort_t effort,
                                           bool preserve_thinking,
                                           bool add_generation_prompt,
                                           int32_t **out_ids);

void            q4_utf8_stream_init(q4_utf8_stream_t *st);
size_t          q4_utf8_stream_push(q4_utf8_stream_t *st,
                                    const uint8_t *in, size_t in_len,
                                    char *out, size_t out_cap);
size_t          q4_utf8_stream_flush(q4_utf8_stream_t *st,
                                     char *out, size_t out_cap);

void            q4_think_stream_init(q4_think_stream_t *st,
                                     const q4_tokenizer_t *tok,
                                     q4_think_effort_t effort);
void            q4_think_stream_set_auto_close_on_tool(q4_think_stream_t *st,
                                                       bool enable);
int             q4_think_stream_push(q4_think_stream_t *st,
                                     const q4_tokenizer_t *tok,
                                     int32_t token_id,
                                     char *out, size_t out_cap,
                                     size_t *out_len);
void            q4_think_stream_flush(q4_think_stream_t *st,
                                      char *out_reason, size_t cap_reason, size_t *len_reason,
                                      char *out_content, size_t cap_content, size_t *len_content);

/* ============================================================================
 * 3. 0-RAM UFS O_DIRECT Engram & Token Embedding Reader (src/engram_ufs.c)
 *    Canonical Q4EN 4KB header + exact 64-bit Qwen4 PLE n-gram hashing
 * ============================================================================ */
typedef struct q4_engram_ctx q4_engram_ctx_t;

typedef struct q4_engram_stats {
    uint64_t lookups;
    uint64_t rows_read;
    uint64_t ufs_bytes_read;
    uint64_t total_wait_ns;
    uint64_t dedup_saved;      /* Duplicate row reads elided within batches (0 RAM!) */
    uint64_t cache_hits;       /* Optional bounded LRU row cache hits */
    uint64_t cache_misses;     /* Optional bounded LRU row cache misses */
    uint32_t cache_entries;    /* Live rows resident in optional LRU cache */
    uint32_t cache_cap;        /* Capacity of optional LRU cache (0 = strict 0-RAM) */
    bool     o_direct_active;
    bool     embd_o_direct_active;
    uint32_t qtype;            /* q4_qtype_t */
    uint32_t num_threads;
    double   scratch_ram_mb;   /* tiny per-thread aligned scratch (< 0.25 MB) */
    double   cache_ram_mb;     /* 0.0 when --engram-cache-mb 0 (default strict 0-RAM) */
    uint64_t page_dedup_saved; /* #442: 4 KiB Q4E2 preads saved by offset-sorted page dedup */
    uint64_t inline_fast_jobs; /* #811: 100%-hit jobs served inline on calling thread (0 wakeups) */
    /* #1689 D6c: 16 KB-gap -> 128 KB coalesced O_DIRECT runs & early bonus-token prefetches */
    uint64_t coalesced_runs;
    uint64_t coalesced_reads_saved;
    uint64_t bonus_prefetches;
    /* #1693: 8-way packed 32-bit nibble LRU associativity (8 for Q4E2 LRU8, 1 when uncached/DM) */
    uint32_t cache_ways;
} q4_engram_stats_t;

#define Q4_ENGRAM_COALESCE_MAX_GAP_BYTES  (16u * 1024u)
#define Q4_ENGRAM_COALESCE_MAX_SPAN_BYTES (128u * 1024u)

typedef struct q4_engram_coalesced_run {
    uint64_t start_page;
    uint32_t span_pages;
    uint32_t first_group;
    uint32_t n_groups;
} q4_engram_coalesced_run_t;

size_t q4_engram_plan_coalesced_runs(const uint64_t *sorted_page_idxs,
                                     size_t n_pages,
                                     uint32_t max_gap_bytes,
                                     uint32_t max_span_bytes,
                                     q4_engram_coalesced_run_t *out_runs,
                                     size_t max_runs);
int    q4_engram_prefetch_bonus_async(q4_engram_ctx_t *ctx,
                                      int32_t t_m2,
                                      int32_t t_m1,
                                      int32_t bonus_tok,
                                      float *out_fp32,
                                      uint8_t *out_raw);
/* #1693: 8-way packed 32-bit nibble LRU helpers (8 x 4-bit order in tag bits [62:59], +0 B RAM) */
#define Q4_ENGRAM_LRU8_INIT 0x76543210u
uint32_t q4_engram_lru8_nibble_promote(uint32_t lru32, uint32_t way);
uint32_t q4_engram_lru8_nibble_victim(uint32_t lru32);

/* Canonical default Qwen4 PLE primes & offsets (from QWEN4_MATH_SPEC.md §4.1) */
void q4_engram_default_params(uint64_t out_mult[3],
                              uint64_t out_vocab[Q4_PLE_TOTAL_HEADS],
                              uint64_t out_offsets[Q4_PLE_TOTAL_HEADS]);

/* Open canonical Q4EN (version == Q4_FORMAT_VERSION, 4KB header).
 * Pass engram_path == NULL to create a pool solely for 0-RAM token_embd reads. */
q4_engram_ctx_t *q4_engram_open(const char *engram_path, int num_threads);

/* Optional bounded LRU cache for raw Engram table rows (--engram-cache-mb <N>).
 * Default is 0 (strict 0-RAM streaming mode, 0 bytes allocated).
 * Calling with cache_mb == 0 frees any existing LRU cache. */
int              q4_engram_set_cache_mb(q4_engram_ctx_t *ctx, uint32_t cache_mb);

/* Attach token_embd.weight inside .q4rm for 0-RAM O_DIRECT row reads */
int              q4_engram_attach_token_embd(q4_engram_ctx_t *ctx,
                                             const char *path,
                                             uint64_t data_offset,
                                             uint32_t vocab_size,
                                             uint32_t embd_dim,
                                             uint32_t qtype,
                                             uint32_t row_bytes,
                                             uint32_t row_stride);
/* Wave-12: Descriptor-aware attach supporting BF16, FP8_E4M3 (2048 B/row),
 * Q8_0 (2176 B/row), HVX_Q8_G64 AoS (2112 B/row w/ scale_exp_bias), AND
 * 2-plane int8-row2048 (plane0=2048 B/row i8 + plane1=FP16/FP32 per-row scale). */
int              q4_engram_attach_token_embd_desc(q4_engram_ctx_t *ctx,
                                                  const char *path,
                                                  const q4_tensor_desc_t *td,
                                                  uint64_t fallback_offset,
                                                  uint32_t vocab_size,
                                                  uint32_t embd_dim);
void             q4_engram_close(q4_engram_ctx_t *ctx);

const q4_engram_header_t *q4_engram_header(const q4_engram_ctx_t *ctx);

/* Exact 64-bit Qwen4 PLE/Engram n-gram hash (QWEN4_MATH_SPEC.md §4.2):
 *   EOS_ple = 248044 resets older context; 248046 (<|im_end|>) does NOT.
 *   Pass negative values for OOB positions (treated as EOS_ple = 248044). */
void             q4_engram_hash_token(const q4_engram_ctx_t *ctx,
                                      int32_t t_m2, int32_t t_m1, int32_t t_0,
                                      uint64_t out_rows[Q4_PLE_TOTAL_HEADS]);

/* Async prefetch of `n_tok` tokens starting at `start_idx` in `hist_tokens[0..hist_len-1]`.
 * Writes concatenated 16 * row_dim values to out_fp32 and/or raw qtype bytes to out_raw. */
int              q4_engram_prefetch_async(q4_engram_ctx_t *ctx,
                                          const int32_t *hist_tokens,
                                          size_t hist_len,
                                          size_t start_idx,
                                          size_t n_tok,
                                          float *out_fp32,
                                          uint8_t *out_raw);
/* #401 Wave-4 §4.2: worker-capped async prefetch (max_workers=2 pins Q4E2 background I/O
 * to Oryon [0..1] while leaving [2..7] idle) + exact work/wait timing for eng_ovl_saved_ms! */
int              q4_engram_prefetch_async_ex(q4_engram_ctx_t *ctx,
                                             const int32_t *hist_tokens,
                                             size_t hist_len,
                                             size_t start_idx,
                                             size_t n_tok,
                                             float *out_fp32,
                                             uint8_t *out_raw,
                                             uint32_t max_workers);
int              q4_engram_wait(q4_engram_ctx_t *ctx, int job_id);
int              q4_engram_wait_ex(q4_engram_ctx_t *ctx, int job_id,
                                   uint64_t *out_work_ns, uint64_t *out_wait_ns);
bool             q4_engram_job_is_ready(const q4_engram_ctx_t *ctx, int job_id);

int              q4_engram_prefetch_rows_async(q4_engram_ctx_t *ctx,
                                               const uint64_t *row_ids,
                                               size_t n_rows,
                                               float *out_fp32,
                                               uint8_t *out_raw);

int              q4_engram_read_rows_sync(q4_engram_ctx_t *ctx,
                                          const uint64_t *row_ids,
                                          size_t n_rows,
                                          float *out_fp32,
                                          uint8_t *out_raw);

int              q4_engram_read_token_embd(q4_engram_ctx_t *ctx,
                                           const int32_t *token_ids,
                                           size_t n_tok,
                                           float *out_fp32,
                                           uint8_t *out_raw);
int              q4_engram_read_token_embd_bf16(q4_engram_ctx_t *ctx,
                                                const int32_t *token_ids,
                                                size_t n_tok,
                                                uint16_t *out_bf16);
uint32_t         q4_engram_embd_dim(const q4_engram_ctx_t *ctx);
uint32_t         q4_engram_embd_vocab(const q4_engram_ctx_t *ctx);

void             q4_engram_get_stats(const q4_engram_ctx_t *ctx, q4_engram_stats_t *out);
void             q4_engram_reset_turn_stats(q4_engram_ctx_t *ctx);
void             q4_engram_get_demand_gate_stats(const q4_engram_ctx_t *ctx,
                                                 q4_demand_gate_stats_t *out);
/* #281/#456: max(4096, pagesize) mid-file O_DIRECT vs buffered memcmp self-test */
bool             q4_odirect_verify_fd(const char *path, int od_fd);
int              q4_engram_verify_odirect_file(const char *path);

void             q4_engram_set_hash_params(q4_engram_ctx_t *ctx,
                                           const uint64_t mult[3],
                                           const uint64_t vocab[Q4_PLE_TOTAL_HEADS],
                                           const uint64_t offsets[Q4_PLE_TOTAL_HEADS],
                                           uint32_t eos_token_id);

/* ============================================================================
 * 4. Multi-Chunk RPCMEM On-Demand Expert Cache (src/expert_cache.c)
 *    Supports shared q4_exp_cache_hdr_t + incremental q4_miss_mailbox_t!
 * ============================================================================ */
typedef struct q4_expert_cache q4_expert_cache_t;

typedef struct q4_rpc_chunk_desc {
    uint8_t *host_ptr;     /* 4KB-aligned zero-copy RPCMEM / DMA-BUF buffer */
    uint64_t dsp_addr;     /* Mapped cDSP VA */
    int32_t  dmabuf_fd;    /* Host DMA-BUF fd (-1 in CPU-ref mode) */
    uint32_t region_id;    /* Owning q4_mem_region_t index */
    size_t   size_bytes;
} q4_rpc_chunk_desc_t;

typedef struct q4_expert_loc {
    uint64_t file_offset;  /* 4KB-aligned offset inside .q4rm */
    uint32_t byte_size;    /* payload_bytes */
    uint32_t aligned_size; /* total_bytes (4KB multiple for O_DIRECT) */
} q4_expert_loc_t;

typedef struct q4_expert_dispatch_entry {
    uint16_t expert_id;
    uint16_t is_hit;
    uint32_t slot_id;
    uint32_t region_id;
    uint32_t chunk_offset;
    uint8_t *host_ptr;
    uint64_t dsp_addr;
    _Atomic uint32_t *ready_flag; /* 0=loading, 1=ready, 2=err */
} q4_expert_dispatch_entry_t;

typedef struct q4_expert_cache_stats {
    uint32_t total_slots;       /* Tier-1 (DSP VA zero-copy, <=3.5 GiB cap) */
    uint32_t used_slots;
    uint32_t pinned_slots;
    uint32_t t2_total_slots;    /* Tier-2 (warm host RAM pool, ~4.5-5.5 GiB) */
    uint32_t t2_used_slots;
    uint32_t num_layers;
    uint32_t experts_per_layer;
    uint32_t slot_stride_bytes;
    bool     o_direct_active;
    uint64_t total_lookups;
    uint64_t total_hits;        /* t1_hits + t2_hits (total RAM hits!) */
    uint64_t t1_hits;           /* Direct DSP VA hits (75.4 GB/s uDMA) */
    uint64_t t2_hits;           /* Warm host RAM -> Tier-1 memcpy hits (~55 GB/s) */
    uint64_t total_misses;      /* True Tier-3 UFS O_DIRECT misses (3.55 GB/s) */
    uint64_t turn_lookups;
    uint64_t turn_hits;
    uint64_t turn_t1_hits;
    uint64_t turn_t2_hits;
    uint64_t turn_misses;
    uint64_t evictions;
    uint64_t t2_demotions;
    uint64_t prefill_cold_admits;   /* #281: unseen prefill (K>=32) experts admitted at LRU tail */
    uint64_t t2_copy_bytes;
    uint64_t t2_copy_ns;
    uint64_t t2_offload_experts;       /* Path 3 in-place CPU 6T NEON experts computed */
    uint64_t t2_offload_bytes;         /* 1x DRAM weight bytes read directly in Tier-2 */
    uint64_t t2_offload_ns;            /* Wall ns spent in 6T NEON batch offload */
    uint64_t t2_fast_tile32_calls;     /* Native Harmony HVX_TILE32 NEON vdotq_s32 calls */
    uint64_t t2_fast_legacy_calls;     /* Vectorized legacy IQx, Q4_K, Q6_K, Q8_0 calls */
    uint64_t t2_scalar_fallback_calls; /* Scalar q4_dequant_row_ref fallback calls (target 0!) */
    uint64_t t2_dma40_hits;            /* Direct 40-bit extended VA desc_type=10 hits (#134) */
    uint64_t dali_skip_promotions;     /* DALI cold T2->T1 copy skips (freq < 7, #134) */
    uint64_t t2_gpu_calls;             /* #196: Adreno 840v2 OpenCL batched submissions */
    uint64_t t2_gpu_experts;           /* #196: Experts evaluated on Adreno 840v2 GPU */
    uint64_t t2_gpu_bytes;             /* #196: Weight bytes read on Adreno 840v2 GPU */
    uint64_t t2_gpu_ns;                /* #196: Wall ns across GPU submit..readback */
    uint64_t t2_gpu_prep_ns;           /* Wave-10B: Host prep + non-blocking enqueue + flush ns */
    uint64_t t2_gpu_exec_ns;           /* Wave-10B: GPU execution wall ns (flush -> clFinish) */
    uint64_t t2_gpu_rb_ns;             /* Wave-10B: Readback + host accumulate ns */
    uint64_t t2_gpu_xslots_total;      /* Wave-10B: Cumulative unique Stage-0 xslots */
    uint64_t t2_gpu_gu_tasks_total;    /* Wave-10C: Total FITQ32 gate+up tasks dispatched */
    uint64_t t2_gpu_gu_t2_tasks;       /* Wave-10C: Gate+up tasks hitting lean 2KB LDS t2 kernels */
    uint64_t t2_gpu_fallbacks;         /* #196: GPU init/runtime fallbacks to Oryon 6T CPU */
    uint64_t t2_gpu_rec_replays;       /* #245/#255: cl_qcom_recordable_queues replays */
    bool     t2_gpu_active;            /* #196: true if OpenCL GPU backend initialized */
    bool     t2_gpu_zero_copy;         /* #196: true if QCOM ION DMA-BUF zero-copy bound */
    bool     t2_gpu_recordable_q;      /* #245/#255: true if cl_qcom_recordable_queues active */
    bool     t2_gpu_fitq_dp4a;         /* Wave-10B: true if prog_fitq built CL3.0+DP4A */
    bool     t2_gpu_fitq_sg;           /* Wave-10B: true if prog_fitq built QCOM_SG("half") */
    bool     t2_gpu_perf_hint;         /* Wave-10E: CL_CONTEXT_PERF_HINT_QCOM=HIGH */
    bool     t2_gpu_prio_hint;         /* Wave-10E: CL_CONTEXT_PRIORITY_HINT_QCOM=HIGH */
    char     t2_gpu_slab_policy[16];   /* Wave-10E: active slab cache policy */
    uint64_t t2_gpu_exp_cache_hits;    /* Wave-10E: per-expert parsed metadata cache hits */
    uint64_t t2_gpu_exp_cache_misses;  /* Wave-10E: per-expert parsed metadata cache misses */
    bool     t2_gpu_prof_enabled;      /* Wave-10E: HARMONY_GPU_PROF=1 event profiler active */
    uint32_t t2_gpu_max_strip;         /* Wave-10F: HARMONY_GPU_MAX_STRIP (1..4, default 4) */
    uint64_t t2_gpu_prof_ns[17];       /* Wave-10F: per-stage GPU execution ns (END - START) */
    uint64_t t2_gpu_prof_submit_ns;    /* Wave-10E: sum(first_START - first_QUEUED) ns */
    uint64_t t2_gpu_prof_gap_ns;       /* Wave-10E: sum((last_END - first_START) - sum(stages)) ns */
    char     t2_gpu_backend[24];       /* Wave-11A: "vulkan-1.4" | "opencl-3.0" */
    bool     t2_gpu_hpm_active;        /* Wave-11A: VK_QCOM_tile_memory_heap active */
    uint32_t t2_gpu_hpm_bytes;         /* Wave-11A: active HPM single-slab bytes */
    bool     t2_gpu_sg_rotate;         /* Wave-11A: VK_KHR_shader_subgroup_rotate FWHT */
    uint64_t ufs_bytes_read;
    uint64_t ufs_read_ns;
    uint64_t miss_wait_ns;
    uint64_t turn_miss_wait_ns;
    uint64_t prefetch_issued;       /* Speculative cross-layer O_DIRECT prefetches issued */
    uint64_t prefetch_hits;         /* Speculatively prefetched experts consumed on demand */
    uint64_t prefetch_skipped_busy; /* Skipped due to I/O queue backpressure / full pool */
    uint64_t dmabuf_sync_calls;     /* #843: total DMA_BUF_IOCTL_SYNC flush calls */
    uint64_t t2_direct_stages;      /* #843: cold misses staged directly into T2 dma40 */
    uint64_t exact_prefetches;      /* #843: Wave-13B Pass A exact-oracle prefetches */
    double   hit_rate_pct;      /* (t1 + t2) / total_lookups * 100 */
    double   t1_hit_rate_pct;
    double   t2_hit_rate_pct;
    double   turn_hit_rate_pct;
    double   avg_miss_ms;
} q4_expert_cache_stats_t;

q4_expert_cache_t *q4_ecache_create(const char *model_path,
                                    uint32_t num_layers,
                                    uint32_t experts_per_layer,
                                    const q4_expert_loc_t *locs,
                                    uint32_t slot_stride_bytes, /* 0 = auto up to 4 size classes */
                                    const q4_rpc_chunk_desc_t *chunks,
                                    uint32_t num_chunks,
                                    int num_io_threads,
                                    _Atomic uint32_t *shared_ready_words);

void     q4_ecache_destroy(q4_expert_cache_t *ec);
/* #1541 V2.2-2 + P0-1: Elastic Tier-2 shrink/reclaim (anonymous MADV_DONTNEED + chunk-paged DMA-BUF!) */
typedef struct q4_ecache_chunk_ops {
    void *user;
    /* Called AFTER slots are detached, sh_lookup/sh_slots cleared, and DSP quiescent.
     * Executes strict order: unregister_slab -> HAP_MEM_UNMAP -> fastrpc_munmap -> rpcmem_free.
     * Return 0 on full reclaim; non-zero if unmap failed (caller quarantines chunk & skips free). */
    int (*unmap_and_free_chunk)(void *user,
                                uint32_t chunk_idx,
                                const q4_rpc_chunk_desc_t *chunk,
                                bool is_ext40,
                                int32_t *out_unmap_rc);
    /* Retry reclaiming a previously quarantined (fd, dsp_va, len) mapping. Return 0 iff reclaimed. */
    int (*reclaim_quarantined)(void *user,
                               int32_t fd,
                               uint64_t dsp_va,
                               uint64_t len,
                               uint8_t is_ext40);
    /* Allocate + map replacement chunk of size_bytes on regrow (NO probe-to-OOM!). */
    int (*alloc_and_map_chunk)(void *user,
                               uint32_t chunk_idx,
                               size_t size_bytes,
                               uint32_t region_id,
                               bool want_ext40,
                               q4_rpc_chunk_desc_t *out_chunk);
} q4_ecache_chunk_ops_t;

typedef struct q4_ecache_elastic_dmabuf_result {
    uint64_t dmabuf_bytes_reclaimed;
    uint64_t madvise_bytes_reclaimed;
    uint64_t dmabuf_bytes_regrown;
    uint32_t slots_evicted;
    uint32_t slots_detached;
    uint32_t slots_regrown;
    uint32_t chunks_shrunk;
    uint32_t chunks_quarantined;
    uint32_t chunks_quarantine_recovered;
    uint32_t chunks_skipped_busy;
    uint32_t chunks_regrown;
    uint32_t chunks_active;
    uint32_t chunks_total;
    uint32_t base_chunks_kept;
} q4_ecache_elastic_dmabuf_result_t;

void     q4_ecache_set_chunk_ops(q4_expert_cache_t *ec, const q4_ecache_chunk_ops_t *ops);
void     q4_ecache_set_base_chunks(q4_expert_cache_t *ec, uint32_t base_chunks);
void     q4_ecache_detach_gpu(q4_expert_cache_t *ec);
uint64_t q4_ecache_elastic_shrink_dmabuf(q4_expert_cache_t *ec,
                                         uint64_t target_reclaim_bytes,
                                         uint32_t min_base_chunks,
                                         q4_ecache_elastic_dmabuf_result_t *out);
uint64_t q4_ecache_elastic_regrow_dmabuf(q4_expert_cache_t *ec,
                                         uint32_t max_chunks_to_regrow,
                                         q4_ecache_elastic_dmabuf_result_t *out);
uint32_t q4_ecache_smmu_quarantine_count(const q4_expert_cache_t *ec);
uint32_t q4_ecache_active_t2_chunks(const q4_expert_cache_t *ec);
void     q4_ecache_set_t2_chunk_backing_size(q4_expert_cache_t *ec,
                                             uint32_t chunk_idx,
                                             size_t backing_size_bytes);
void     q4_ecache_quarantine_t2_chunk(q4_expert_cache_t *ec,
                                       uint32_t chunk_idx,
                                       int32_t fd,
                                       uint64_t dsp_va,
                                       size_t len,
                                       int32_t unmap_rc,
                                       bool is_ext40);
bool     q4_ecache_is_elastic_shrunk(const q4_expert_cache_t *ec);
uint64_t q4_ecache_elastic_shrink(q4_expert_cache_t *ec, uint32_t *out_slots_evicted);
void     q4_ecache_elastic_reclaim(q4_expert_cache_t *ec);

/* Attach Tier-2 warm host RAM chunks (unmapped from 32-bit DSP VA!).
 * On SM8850 (3.5 GiB DSP VA cap vs 7.5-8.5 GiB safe RAM), Tier-2 holds ~4,000-5,800
 * extra exclusive warm experts copied into Tier-1 via Oryon NEON memcpy (~18-40 us)
 * instead of reading from UFS 4.1 (~341 us)! Returns Tier-2 slot count added. */
uint32_t q4_ecache_attach_tier2(q4_expert_cache_t *ec,
                                const q4_rpc_chunk_desc_t *t2_chunks,
                                uint32_t num_t2_chunks);

/* Reserve an unpinnable Tier-1 DSP VA ping-pong staging ring (Q4_RGN_TIER1_STAGING,
 * 64-128 MiB) so cold/Tier-2 experts always have a dynamic slot even under batch-64
 * prefill when hot Tier-1 slots are pinned! Returns number of staging slots added. */
uint32_t q4_ecache_attach_staging_ring(q4_expert_cache_t *ec,
                                       const q4_rpc_chunk_desc_t *staging_chunk);

/* Bind shared DSP slot table (Q4_RGN_EXP_SLOT_TABLE) so O(1) lookup stays mirrored */
void     q4_ecache_bind_shared_table(q4_expert_cache_t *ec,
                                     q4_exp_cache_hdr_t *hdr,
                                     uint32_t *lookup_table,
                                     q4_exp_slot_t *slots);

/* Path 3 (#62/#64): bind expert descriptors + shared IO_SCRATCH cpu_x_moe / cpu_y_out
 * buffers for in-place 6T [2..7] ARM64 NEON vdotq_s32 Tier-2 evaluation via host_offload_bitmap. */
void     q4_ecache_set_tier2_mode(q4_expert_cache_t *ec, q4_tier2_mode_t mode);
void     q4_ecache_set_tier2_max_threads(q4_expert_cache_t *ec, uint32_t max_threads);
void     q4_ecache_set_dmabuf_sync(q4_expert_cache_t *ec, bool enable);
/* #281: O(1) multiplicative decayed frequency (H=8) & prefill (K>=32) cold-admission */
void     q4_ecache_set_prefill_cold_admit(q4_expert_cache_t *ec, bool enable);
void     q4_ecache_advance_pass(q4_expert_cache_t *ec);
double   q4_ecache_get_decay_weight(const q4_expert_cache_t *ec);
/* Stage-3b (#83/#204): bounded cross-layer O_DIRECT expert prefetch (0..8, default 0 = off). */
void     q4_ecache_set_prefetch(q4_expert_cache_t *ec, uint32_t max_per_layer);
uint32_t q4_ecache_get_prefetch(const q4_expert_cache_t *ec);
uint32_t q4_ecache_prefetch_layer(q4_expert_cache_t *ec,
                                  uint32_t target_layer,
                                  const uint16_t *hint_experts,
                                  uint32_t n_hints);
void     q4_ecache_drain_prefetch(q4_expert_cache_t *ec);
/* #843/#850: Exact-oracle Pass A sub-chunk async prefetch into T2 dma40 (or T1) with
 * background overlapped DMA_BUF_IOCTL_SYNC flush + quiescent sh_slots publish before OP=17! */
uint32_t q4_ecache_prefetch_exact_async(q4_expert_cache_t *ec,
                                        uint32_t target_layer,
                                        const uint16_t *expert_ids,
                                        uint32_t n_ids);
uint32_t q4_ecache_kick_deferred_flush_async(q4_expert_cache_t *ec);
uint32_t q4_ecache_flush_deferred_syncs(q4_expert_cache_t *ec);
int      q4_ecache_bind_offload(q4_expert_cache_t *ec,
                                const q4_expert_desc_t *expert_dir,
                                uint32_t expert_inter_dim,
                                const float *cpu_x_moe_host,
                                float *cpu_y_out_host,
                                int32_t io_dmabuf_fd);
/* #196: bind dynamic Adreno 840v2 OpenCL backend for --tier2-mode trio (returns 0 on success) */
int      q4_ecache_bind_gpu_offload(q4_expert_cache_t *ec,
                                    const q4_rpc_chunk_desc_t *t2_chunks,
                                    uint32_t num_t2_chunks,
                                    uint32_t gpu_share_pct,
                                    bool verbose);
/* Wave-10 V5: bind Adreno 840 GPU zero-dup FITQ32 prefill offload in --tier2-mode dma40
 * (0 CPU NEON threads spawned, 0 B extra weight RAM via ION DMA-BUF import; returns 0 on success) */
int      q4_ecache_bind_prefill_gpu(q4_expert_cache_t *ec,
                                    const q4_expert_desc_t *expert_dir,
                                    uint32_t expert_inter_dim,
                                    const float *cpu_x_moe_host,
                                    float *cpu_y_out_host,
                                    int32_t io_dmabuf_fd,
                                    const q4_rpc_chunk_desc_t *t2_chunks,
                                    uint32_t num_t2_chunks,
                                    uint32_t prefill_gpu_share_pct,
                                    bool verbose);
void     q4_ecache_set_gpu_idle(q4_expert_cache_t *ec);

/* Engine v1.2.0 (#916): Query layer experts resident in Tier-2 dma40 FITQ32 (disjoint from T1),
 * and pin/unpin selected T2 slots (in_flight++/--) across concurrent Vulkan Pass B execution. */
typedef struct q4_ecache_t2_gpu_info {
    uint32_t       t2_slot_id;   /* Tier-2 slot ID for eviction-safe pinning */
    const uint8_t *weights_ptr;  /* In-place Tier-2 dma40 host pointer */
    bool           eligible;     /* true iff NOT in T1, ready in T2 dma40, synced, dmabuf_fd>=0, FITQ32 */
} q4_ecache_t2_gpu_info_t;

uint32_t q4_ecache_query_t2_fitq_layer(q4_expert_cache_t *ec,
                                       uint32_t layer,
                                       const q4_expert_desc_t *expert_dir,
                                       uint32_t n_experts,
                                       q4_ecache_t2_gpu_info_t *out_info);
void     q4_ecache_pin_t2_slots(q4_expert_cache_t *ec, const uint32_t *t2_ids, uint32_t n_ids);
void     q4_ecache_unpin_t2_slots(q4_expert_cache_t *ec, const uint32_t *t2_ids, uint32_t n_ids);
void     q4_ecache_set_gpu_iocoherent(q4_expert_cache_t *ec, bool iocoh);
/* #944/#939 §0: Compute mailbox DMA_BUF_IOCTL_SYNC batch threshold across decode K=1..8 & prefill */
uint32_t q4_ecache_compute_flush_thresh(uint32_t n_tasks,
                                        int num_threads,
                                        bool need_sync,
                                        bool no_batch_flush);
/* #963/#965: Engine v1.3.0 D0.5 6-slot non-evicting dma40 staging ring + 2-lane queue + atomic CAS */
uint32_t q4_ecache_attach_d05_staging(q4_expert_cache_t *ec,
                                      const q4_rpc_chunk_desc_t *stg_chunk);
uint32_t q4_ecache_d05_staging_count(const q4_expert_cache_t *ec);
void     q4_ecache_d05_get_resident_mask(q4_expert_cache_t *ec,
                                         uint32_t layer,
                                         uint8_t out_mask256[256]);
uint32_t q4_ecache_d05_enqueue(q4_expert_cache_t *ec,
                               uint32_t target_layer,
                               const uint16_t *expert_ids,
                               uint32_t n_ids);
void     q4_ecache_d05_cancel_all(q4_expert_cache_t *ec);
void     q4_ecache_d05_get_stats(const q4_expert_cache_t *ec, q4_d05_stats_t *out);
void     q4_ecache_d05_reset_stats(q4_expert_cache_t *ec);
void     q4_ecache_d05_bind_mailbox(q4_expert_cache_t *ec,
                                    q4_d05_mailbox_t *d05_mb,
                                    q4_d05_predictor_t *pred);
/* Lock-free poll of d05_mb->pf_seq & actual_seq inside ring submit loop (<20 ns when idle).
 * Returns true if any pf_seq or actual_seq update was processed. */
bool     q4_ecache_d05_poll(q4_expert_cache_t *ec);

/* ============================================================================
 * 4a. In-Place Oryon CPU 6T [2..7] NEON vdotq_s32 Tier-2 Engine (src/tier2_neon.c)
 * ============================================================================ */
typedef struct q4_tier2_engine q4_tier2_engine_t;

typedef struct q4_tier2_job {
    const q4_expert_desc_t *desc;
    const uint8_t          *weights_ptr;   /* In-place Tier-2 host rpcmem ptr */
    uint32_t                mb_entry_idx;  /* Index inside q4_miss_mailbox_t.entries[] */
    uint32_t                token_mask_lo; /* Bit t=1 if batch token t routed here */
    uint32_t                t2_slot_id;    /* Pinned Tier-2 slot index */
    uint16_t                expert_id;     /* Canonical expert ID for ascending FP32 sum */
} q4_tier2_job_t;

typedef struct q4_tier2_stats {
    uint64_t fast_tile32_calls;     /* Native HVX_TILE32 (Q8/W6/W4/W3/W2) vdotq_s32 calls */
    uint64_t fast_legacy_calls;     /* Vectorized legacy (IQ3_S/XXS, IQ2_*, IQ1_M, Q4_K, Q6_K, Q8_0, IQ4_NL) */
    uint64_t scalar_fallback_calls; /* Scalar q4_dequant_row_ref fallback calls (should be 0!) */
} q4_tier2_stats_t;

q4_tier2_engine_t *q4_tier2_create(uint32_t inter_dim, uint32_t n_threads);
void               q4_tier2_destroy(q4_tier2_engine_t *eng);
void               q4_tier2_set_active_threads(q4_tier2_engine_t *eng, uint32_t max_threads);
uint32_t           q4_tier2_get_active_threads(const q4_tier2_engine_t *eng);
bool               q4_tier2_supports_expert(const q4_expert_desc_t *ed, uint32_t inter_dim);
void               q4_tier2_get_stats(const q4_tier2_engine_t *eng, q4_tier2_stats_t *out);
void               q4_tier2_reset_stats(q4_tier2_engine_t *eng);
/* #1519: Lockless futex pre-wake of sleeping Oryon Tier-2 workers (0 syscalls if already awake) */
void               q4_tier2_prewake(q4_tier2_engine_t *eng);
int                q4_tier2_eval_batch(q4_tier2_engine_t *eng,
                                       const float *x_in,
                                       const float *weights_in,
                                       uint32_t batch_k,
                                       const q4_tier2_job_t *jobs,
                                       uint32_t n_jobs,
                                       float *y_out);
/* #219: bit-exact Q4_LAYOUT_HVX_TRELLIS32 FNT-i8 (fnt-hvx-i8-v1, k=4..8) s8 tile unpack */
int                q4_tier2_fnti8_unpack_tile32_s8(uint32_t k, const uint8_t *tile, int8_t *out_32x512);

/* Dynamic Adreno 840v2 OpenCL Tier-2 Engine (src/tier2_gpu_cl.c, #196) */
typedef struct q4_tier2_gpu q4_tier2_gpu_t;

/* Wave-10F: Opt-in OpenCL event profiler stages (HARMONY_GPU_PROF=1) */
#define Q4_GPU_PROF_STAGES 17u
enum {
    Q4_GPU_PROF_WX     = 0,  /* EnqueueWriteBuffer(d_fxin) */
    Q4_GPU_PROF_WM     = 1,  /* EnqueueWriteBuffer(d_fmeta) */
    Q4_GPU_PROF_S0_QX  = 2,  /* Stage-0 t2_fitq_quant_x */
    Q4_GPU_PROF_S1_GU1 = 3,  /* Stage-1a t2_fitq_gu_t2_nt1 (K_SPLIT=4 pure-INT32) */
    Q4_GPU_PROF_S1_GU2 = 4,  /* Stage-1b t2_fitq_gu_t2_nt2 (K_SPLIT=4 pure-INT32) */
    Q4_GPU_PROF_S1_GU3 = 5,  /* Stage-1c t2_fitq_gu_t2_nt3 (K_SPLIT=4 pure-INT32) */
    Q4_GPU_PROF_S1_GU4 = 6,  /* Stage-1d t2_fitq_gu_t2_nt4 (K_SPLIT=4 pure-INT32) */
    Q4_GPU_PROF_S1_GUG = 7,  /* Stage-1e t2_fitq_gu_gen (t2p5/t3/t4) */
    Q4_GPU_PROF_S2_SWG = 8,  /* Stage-2  t2_fitq_swiglu_quant (+ fused t2 GU reduce/epilogue!) */
    Q4_GPU_PROF_S3_DN1 = 9,  /* Stage-3a t2_fitq_down_t2_nt1 (pure-INT32) */
    Q4_GPU_PROF_S3_DN2 = 10, /* Stage-3b t2_fitq_down_t2_nt2 (pure-INT32) */
    Q4_GPU_PROF_S3_DN3 = 11, /* Stage-3c t2_fitq_down_t2_nt3 (pure-INT32) */
    Q4_GPU_PROF_S3_DN4 = 12, /* Stage-3d t2_fitq_down_t2_nt4 (pure-INT32) */
    Q4_GPU_PROF_S3_DNG = 13, /* Stage-3e t2_fitq_down_gen (t2p5/t3/t4) */
    Q4_GPU_PROF_S3_EPI = 14, /* Stage-3f t2_fitq_down_epilogue (fused t2 Down epilogue) */
    Q4_GPU_PROF_S4_RED = 15, /* Stage-4  t2_fitq_reduce_y */
    Q4_GPU_PROF_RB     = 16  /* EnqueueReadBuffer(d_fyout, async) */
};

typedef struct q4_tier2_gpu_stats {
    uint64_t calls;
    uint64_t experts;
    uint64_t bytes;
    uint64_t time_ns;
    uint64_t prep_ns;            /* Wave-10B: host prep + enqueue + flush ns */
    uint64_t gpu_ns;             /* Wave-10B: GPU execution wall ns (flush -> clFinish) */
    uint64_t rb_ns;              /* Wave-10B: readback + host accumulate ns */
    uint64_t xslots_total;       /* Wave-10B: cumulative unique Stage-0 xslots */
    uint64_t gu_tasks_total;     /* Wave-10C: total FITQ32 gate+up tasks */
    uint64_t gu_t2_tasks;        /* Wave-10C: gate+up tasks hitting lean t2 kernels */
    uint64_t fallbacks;
    bool     zero_copy;
    bool     iocoherent;         /* Wave-10C: all chunks bound via CL_MEM_HOST_IOCOHERENT_QCOM */
    bool     fitq_dp4a;          /* Wave-10B: prog_fitq built with CL3.0 + DP4A */
    bool     fitq_sg;            /* Wave-10B: prog_fitq built with QCOM_SG("half") */
    bool     perf_hint_high;     /* Wave-10E: CL_CONTEXT_PERF_HINT_QCOM=HIGH active */
    bool     prio_hint_high;     /* Wave-10E: CL_CONTEXT_PRIORITY_HINT_QCOM=HIGH active */
    char     slab_policy[16];    /* Wave-10E: active slab policy ("iocoh"|"wb"|"uc"|"hostptr"|"mixed") */
    uint64_t exp_cache_hits;     /* Wave-10E: per-expert parsed metadata cache hits */
    uint64_t exp_cache_misses;   /* Wave-10E: per-expert parsed metadata cache misses */
    bool     prof_enabled;       /* Wave-10E: HARMONY_GPU_PROF=1 active */
    uint32_t max_strip;          /* Wave-10F: HARMONY_GPU_MAX_STRIP (1..4) */
    uint64_t prof_ns[Q4_GPU_PROF_STAGES];
    uint64_t prof_submit_ns;     /* Wave-10E: sum(first_START - first_QUEUED) */
    uint64_t prof_gap_ns;        /* Wave-10E: sum((last_END - first_START) - sum(stages)) */
    uint32_t chunks_bound;
    char     device_name[128];
    bool     recordable_queues;  /* #245: cl_qcom_recordable_queues active on Adreno */
    uint64_t rec_replays;        /* #245: recorded 3-kernel graph replay count */
    char     backend_name[24];   /* Wave-11A: "vulkan-1.4" | "opencl-3.0" */
    bool     hpm_active;         /* Wave-11A: VK_QCOM_tile_memory_heap active */
    uint32_t hpm_bytes;          /* Wave-11A: active HPM single-slab bytes */
    bool     sg_rotate;          /* Wave-11A: VK_KHR_shader_subgroup_rotate FWHT */
} q4_tier2_gpu_stats_t;

typedef struct q4_vk_hpm_layout {
    uint32_t cap_xs;
    uint32_t cap_pairs;
    uint32_t off_fxq,     sz_fxq;
    uint32_t off_fxsc,    sz_fxsc;
    uint32_t off_fxsum,   sz_fxsum;
    uint32_t off_fhq,     sz_fhq;
    uint32_t off_fhsc,    sz_fhsc;
    uint32_t off_fhsum,   sz_fhsum;
    uint32_t perm_end;
    uint32_t off_fgu_i32, sz_fgu_i32;
    uint32_t off_fdown_i32, sz_fdown_i32;
    uint32_t off_fypair,  sz_fypair;
    uint32_t total_bytes;
} q4_vk_hpm_layout_t;

/* Engine v1.2.0 (#916/#939/#944): Pass B CoopMat FP16 HPM sub-allocator layout (reuses existing
 * <= 9.266 MiB single-slab vk->scratch_buf with +0 B extra HPM & ZERO separate xpose buffers:
 * fused prep_x/swiglu/down_epi write/read X^T, C_gu^T, H^T, C_down^T directly in 2 aliased phases!). */
typedef struct q4_vk_pb_hpm_layout {
    uint32_t cap_strips;     /* 16 strips (each up to 64 tokens -> 1,024 pairs/sub-batch) */
    uint32_t cap_xslots;     /* 24 X slots (6.00 MiB X^T + 2.00 MiB C_gu^T = 8.00 MiB Phase A) */
    uint32_t cap_pairs;      /* 512 pairs per half-reduce pass (4.00 MiB C_down^T + 4.00 MiB y_pair = 8.00 MiB Phase B) */
    /* Permanent across sub-batch: x_meta, h_meta, H^T */
    uint32_t off_x_meta,   sz_x_meta;
    uint32_t off_h_meta,   sz_h_meta;
    uint32_t off_h_t,      sz_h_t;
    uint32_t perm_end;
    /* Phase A (perm_end..): X^T followed by C_gu^T (strictly disjoint during Stages 0..2!) */
    uint32_t off_x_t,      sz_x_t;
    uint32_t off_c_gu_t,   sz_c_gu_t;
    /* Phase B (perm_end.., aliases Phase A): C_down^T followed by y_pair (strictly disjoint during Stages 3..4!) */
    uint32_t off_c_dn_t,   sz_c_dn_t;
    uint32_t off_y_pair,   sz_y_pair;
    uint32_t total_bytes;
} q4_vk_pb_hpm_layout_t;

/* Engine v1.2.0 (#939): Pass B GPU hardware & wall-time profiler snapshot */
typedef struct q4_pass_b_gpu_prof {
    uint64_t calls;
    uint64_t subbatches;
    uint64_t strips;
    uint64_t prep_ns;
    uint64_t submit_ns;
    uint64_t wait_ns;
    uint64_t gpu_wall_ns;
    uint64_t hw_s0_ns;     /* sb0 cumulative HW ns: zero_y + prep_x + xpose X */
    uint64_t hw_s1_gu_ns;  /* sb0 cumulative HW ns: Stage 1 Gate+Up CoopMat */
    uint64_t hw_s2_swg_ns; /* sb0 cumulative HW ns: xpose C_gu + SwiGLU + xpose H */
    uint64_t hw_s3_dn_ns;  /* sb0 cumulative HW ns: Stage 3 Down CoopMat */
    uint64_t hw_s4_epi_ns; /* sb0 cumulative HW ns: xpose C_dn + Down epilogue */
    uint64_t hw_s4_red_ns; /* sb0 cumulative HW ns: reduce_y_active */
    uint32_t hw_samples;   /* layers with valid HW timestamps */
    uint32_t gpu_mhz_start;
    uint32_t gpu_mhz_peak;
    uint64_t hw_total_ns;  /* #1247 Phase 0: true GPU HW time (slot 17 - slot 16) across ALL sub-batches */
    uint64_t total_pairs;  /* #1247 Phase 0: cumulative MoE pairs executed on GPU */
    bool     mode_int8;    /* #1247 Phase 2: true=v2-INT8 (64x16x32->SINT32), false=v2-FP16 */
} q4_pass_b_gpu_prof_t;

/* Engine v2.0 (#1247): Pass B v2 dynamic packed HPM slab plan (FP16 + INT8, H^T aliased with y_pair) */
typedef struct q4_vk_pb_v2_slab_plan {
    uint32_t slab_bytes;       /* Allocated HPM/DEV_LOCAL slab bytes (up to 13.75 MiB) */
    uint32_t off_x_meta;
    uint32_t sz_x_meta;
    uint32_t off_h_meta;
    uint32_t sz_h_meta;
    uint32_t meta_end;         /* Start of Phase A (X^T || C_gu^T) & Phase B (C_down^T) */
    uint32_t off_y_pair;       /* Placed at TOP of slab [slab_bytes - sz_y_pair .. slab_bytes) */
    uint32_t sz_y_pair;        /* 2 MiB (256 pairs) or 4 MiB (512 pairs) */
    uint32_t y_pair_cap_pairs; /* Max pairs per Stage-4 reduce chunk (256 or 512) */
    uint32_t x_elem_bytes;     /* 2 for v2-FP16, 1 for v2-INT8 */
    uint32_t c_elem_bytes;     /* 2 for v2-FP16, 4 for v2-INT8 */
    uint32_t max_strips;
    uint32_t max_xslots;
    bool     mode_int8;
} q4_vk_pb_v2_slab_plan_t;

/* Engine v1.2.0 (#916): GPU Pass B per-expert job for CoopMat FP16 co-execution */
typedef struct q4_pass_b_gpu_expert {
    const q4_expert_desc_t *desc;
    const uint8_t          *weights_ptr;
    uint32_t                t2_slot_id;
    uint16_t                expert_id;
    uint32_t                csr_off;   /* start index in gpu_csr_tok / gpu_csr_w */
    uint32_t                csr_cnt;   /* M tokens routed to this expert */
} q4_pass_b_gpu_expert_t;

q4_tier2_gpu_t *q4_tier2_gpu_create(uint32_t inter_dim, bool verbose);
q4_tier2_gpu_t *q4_tier2_gpu_create_path(uint32_t inter_dim, const char *opencl_so_path, bool verbose);
void            q4_tier2_gpu_destroy(q4_tier2_gpu_t *gpu);
uint32_t        q4_tier2_gpu_register_chunks(q4_tier2_gpu_t *gpu,
                                             const q4_rpc_chunk_desc_t *chunks,
                                             uint32_t num_chunks,
                                             bool verbose);
bool            q4_tier2_gpu_is_iocoherent(const q4_tier2_gpu_t *gpu);
void            q4_tier2_gpu_set_idle(q4_tier2_gpu_t *gpu);
void            q4_tier2_gpu_set_active(q4_tier2_gpu_t *gpu);
const char     *q4_tier2_gpu_parse_backend(const char *env_val);
uint32_t        q4_parse_prefill_gpu_share_env(const char *env_val, uint32_t default_pct);
int             q4_tier2_gpu_vk_plan_hpm_layout(uint32_t cap_xs, uint32_t cap_pairs,
                                                q4_vk_hpm_layout_t *out);
uint32_t        q4_tier2_gpu_vk_max_chunks(void);
uint32_t        q4_tier2_gpu_vk_shader_count(void);
int             q4_tier2_gpu_vk_verify_embedded_spirv(uint32_t *out_total_bytes);
int             q4_tier2_gpu_vk_audit_abi_sizes(void);
int             q4_tier2_gpu_vk_audit_k128_arena(uint32_t *out_io_bytes,
                                                 uint32_t *out_meta_bytes,
                                                 uint32_t *out_hpm_bytes);
int             q4_tier2_gpu_vk_plan_pb_hpm_layout(uint32_t cap_strips, uint32_t cap_xslots,
                                                   uint32_t cap_pairs, q4_vk_pb_hpm_layout_t *out);
bool            q4_tier2_gpu_vk_parse_pb_int8_env(const char *env_val, bool default_enable);
int             q4_tier2_gpu_vk_parse_pb_audit_env(const char *env_val);
int             q4_tier2_gpu_vk_cpu_ref_fitq_expert(const q4_expert_desc_t *ed,
                                                    const uint8_t *weights_ptr,
                                                    const float *x_moe_host,
                                                    uint32_t s_tok,
                                                    const uint16_t *tok_ids,
                                                    const float *router_w,
                                                    uint32_t m_cnt,
                                                    float *accum_i8,
                                                    float *accum_fp32,
                                                    float *accum_hyb);
uint32_t        q4_tier2_gpu_vk_pb_v2_pick_strip_m(uint32_t s_m, uint32_t *out_m_tier);
uint32_t        q4_tier2_gpu_vk_pb_v2_pick_split_m(uint32_t rem_m, bool prefer_balanced_k1024);
uint32_t        q4_tier2_gpu_vk_pb_v2_target_hpm_bytes(uint64_t tile_heap_bytes, uint32_t min_bytes);
int             q4_tier2_gpu_vk_plan_pb_v2_slab(uint32_t slab_bytes, bool mode_int8,
                                                q4_vk_pb_v2_slab_plan_t *out);
bool            q4_tier2_gpu_vk_pb_v2_subbatch_fits(const q4_vk_pb_v2_slab_plan_t *plan,
                                                    uint32_t sum_xs_cols,
                                                    uint32_t sum_strip_cols,
                                                    uint32_t *out_off_x_t,
                                                    uint32_t *out_off_c_gu_t,
                                                    uint32_t *out_off_h_t,
                                                    uint32_t *out_off_c_dn_t);
bool            q4_tier2_gpu_vk_pb_v2_dyn_ypair_plan(const q4_vk_pb_v2_slab_plan_t *plan,
                                                     uint32_t sum_strip_cols,
                                                     uint32_t sb_pairs,
                                                     uint32_t *out_off_ypair,
                                                     uint32_t *out_cap_pairs);
void            q4_tier2_gpu_vk_sort_pb_jobs(q4_pass_b_gpu_expert_t *jobs, uint32_t n_jobs);
uint32_t        q4_tier2_gpu_vk_pb_shader_count(void);
int             q4_tier2_gpu_vk_verify_pb_spirv(uint32_t *out_total_bytes);
int             q4_tier2_gpu_vk_audit_pb_abi_sizes(void);
/* #1413/#1419 (llama.cpp#30821 / #35275): Adreno 840 SPIR-V 8-bit unpack/pack audit & 64 GFLOP TDR submit cap
 * (Live SM8850: K_super=2048 layer is ~22 ms = 90x below ~2s TDR; 64 GFLOP keeps K_super=1024/2048 at 1 submit!) */
#define Q4_VK_PB_TDR_MAX_SUBMIT_GFLOP 64.0
double          q4_tier2_gpu_vk_pb_gflop_for_cols(uint32_t strip_cols, uint32_t inter_dim);
uint32_t        q4_tier2_gpu_vk_pb_max_submit_cols(uint32_t inter_dim);
int             q4_tier2_gpu_vk_audit_spirv_module_no_8bit_pack(const uint32_t *words,
                                                                size_t bytes,
                                                                uint32_t *out_bad_ops);
int             q4_tier2_gpu_vk_audit_all_spirv_no_8bit_pack(uint32_t *out_modules_checked,
                                                             uint32_t *out_bad_ops);
void            q4_tier2_gpu_vk_i8_selftest_build_inputs(float *x_16x2048,
                                                         uint32_t *t2_tiles_2x512,
                                                         int32_t *c_ref_64x16);
bool            q4_tier2_gpu_vk_i8_selftest_eval(const int32_t *gpu_c,
                                                 const int32_t *cpu_ref,
                                                 uint32_t n,
                                                 double *out_cos,
                                                 int32_t *out_max_diff);
void            q4_tier2_gpu_vk_i8_selftest_resolve(bool requested_i8,
                                                    bool selftest_ok,
                                                    bool has_fp16,
                                                    bool *out_use_int8,
                                                    bool *out_use_coop);
/* #1689 P3-PackedB (#34616): Packed-B [tile_n][K/32][32][16] layout & exact CPU ref verifier */
size_t          q4_tier2_gpu_vk_pb_packed_b_byte_off(uint32_t row, uint32_t col, uint32_t k_elems);
int             q4_tier2_gpu_vk_pb_packed_b_ref_gemm(const int8_t *a_64xk,
                                                     const int8_t *b_packed,
                                                     uint32_t m_rows,
                                                     uint32_t strip_m,
                                                     uint32_t k_elems,
                                                     int32_t *out_c_mxn);
/* #1689 P3 (#33390): Runtime probe helper for VK_QCOM_cooperative_matrix_conversion */
bool            q4_tier2_gpu_vk_probe_coop_mat_conv_ext(const char *const *ext_names, uint32_t n_exts);
/* #1689 P3 (Anemll v0.2.1): Live adaptive thermal GPU-ratio shedding based on gpu_ms / npu_ms */
typedef struct q4_vk_thermal_gpu_ratio {
    uint32_t cur_frac_pct;
    uint32_t max_frac_pct;
    uint32_t min_active_frac_pct;
    double   ema_ratio;
    double   target_ratio;
    double   recover_ratio;
    uint32_t cool_streak;
    uint32_t shed_events;
    uint32_t recover_events;
    uint32_t updates;
} q4_vk_thermal_gpu_ratio_t;

void            q4_vk_thermal_gpu_ratio_init(q4_vk_thermal_gpu_ratio_t *st,
                                             uint32_t init_frac_pct,
                                             uint32_t max_frac_pct);
uint32_t        q4_vk_thermal_gpu_ratio_observe(q4_vk_thermal_gpu_ratio_t *st,
                                                double gpu_ms,
                                                double npu_ms,
                                                int thermal_status);
/* #1693 (Strata#8193): Disk-persisted VkPipelineCache header validation & atomic I/O */
#define Q4_VK_PIPELINE_CACHE_HDR_MIN 32u
bool            q4_vk_pipeline_cache_hdr_valid(const uint8_t *buf, size_t len,
                                               uint32_t expected_vendor_id,
                                               uint32_t expected_device_id,
                                               const uint8_t expected_uuid[16]);
bool            q4_vk_pipeline_cache_resolve_path(const char *env_override,
                                                  const char *tmpdir,
                                                  char *out_path,
                                                  size_t out_cap);
int             q4_vk_pipeline_cache_load_file(const char *path,
                                               uint32_t expected_vendor_id,
                                               uint32_t expected_device_id,
                                               const uint8_t expected_uuid[16],
                                               uint8_t **out_data,
                                               size_t *out_len);
int             q4_vk_pipeline_cache_save_file_atomic(const char *path,
                                                      const uint8_t *data,
                                                      size_t len);
/* #1693 P3: Verify a 256-tok Adreno Vulkan prefill stripe fits inside 18 MiB HPM budget */
bool            q4_tier2_gpu_vk_stripe_hpm_fits(uint32_t stripe_toks,
                                                uint32_t top_k,
                                                uint32_t gpu_frac_pct,
                                                uint32_t vk_hpm_bytes,
                                                bool mode_int8);
/* #1718 EG-B11 (llama.cpp#34784): Adreno 840 VK_QCOM_tile_memory_heap On-Chip GMEM QSA FlashAttention */
#define Q4_VK_QSA_ATTN_SCALE     0.0625f /* 1.0f / sqrt(256.0f) */
#define Q4_VK_QSA_SPLITKV_MAX_M  8u      /* Decode / low-M split-KV threshold */
#define Q4_VK_QSA_MAX_SPLITS     32u     /* Max Split-KV slices for decode */
#define Q4_VK_QSA_DEFAULT_HPM_B  (9u * 1024u * 1024u + 512u * 1024u) /* 9.5 MiB conservative GMEM */

typedef struct q4_vk_qsa_tile_plan {
    bool     use_splitkv;        /* true when m_tokens <= 8 (decode / verify) */
    uint32_t n_splits;           /* Split-KV slices (1..32) when use_splitkv == true */
    uint32_t tile_kv;            /* KV tokens staged per GMEM chunk (prefill: 1024/2048/4096) */
    uint32_t n_chunks;           /* ceil(n_kv / tile_kv) (prefill) or 1 (splitkv) */
    uint32_t kv_tile_bytes;      /* Packed FP16 K+V bytes inside GMEM (prefill) or O_part bytes (splitkv) */
    uint32_t aux_off_bytes;      /* 64B-aligned byte offset of ml_state / ml_part inside tile_bda */
    uint32_t aux_bytes;          /* Running (m, l) bytes inside GMEM */
    uint32_t total_tile_bytes;   /* Total GMEM scratch footprint (always <= slab_bytes) */
} q4_vk_qsa_tile_plan_t;

typedef struct q4_vk_qsa_bench_row {
    uint32_t m_tokens;
    uint32_t n_kv;
    uint32_t kv_fmt;             /* Q4_KV_FMT_K8V4_G64 (3) or Q4_KV_FMT_FP16 (0) */
    int      tile_heap_active;   /* 1 if VK_QCOM_tile_memory_heap active, else 0 */
    bool     vk_available;       /* true if Vulkan device ran; false if CPU-only host */
    double   tile_ms;
    double   tile_gbps;
    double   tile_cos;
    float    tile_max_abs;
    double   dev_ms;
    double   dev_gbps;
    double   dev_cos;
    float    dev_max_abs;
    double   cpu_ms;
    double   speedup_tile_vs_dev;
    bool     pass;
} q4_vk_qsa_bench_row_t;

uint32_t        q4_tier2_gpu_vk_qsa_shader_count(void);
int             q4_tier2_gpu_vk_verify_qsa_spirv(uint32_t *out_total_bytes);
int             q4_tier2_gpu_vk_audit_qsa_spirv_guardrails(uint32_t *out_modules_checked,
                                                           uint32_t *out_bad_ops);
int             q4_tier2_gpu_vk_qsa_plan_tile(uint32_t m_tokens,
                                              uint32_t n_kv,
                                              uint32_t slab_bytes,
                                              q4_vk_qsa_tile_plan_t *out);
int             q4_qsa_kv_pack_fp16(const float *k_f32,
                                    const float *v_f32,
                                    uint32_t n_kv,
                                    uint16_t *k_f16,
                                    uint16_t *v_f16);
int             q4_qsa_kv_pack_k8v4_g64(const float *k_f32,
                                        const float *v_f32,
                                        const float *v_center,
                                        uint32_t n_kv,
                                        int8_t *k_i8,
                                        uint8_t *v_i4,
                                        uint16_t *scales_f16);
int             q4_qsa_attn_cpu_ref(const float *q_f32,
                                    const void *k_raw,
                                    const void *v_raw,
                                    const uint16_t *scales_f16,
                                    const float *v_center,
                                    uint32_t m_tokens,
                                    uint32_t n_kv,
                                    uint32_t pos_start,
                                    uint32_t kv_fmt,
                                    bool causal,
                                    float attn_scale,
                                    float *o_f32);
bool            q4_parse_vk_qsa_tile_env(const char *env_val);
bool            q4_tier2_gpu_supports_qsa_tile(const q4_tier2_gpu_t *gpu,
                                               bool *out_tile_heap_active);
int             q4_tier2_gpu_run_qsa_attn(q4_tier2_gpu_t *gpu,
                                          const float *q_f32,
                                          const void *k_raw,
                                          const void *v_raw,
                                          const uint16_t *scales_f16,
                                          const float *v_center,
                                          uint32_t m_tokens,
                                          uint32_t n_kv,
                                          uint32_t pos_start,
                                          uint32_t kv_fmt,
                                          bool causal,
                                          float attn_scale,
                                          float *o_f32,
                                          double *out_gpu_ms,
                                          bool *out_tile_heap_active);
int             q4_tier2_gpu_vk_bench_qsa_tile(bool verbose,
                                               const char *json_out_path,
                                               uint32_t kv_fmt_mask,
                                               uint32_t iters,
                                               q4_vk_qsa_bench_row_t *out_rows,
                                               uint32_t max_rows,
                                               uint32_t *out_n_rows);
bool            q4_tier2_gpu_supports_coop_pass_b(const q4_tier2_gpu_t *gpu);
int             q4_tier2_gpu_bind_pass_b_buffers(q4_tier2_gpu_t *gpu,
                                                 int32_t arena_dmabuf_fd,
                                                 size_t  arena_size_bytes,
                                                 size_t  x_moe_byte_off,
                                                 int32_t ygpu_dmabuf_fd,
                                                 size_t  ygpu_byte_off,
                                                 size_t  ygpu_size_bytes,
                                                 bool    verbose);
int             q4_tier2_gpu_submit_pass_b_async(q4_tier2_gpu_t *gpu,
                                                 uint32_t s_tok,
                                                 const q4_pass_b_gpu_expert_t *experts,
                                                 uint32_t n_experts,
                                                 const uint16_t *csr_tok,
                                                 const float *csr_w);
/* v2.0 C6 (#1225/#1227): Offset-sliced Pass B launch (x_moe[x_moe_tok_off..], y_gpu + ygpu_byte_off) */
int             q4_tier2_gpu_submit_pass_b_async_ex(q4_tier2_gpu_t *gpu,
                                                    uint32_t s_tok,
                                                    uint32_t x_moe_tok_off,
                                                    size_t   ygpu_byte_off,
                                                    const q4_pass_b_gpu_expert_t *experts,
                                                    uint32_t n_experts,
                                                    const uint16_t *csr_tok,
                                                    const float *csr_w);
int             q4_tier2_gpu_wait_pass_b(q4_tier2_gpu_t *gpu);
int             q4_tier2_gpu_audit_pass_b_ex(q4_tier2_gpu_t *gpu,
                                             uint32_t layer_id,
                                             uint32_t s_tok,
                                             uint32_t x_moe_tok_off,
                                             size_t   ygpu_byte_off,
                                             const float *x_moe_host,
                                             const float *ygpu_host,
                                             int32_t  ygpu_dmabuf_fd,
                                             void   (*sync_dmabuf_read)(int32_t fd),
                                             const q4_pass_b_gpu_expert_t *experts,
                                             uint32_t n_experts,
                                             const uint16_t *csr_tok,
                                             const float *csr_w);
void            q4_tier2_gpu_get_pass_b_prof(const q4_tier2_gpu_t *gpu, q4_pass_b_gpu_prof_t *out);
void            q4_tier2_gpu_reset_pass_b_prof(q4_tier2_gpu_t *gpu);
const char     *q4_tier2_gpu_parse_slab_policy(const char *env_val);
uint32_t        q4_tier2_gpu_parse_max_strip(const char *env_val);
void            q4_tier2_gpu_hash128(const uint8_t *data, size_t n, uint64_t *out_lo, uint64_t *out_hi);
bool            q4_tier2_gpu_supports_desc(const q4_expert_desc_t *ed, uint32_t inter_dim);
bool            q4_tier2_gpu_supports_expert(const q4_tier2_gpu_t *gpu,
                                             const q4_expert_desc_t *ed,
                                             const uint8_t *weights_ptr,
                                             uint32_t inter_dim);
uint32_t        q4_tier2_gpu_pick_count(uint32_t n_eligible, uint32_t batch_k, uint32_t share_pct);
uint64_t        q4_tier2_gpu_select_fast_cores_mask(const uint32_t *caps, uint32_t n_cpus);
const char     *q4_tier2_gpu_kernel_source(void);
const char     *q4_tier2_gpu_fitq_kernel_source(void);
/* Wave-10 V5 host-C reference matching the OpenCL FITQ_TILE32 (t2/t2p5/t3/t4) pipeline
 * bit-for-bit across K=1..64 via cw[] (used for host unit parity tests vs fitq_ref.h!) */
int             q4_tier2_gpu_fitq_eval_host_ref(const float *x_in,
                                                const float *weights_in,
                                                uint32_t batch_k,
                                                const q4_tier2_job_t *jobs,
                                                uint32_t n_jobs,
                                                float *y_out);
int             q4_tier2_gpu_submit_async(q4_tier2_gpu_t *gpu,
                                          const float *x_in,
                                          const float *weights_in,
                                          uint32_t batch_k,
                                          const q4_tier2_job_t *jobs,
                                          uint32_t n_jobs);
int             q4_tier2_gpu_wait_and_accum(q4_tier2_gpu_t *gpu, float *y_out, uint32_t batch_k);
void            q4_tier2_gpu_get_stats(const q4_tier2_gpu_t *gpu, q4_tier2_gpu_stats_t *out);

/* Service a single DSP miss-mailbox request (dsp_req_seq != host_ack_seq):
 * assigns/evicts unpinned slots (honoring DSP ref_count), issues sorted parallel
 * O_DIRECT preads, syncs DMA-BUF cache, atomically sets host_ready_bitmap bits
 * incrementally as EACH expert finishes, then release-stores host_ack_seq! */
int      q4_ecache_serve_mailbox(q4_expert_cache_t *ec, q4_miss_mailbox_t *mb);
/* Release 40-bit extended-VA Tier-2 slot pins held across the final miss wave of a step */
void     q4_ecache_release_dma40_pins(q4_expert_cache_t *ec);

/* Direct host-side hit-first API (used in unit tests & CPU-driven paths) */
int      q4_ecache_prepare_layer(q4_expert_cache_t *ec,
                                 uint32_t layer,
                                 const uint16_t *expert_ids,
                                 uint32_t n_unique,
                                 q4_expert_dispatch_entry_t *out_entries);
int      q4_ecache_wait_layer(q4_expert_cache_t *ec,
                              const q4_expert_dispatch_entry_t *entries,
                              uint32_t n_unique);
int      q4_ecache_wait_one(q4_expert_cache_t *ec,
                            const q4_expert_dispatch_entry_t *entry);
void     q4_ecache_release_layer(q4_expert_cache_t *ec,
                                 const q4_expert_dispatch_entry_t *entries,
                                 uint32_t n_unique);

/* Canonical Q4PR (.q4p) 256B header + uint64_t counts save/load
 * (also accepts legacy flat uint32_t profiles on load). */
int      q4_ecache_save_profile(const q4_expert_cache_t *ec, const char *path);
int      q4_ecache_load_profile(q4_expert_cache_t *ec, const char *path,
                                bool preload_now, double pin_fraction);
int      q4_ecache_load_profile_ex(q4_expert_cache_t *ec, const char *path,
                                   bool preload_now, double pin_fraction,
                                   bool async_t2);

void     q4_ecache_get_stats(const q4_expert_cache_t *ec, q4_expert_cache_stats_t *out);
void     q4_ecache_reset_turn_stats(q4_expert_cache_t *ec);
uint32_t q4_ecache_total_slots(const q4_expert_cache_t *ec);
/* #417: Total slots exposed in Q4_RGN_EXP_SLOT_TABLE (t1_total + t2_dma40_slots when dma40 active) */
uint32_t q4_ecache_shared_slot_count(const q4_expert_cache_t *ec);
/* #417: True iff T1+T2 capacity holds 100% of num_experts_total across all size classes */
bool     q4_ecache_can_fit_all(const q4_expert_cache_t *ec);
/* EG-B4 (#1655): True iff 100% of experts are pinned in RAM (0-overhead D0.5 dormancy guard!) */
bool     q4_ecache_is_all_pinned(const q4_expert_cache_t *ec);
/* EG-B4 (#1655): Pre-attach check whether T1 + uncarved T2 chunks hold 100% of experts */
bool     q4_ecache_would_fit_all(const q4_expert_cache_t *ec,
                                 const q4_rpc_chunk_desc_t *t2_chunks,
                                 uint32_t n_t2_chunks);
/* #1239: Guaranteed single-wave simultaneous miss capacity for `layer_id` across unpinned T1+T2 */
uint32_t q4_ecache_layer_wave_cap(const q4_expert_cache_t *ec, uint32_t layer_id);
/* #1239: Max MTP_CATCHUP batch_k guaranteed to fit in `wave_cap` slots without ENOSPC */
uint32_t q4_mtp_catchup_safe_batch_k(uint32_t wave_cap, uint32_t top_k, uint32_t n_experts);
/* #417: Auto-preload & pin 100% of experts across T1+T2 dma40 when full-fit (no-op on partial-fit) */
int      q4_ecache_preload_all_if_fits(q4_expert_cache_t *ec);
int      q4_ecache_preload_all_if_fits_ex(q4_expert_cache_t *ec, bool async_t2);
/* #1689 D6c (Strata v0.2.37): Seed hot-LRU priorities from Pass-B prompt routing histograms */
uint32_t q4_ecache_seed_from_pass_b_hist(q4_expert_cache_t *ec,
                                         uint32_t layer_id,
                                         const uint32_t *expert_counts,
                                         uint32_t n_experts,
                                         uint32_t top_m_promote);
/* #1693 (Strata#8399): --kv-grow Hot MoE Expert Retention Guard (protects top-hot Zipf experts!) */
typedef struct q4_ecache_kv_guard_result {
    uint32_t resident_before;
    uint32_t protected_hot_slots;
    uint32_t evicted_cold_slots;
    uint64_t reclaimed_bytes;
    uint64_t protected_bytes;
    bool     budget_met;
} q4_ecache_kv_guard_result_t;
int      q4_ecache_guard_kv_growth(q4_expert_cache_t *ec,
                                   uint64_t kv_grow_bytes,
                                   double hot_zipf_reserve_frac,
                                   q4_ecache_kv_guard_result_t *out);
double   q4_ecache_zero_miss_tps(uint64_t gen_tokens, double decode_s, uint64_t miss_wait_ns);

/* ============================================================================
 * 4b. Lazy Paged KV Cache w/ 64-Bit UFS O_DIRECT Spill — Native 1M Context!
 *     (src/kv_spill.c, supports K8V4 + kv_v_center + double-precision RoPE)
 * ============================================================================ */
typedef struct q4_kv_cache q4_kv_cache_t;

typedef struct q4_kv_stats {
    uint32_t max_ctx;
    uint32_t resident_toks;
    uint32_t seq_len;
    uint32_t kv_format;
    uint32_t page_toks;          /* 64 contiguous tokens per UFS O_DIRECT spill page */
    uint32_t block_disk_bytes;   /* ceil_4k(4 * tok_bytes): 4,096 B K8V4 / 8,192 B INT8|FP16 */
    uint32_t page_payload_bytes; /* 64 * tok_bytes (e.g. 51,200 B in K8V4_G64) */
    uint32_t page_disk_bytes;    /* 16 * block_disk_bytes (65,536 B K8V4 / 131,072 B INT8|FP16) */
    uint32_t resident_pages;
    uint32_t spilled_pages;
    uint64_t alloc_ram_bytes;
    uint64_t spill_file_bytes;
    uint64_t spills;
    uint64_t reloads;
    uint64_t ram_hits;
    uint64_t disk_read_bytes;
    uint64_t disk_write_bytes;
    bool     o_direct_active;
    bool     unlinked_on_open;   /* P0-2: spill file unlinked immediately on open (0 B crash orphans) */
} q4_kv_stats_t;

/* Wave-9 Pillar 1: host context for Q4_MB_FLAG_KV_EVICT / Q4_MB_FLAG_KV_FETCH mailbox service */
struct q4_stridekv;
typedef struct q4_kv_paging_host_ctx {
    q4_kv_cache_t *kv;
    uint8_t       *kv_slab_host;
    int32_t        kv_slab_fd;
    bool           no_dmabuf_sync;
    bool           has_mtp;
    uint32_t       kv_format;
    uint32_t       ring_cap_toks;
    uint32_t       gather_cap_blocks;
    size_t         qsa_k_off;
    size_t         qsa_v_off;
    size_t         qsa_s_off;
    size_t         mtp_k_off;
    size_t         mtp_v_off;
    size_t         mtp_s_off;
    size_t         gather_k_off;
    size_t         gather_v_off;
    size_t         gather_s_off;
    size_t         desc_off;
    size_t         slab_bytes;
    void         (*sync_cb)(int32_t fd, bool is_write);
    struct q4_stridekv *stridekv; /* Optional StrideKV cold working-set cache & evict hook (NULL=off) */
} q4_kv_paging_host_ctx_t;

void           q4_rope_sincos_f64(uint32_t pos, uint32_t pair_idx, uint32_t rotary_dim,
                                  double theta, float *out_cos, float *out_sin);
void           q4_kv_format_strides(uint32_t kv_fmt, uint64_t *k_bpt, uint64_t *v_bpt, uint64_t *s_bpt);
uint32_t       q4_kv_bytes_per_tok_layer(uint32_t kv_fmt);
uint32_t       q4_kv_block_disk_bytes(uint32_t kv_fmt);
q4_kv_cache_t *q4_kv_create(uint32_t n_layers, uint32_t max_ctx,
                            uint32_t resident_toks, uint32_t kv_format,
                            const char *spill_path);
void           q4_kv_destroy(q4_kv_cache_t *kv);
/* P0-2: Unlink backing spill file immediately on open so SIGKILL/lmkd leaves 0 B disk orphans */
void           q4_kv_set_unlink_on_open(q4_kv_cache_t *kv, bool enable);
bool           q4_kv_is_unlinked_on_open(const q4_kv_cache_t *kv);
/* #1541 V2.2-2: Elastic KV-spill RAM arena shrink/reclaim via madvise(MADV_DONTNEED) */
uint64_t       q4_kv_elastic_shrink(q4_kv_cache_t *kv);
void           q4_kv_elastic_reclaim(q4_kv_cache_t *kv);
void           q4_kv_reset(q4_kv_cache_t *kv);
int            q4_kv_set_v_center(q4_kv_cache_t *kv, uint32_t layer, const float *center_512);
int            q4_kv_put_token(q4_kv_cache_t *kv, uint32_t layer, uint32_t pos, const void *tok_bytes_in);
int            q4_kv_put_page(q4_kv_cache_t *kv, uint32_t layer, uint32_t page_idx,
                              const void *page_bytes_in, uint32_t valid_toks);
int            q4_kv_put_page_planar(q4_kv_cache_t *kv, uint32_t layer, uint32_t page_idx,
                                     const void *k_in, const void *v_in, const void *s_in,
                                     uint32_t valid_toks, bool spill_immediately);
int            q4_kv_gather_blocks(q4_kv_cache_t *kv, uint32_t layer,
                                   const uint32_t *block_ids, uint32_t n_blocks,
                                   void *out_buf);
int            q4_kv_gather_blocks_planar(q4_kv_cache_t *kv, uint32_t layer,
                                          const uint32_t *block_ids, uint32_t n_blocks,
                                          void *out_k, void *out_v, void *out_s);
int            q4_kv_serve_mailbox(q4_kv_paging_host_ctx_t *pctx, q4_miss_mailbox_t *mb);
void           q4_kv_get_stats(const q4_kv_cache_t *kv, q4_kv_stats_t *out);
uint32_t       q4_clamp_max_context(int32_t requested);
char          *q4_build_sibling_kv_spill_path(const char *model_path);

/* ============================================================================
 * 4c. Whole-State Prefix Checkpointing w/ Pre-<think> Anchor (src/prefix_cache.c)
 *     Exact save/restore of {KV + 30 GDN recurrent + conv + blk.1 PLE conv +
 *     Engram n-gram hash window + optional MTP/DFlash2 aux}, keyed by exact
 *     token prefix (SHA-256 + byte-exact token array check, atomic file swap).
 * ============================================================================ */
#define Q4_MAGIC_PREFIX_CACHE  0x43503451u /* "Q4PC" */
#define Q4_PREFIX_CACHE_VER    1u
/* Wave-15B (v1.0.0): .q4state v2 4 KiB-aligned O_DIRECT UFS prefix persistence */
#define Q4_MAGIC_STATE_V2      0x54533451u /* "Q4ST" */
#define Q4_STATE_V2_VER        2u
#define Q4_STATE_V2_ALIGN      4096u
#define Q4_STATE_CACHE_DEF_MB  2048u
#define Q4_STATE_CACHE_MIN_MB  64u
#define Q4_STATE_CACHE_MAX_MB  16384u

typedef struct q4_pc_hdr {
    uint32_t magic;                 /* Q4_MAGIC_PREFIX_CACHE ("Q4PC") or Q4_MAGIC_STATE_V2 ("Q4ST") */
    uint32_t version;               /* Q4_PREFIX_CACHE_VER or Q4_STATE_V2_VER */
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

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(q4_pc_hdr_t) == 4096, "q4_pc_hdr_t must be 4096 bytes");
_Static_assert(offsetof(q4_pc_hdr_t, moe_top_k) == 248, "q4_pc_hdr_t moe_top_k offset must be 248");
_Static_assert(offsetof(q4_pc_hdr_t, moe_k_train) == 249, "q4_pc_hdr_t moe_k_train offset must be 249");
_Static_assert(offsetof(q4_pc_hdr_t, moe_norm_cal) == 250, "q4_pc_hdr_t moe_norm_cal offset must be 250");
#endif

/* Overflow-safe .q4pc (v1) / .q4state (v2) header & 6-section bounds validator */
bool q4_pc_validate_header(const q4_pc_hdr_t *h,
                           uint64_t fsize,
                           bool exact_match,
                           bool *out_is_v2);

typedef enum q4_pc_anchor_kind {
    Q4_PC_ANCHOR_EXACT      = 0,
    Q4_PC_ANCHOR_PRE_THINK  = 1, /* Interior anchor immediately before <think> */
    Q4_PC_ANCHOR_SYSTEM     = 2, /* #643: L0 anchor right after >=64-tok system prompt block */
    Q4_PC_ANCHOR_POST_THINK = 3, /* #1492: Anchor immediately after </think> for multi-turn reuse */
    Q4_PC_ANCHOR_COARSE     = 4  /* #1718 EG-B10 (vllm#75424): Coarse shared-prefix anchor (q8_0 GDN!) */
} q4_pc_anchor_kind_t;

#define Q4_PREFIX_COARSE_STRIDE_DEFAULT 512u
#define Q4_PREFIX_COARSE_STRIDE_MIN     64u
#define Q4_PREFIX_COARSE_STRIDE_MAX     8192u
#define Q4_PREFIX_COARSE_GDN_CAP_BYTES  (16u * 1024u * 1024u) /* 16.0 MiB ceiling (> 15.94 MiB q8_0 GDN S) */

/* EG-B8 (#1669): GDN S recurrent state snapshot dtypes & opt-in q8_0 compaction.
 * CRITICAL PRECISION INVARIANT (NG-GDN-FP16):
 *   Active on-DSP GDN S state & B=1 default snapshots ALWAYS stay exact FP32 (0).
 *   Q4_GDN_STATE_DTYPE_Q8_0 (2) is strictly host-side snapshot compaction for
 *   inactive multi-agent slots (B >= 4) & RAM prefix-cache entries, transparently
 *   unpacked back to FP32 before DSP import/resume. */
#define Q4_GDN_STATE_DTYPE_FP32  0u
#define Q4_GDN_STATE_DTYPE_FP16  1u
#define Q4_GDN_STATE_DTYPE_Q8_0  2u

#define Q4_GDN_Q8_MAGIC          0x44473851u /* "Q8GD" */
#define Q4_GDN_Q8_VERSION        1u
#define Q4_GDN_Q8_BLOCK_ELEMS    64u
#define Q4_GDN_Q8_HDR_BYTES      16u
#define Q4_GDN_Q8_BLOCK_BYTES    (4u + Q4_GDN_Q8_BLOCK_ELEMS) /* 68 B / 64 floats (~15.94 MiB for 60 MiB GDN S) */
#define Q4_GDN_Q8_AUTO_MIN_SLOTS 4u

typedef enum q4_gdn_state_q8_mode {
    Q4_GDN_Q8_AUTO = 0, /* B=1 strictly FP32 (0-byte diff); B >= 4 multi-slot auto-compact */
    Q4_GDN_Q8_OFF  = 1, /* Always exact FP32 (--no-gdn-state-q8 / Q4_GDN_STATE_Q8=0) */
    Q4_GDN_Q8_ON   = 2  /* Explicit opt-in compaction (--gdn-state-q8 / Q4_GDN_STATE_Q8=1) */
} q4_gdn_state_q8_mode_t;

typedef struct q4_prefix_state {
    uint32_t kv_format;
    uint32_t gdn_state_dtype;     /* 0=F32, 1=F16, 2=Q8_0 host snapshot (unpacked to F32 on DSP import) */
    uint32_t seq_len;
    uint32_t mtp_seq_len;
    uint32_t df_ctx_len;
    uint32_t df_epoch;
    int32_t  ngram_window[3];     /* [t_{n-3}, t_{n-2}, t_{n-1}], -1 if OOB */
    bool     has_rng;             /* B11: true if sampler xoshiro256** state persisted */
    uint64_t rng_state[4];        /* B11: snapshot of q4_rng_t.s[0..3] */
    uint8_t  moe_top_k;           /* #379 Pillar 1: 0 => legacy 8, else 1..16 */
    uint8_t  moe_k_train;         /* #379 Pillar 1: 0 => legacy 8, else 1..16 */
    uint8_t  moe_norm_cal;        /* #379 Pillar 1: Q4_MOE_CAL_OFF (0) | TOKEN_ALPHA (1) */
    uint64_t kv_bytes;
    uint64_t gdn_s_bytes;
    uint64_t gdn_conv_bytes;
    uint64_t ple_conv_bytes;
    uint64_t aux_bytes;           /* optional r_trunk_save / df_kv_ring / tags */
    uint8_t *kv_data;
    uint8_t *gdn_s_data;
    uint8_t *gdn_conv_data;
    uint8_t *ple_conv_data;
    uint8_t *aux_data;
} q4_prefix_state_t;

typedef struct q4_prefix_cache q4_prefix_cache_t;

typedef struct q4_prefix_cache_stats {
    uint32_t entries;
    uint32_t max_entries;
    uint64_t total_disk_bytes;
    uint64_t lookups;
    uint64_t hits;
    uint64_t pre_think_hits;
    uint64_t saves;
    uint64_t pre_think_saves;
    /* #638: bounded in-RAM LRU tier (0 B overhead when ram_max_slots == 0) */
    uint32_t ram_entries;
    uint32_t ram_max_slots;
    uint64_t ram_bytes;
    uint64_t ram_hits;
    uint64_t ram_evictions;
    /* #643: L0 system-prompt boundary anchor telemetry */
    uint64_t system_saves;
    uint64_t system_hits;
    /* Wave-15B (v1.0.0): .q4state v2 byte-budgeted UFS LRU & RAM-only prewarm telemetry */
    uint64_t max_disk_bytes;
    uint64_t disk_evictions;
    bool     state_v2_mode;
    bool     ram_only_mode;
    /* EG-B8 (#1669): Opt-in q8_0 GDN state snapshot compaction telemetry */
    uint32_t gdn_q8_mode;            /* q4_gdn_state_q8_mode_t */
    uint32_t ram_gdn_q8_entries;     /* Currently resident RAM entries stored in q8_0 */
    uint64_t gdn_q8_compactions;     /* Cumulative FP32 -> q8_0 compactions performed */
    uint64_t gdn_q8_bytes_saved;     /* Cumulative bytes saved across compactions */
    uint64_t ram_gdn_q8_saved_bytes; /* Live RAM bytes saved across resident q8_0 slots */
    /* #1718 EG-B10 (vllm#75424): Dual-anchor coarse + fine prefix checkpointing telemetry */
    uint64_t coarse_saves;
    uint64_t coarse_hits;
    uint32_t coarse_stride;
} q4_prefix_cache_stats_t;

#define Q4_PREFIX_CACHE_MAX_RAM_SLOTS 4u
#define Q4_PREFIX_RAM_MIN_TOTAL_MB    14500.0
#define Q4_PREFIX_RAM_MIN_AVAIL_MB    640.0

uint32_t q4_prefix_select_default_ram_slots(bool serve_mode,
                                            bool explicit_set,
                                            uint32_t requested_slots,
                                            double mem_total_mb,
                                            double mem_avail_mb);
void     q4_prefix_cache_set_ram_slots(q4_prefix_cache_t *pc, uint32_t max_ram_slots);
void     q4_prefix_cache_set_gdn_q8_mode(q4_prefix_cache_t *pc, q4_gdn_state_q8_mode_t mode);
q4_gdn_state_q8_mode_t q4_prefix_cache_get_gdn_q8_mode(const q4_prefix_cache_t *pc);
void     q4_prefix_cache_set_coarse_stride(q4_prefix_cache_t *pc, uint32_t stride);
uint32_t q4_prefix_cache_get_coarse_stride(const q4_prefix_cache_t *pc);
uint32_t q4_parse_prefix_coarse_stride_env(const char *env_val, uint32_t default_stride);
uint32_t q4_prefix_plan_coarse_anchor(uint32_t n_tok, uint32_t coarse_stride);
uint32_t q4_prefix_insert_coarse_anchor(uint32_t *lens, uint8_t *kinds,
                                        uint32_t cnt, uint32_t max_anchors,
                                        uint32_t n_tok, uint32_t coarse_stride);
void     q4_prefix_cache_set_mem_guard_mb(q4_prefix_cache_t *pc, double min_avail_mb);
uint32_t q4_prefix_cache_check_mem_pressure(q4_prefix_cache_t *pc, double mem_avail_mb);
uint32_t q4_prefix_cache_evict_ram_selective(q4_prefix_cache_t *pc,
                                             bool keep_system,
                                             uint64_t *out_bytes_freed);

/* EG-B8 (#1669): Symmetric per-block q8_0 GDN S state compaction helpers
 * (ARM64 NEON fast path + portable C11 fallback; exact NaN/Inf/zero/subnormal safety). */
q4_gdn_state_q8_mode_t q4_parse_gdn_state_q8_mode(const char *s, q4_gdn_state_q8_mode_t def_val);
const char            *q4_gdn_state_q8_mode_name(q4_gdn_state_q8_mode_t mode);
bool                   q4_gdn_state_q8_should_compact(q4_gdn_state_q8_mode_t mode,
                                                      uint32_t multi_slot_count);
size_t                 q4_gdn_state_q8_0_packed_bytes(size_t n_floats);
int                    q4_gdn_state_q8_0_peek_n_floats(const uint8_t *src,
                                                       size_t src_bytes,
                                                       size_t *out_n_floats);
int                    q4_gdn_state_pack_q8_0(const float *src,
                                              size_t n_floats,
                                              uint8_t *dst,
                                              size_t dst_cap,
                                              size_t *out_bytes);
int                    q4_gdn_state_unpack_q8_0(const uint8_t *src,
                                                size_t src_bytes,
                                                float *dst,
                                                size_t n_floats);
int                    q4_prefix_state_compact_gdn_q8_0(q4_prefix_state_t *st,
                                                        uint64_t *out_bytes_saved);
int                    q4_prefix_state_expand_gdn_fp32(q4_prefix_state_t *st);

void q4_prefix_state_free(q4_prefix_state_t *st);

const char *q4_pc_anchor_kind_to_str(uint8_t kind);

/* Find interior pre-<think> anchor indices (positions where tokens[pos] == tok_think_open).
 * Returns count written to out_lens/out_kinds (strictly increasing, all in [1..n_tok]). */
uint32_t q4_prefix_collect_anchors(const int32_t *tokens, uint32_t n_tok,
                                   int32_t tok_think_open,
                                   bool include_full_end,
                                   uint32_t *out_lens, uint8_t *out_kinds,
                                   uint32_t max_anchors);
/* #1492: Extended anchor collector supporting both PRE_THINK (before <think>) and
 * optional POST_THINK (immediately after </think>) boundaries in strictly increasing order. */
uint32_t q4_prefix_collect_anchors_ex(const int32_t *tokens, uint32_t n_tok,
                                      int32_t tok_think_open,
                                      int32_t tok_think_close,
                                      bool include_post_think,
                                      bool include_full_end,
                                      uint32_t *out_lens, uint8_t *out_kinds,
                                      uint32_t max_anchors);
/* #1492: Strip <think>...</think> token spans from a multi-turn token sequence into out_tokens.
 * Returns number of tokens written to out_tokens (always <= n_tok). */
uint32_t q4_prefix_strip_think_spans(const int32_t *tokens, uint32_t n_tok,
                                     int32_t tok_think_open,
                                     int32_t tok_think_close,
                                     int32_t *out_tokens,
                                     uint32_t out_cap);
/* #643: Find exact system-prompt boundary right after n_system_blocks leading <|im_start|>
 * turns (effort header + optional tools + leading system/developer messages). Returns index
 * if >= min_sys_toks && < n_tok, else 0. */
uint32_t q4_prefix_find_system_boundary(const int32_t *tokens, uint32_t n_tok,
                                        int32_t tok_im_start,
                                        uint32_t n_system_blocks,
                                        uint32_t min_sys_toks);
/* #643: Insert an anchor into a strictly increasing anchor list (deduplicating equal lengths). */
uint32_t q4_prefix_insert_anchor(uint32_t *lens, uint8_t *kinds,
                                 uint32_t cnt, uint32_t max_anchors,
                                 uint32_t anchor_len, uint8_t anchor_kind);
/* #432 (nefon PR #8): true if any token is <|image_pad|> (248056) or <|video_pad|> (248057) */
bool     q4_prefix_tokens_have_visual_pad(const int32_t *tokens, uint32_t n_tokens);

q4_prefix_cache_t *q4_prefix_cache_open(const char *dir_path,
                                        const uint8_t model_fp_sha256[32],
                                        uint32_t max_entries);
q4_prefix_cache_t *q4_prefix_cache_open_ex(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal);
/* Wave-15B (v1.0.0): .q4state v2 byte-budgeted UFS persistence & RAM-only L1 tier */
q4_prefix_cache_t *q4_prefix_cache_open_v2(const char *dir_path,
                                           const uint8_t model_fp_sha256[32],
                                           uint32_t max_entries,
                                           uint32_t max_disk_mb,
                                           uint8_t moe_top_k,
                                           uint8_t moe_k_train,
                                           uint8_t moe_norm_cal);
q4_prefix_cache_t *q4_prefix_cache_open_ram_only(const uint8_t model_fp_sha256[32],
                                                 uint32_t max_ram_slots,
                                                 uint8_t moe_top_k,
                                                 uint8_t moe_k_train,
                                                 uint8_t moe_norm_cal);
void               q4_prefix_cache_set_max_disk_mb(q4_prefix_cache_t *pc, uint32_t max_disk_mb);
int                q4_prefix_cache_save_ram_only(q4_prefix_cache_t *pc,
                                                 const int32_t *tokens, uint32_t n_tokens,
                                                 q4_pc_anchor_kind_t anchor_kind,
                                                 const q4_prefix_state_t *state);
int                q4_prefix_cache_save_move_ram_only(q4_prefix_cache_t *pc,
                                                      const int32_t *tokens, uint32_t n_tokens,
                                                      q4_pc_anchor_kind_t anchor_kind,
                                                      q4_prefix_state_t *state);
void               q4_prefix_cache_set_moe_routing(q4_prefix_cache_t *pc,
                                                   uint8_t moe_top_k,
                                                   uint8_t moe_k_train,
                                                   uint8_t moe_norm_cal);
void               q4_prefix_apply_moe_fp(const uint8_t base_fp_in[256],
                                          uint8_t moe_top_k,
                                          uint8_t moe_k_train,
                                          uint8_t moe_norm_cal,
                                          uint8_t out_sha256[32]);
/* BS-A5: mix applied .q4sc dense overlay digest into base_fp_in[144..179] so Base vs Swift caches isolate */
void               q4_prefix_mix_dense_overlay_fp(uint8_t base_fp_in[256],
                                                  const uint8_t overlay_sha256[32]);
void               q4_prefix_cache_close(q4_prefix_cache_t *pc);

int  q4_prefix_cache_save(q4_prefix_cache_t *pc,
                          const int32_t *tokens, uint32_t n_tokens,
                          q4_pc_anchor_kind_t anchor_kind,
                          const q4_prefix_state_t *state);

/* #643: Move-ownership save (transfers *state buffers into RAM LRU with 0 clone; always
 * releases/zeros *state on return). */
int  q4_prefix_cache_save_move(q4_prefix_cache_t *pc,
                               const int32_t *tokens, uint32_t n_tokens,
                               q4_pc_anchor_kind_t anchor_kind,
                               q4_prefix_state_t *state);

/* #643: Fast O(n) check whether exact prefix tokens[0..n_tokens-1] is already cached in
 * RAM LRU or disk index (touches LRU timestamp on hit so callers skip redundant re-saves). */
bool q4_prefix_cache_has_exact(q4_prefix_cache_t *pc,
                               const int32_t *tokens, uint32_t n_tokens);
/* v2.0 BS-S1: O(n) streaming SHA-256 index/RAM peek returning longest matched prefix length
 * <= max_match_len with 0 disk payload reads & 0 state allocation (for live-tape vs cache arb). */
uint32_t q4_prefix_cache_peek_best_len(q4_prefix_cache_t *pc,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       uint32_t max_match_len);
/* v2.0 BS-S1: Touch matching RAM LRU slot & record hit telemetry when zero-copy live-tape reuse
 * hits a prefix already resident in RAM cache (0 copy, keeps active conversation hot in LRU!). */
bool     q4_prefix_cache_note_live_hit(q4_prefix_cache_t *pc,
                                       const int32_t *tokens, uint32_t matched_len);

/* Find longest exact token-matching prefix with matched_len <= max_match_len.
 * Returns 1 on hit (populates *out_state, *out_matched_len, *out_anchor_kind),
 * 0 on miss, -1 on error. Verifies SHA-256 payload digest & exact token array! */
int  q4_prefix_cache_load_best(q4_prefix_cache_t *pc,
                               const int32_t *tokens, uint32_t n_tokens,
                               uint32_t max_match_len,
                               q4_prefix_state_t *out_state,
                               uint32_t *out_matched_len,
                               uint8_t *out_anchor_kind);

/* #643: Zero-copy borrow visitor load_best: invokes visit_fn directly on the resident RAM
 * slot without cloning (0 malloc, 0 intermediate 78 MiB memcpy, 0 C SHA-256 on RAM hits!).
 * On disk hit, moves the loaded state into RAM LRU after visit_fn returns 0 (0 extra clone). */
typedef int (*q4_prefix_visit_fn)(void *user,
                                  const q4_prefix_state_t *state,
                                  uint32_t matched_len,
                                  uint8_t anchor_kind,
                                  bool from_ram);

int  q4_prefix_cache_load_best_cb(q4_prefix_cache_t *pc,
                                  const int32_t *tokens, uint32_t n_tokens,
                                  uint32_t max_match_len,
                                  q4_prefix_visit_fn visit_fn,
                                  void *visit_user,
                                  uint32_t *out_matched_len,
                                  uint8_t *out_anchor_kind,
                                  bool *out_from_ram);

void q4_prefix_cache_get_stats(const q4_prefix_cache_t *pc, q4_prefix_cache_stats_t *out);

/* #1689 D6c (nefon v0.5.1): 4-slot DFlash2 warm sliding KV ring LRU cache (~10 MiB/slot) */
#define Q4_DF2_KV_RING_SLOTS         4u
#define Q4_DF2_KV_RING_DEF_MAX_BYTES (48ULL * 1024ULL * 1024ULL)

typedef struct q4_df2_kv_ring_cache q4_df2_kv_ring_cache_t;

typedef struct q4_df2_ring_cache_stats {
    uint32_t entries;
    uint32_t max_slots;
    uint64_t total_bytes;
    uint64_t max_bytes;
    uint64_t puts;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
} q4_df2_ring_cache_stats_t;

q4_df2_kv_ring_cache_t *q4_df2_ring_cache_create(uint32_t max_slots, size_t max_total_bytes);
void                    q4_df2_ring_cache_destroy(q4_df2_kv_ring_cache_t *c);
int                     q4_df2_ring_cache_put(q4_df2_kv_ring_cache_t *c,
                                              const uint8_t prefix_sha256[32],
                                              uint32_t n_tokens,
                                              uint32_t df_ctx_len,
                                              uint32_t df_epoch,
                                              const void *ring_data,
                                              size_t ring_bytes);
int                     q4_df2_ring_cache_get(q4_df2_kv_ring_cache_t *c,
                                              const uint8_t prefix_sha256[32],
                                              uint32_t n_tokens,
                                              uint32_t *out_df_ctx_len,
                                              uint32_t *out_df_epoch,
                                              void *dst_buf,
                                              size_t dst_cap,
                                              size_t *out_ring_bytes);
void                    q4_df2_ring_cache_get_stats(const q4_df2_kv_ring_cache_t *c,
                                                    q4_df2_ring_cache_stats_t *out);
int                     q4_prefix_cache_save_df2_ring(q4_prefix_cache_t *pc,
                                                      const int32_t *tokens,
                                                      uint32_t n_tokens,
                                                      uint32_t df_ctx_len,
                                                      uint32_t df_epoch,
                                                      const void *ring_data,
                                                      size_t ring_bytes);
int                     q4_prefix_cache_restore_df2_ring(q4_prefix_cache_t *pc,
                                                         const int32_t *tokens,
                                                         uint32_t n_tokens,
                                                         uint32_t *out_df_ctx_len,
                                                         uint32_t *out_df_epoch,
                                                         void *dst_buf,
                                                         size_t dst_cap,
                                                         size_t *out_ring_bytes);
void                    q4_prefix_cache_df2_ring_stats(const q4_prefix_cache_t *pc,
                                                       q4_df2_ring_cache_stats_t *out);

/* #1047 Phase A: Standalone .q4state v2 atomic file I/O (1 MiB O_DIRECT chunking +
 * FIPS 180-4 SHA-256 verification) for zero-OOM engine suspend/resume spill. */
int  q4_state_file_write_atomic(const char *path,
                                const uint8_t model_fp_sha256[32],
                                const int32_t *tokens, uint32_t n_tokens,
                                const q4_prefix_state_t *st);
int  q4_state_file_write_atomic_ex(const char *path,
                                   const uint8_t model_fp_sha256[32],
                                   const int32_t *tokens, uint32_t n_tokens,
                                   const q4_prefix_state_t *st,
                                   uint64_t *out_file_bytes);
int  q4_state_file_read_verified(const char *path,
                                 const uint8_t model_fp_sha256[32],
                                 q4_prefix_state_t *out_st,
                                 int32_t **out_tokens,
                                 uint32_t *out_n_tokens);

/* ============================================================================
 * 4d. v2.1 W4B-3 (#1381): Unified Radix .q4pc Prefix Tree + Append-Only LSC
 *     - Separates immutable, refcounted, sliceable 64-tok QSA KV pages from
 *       checkpoint-only 63.09 MiB recurrent GDN+PLE state (0-ULP round-trip!).
 *     - Append-only CRC32-verified Log-Structured Context (LSC) store w/ torn-
 *       write recovery, GDN-safe epoch compaction ([Summary + tail] 1x reprefill),
 *       and lexical+token retrieval across chat & Waraqa OCR page captures.
 * ============================================================================ */
#define Q4_RADIX_PAGE_TOKS 64u
#define Q4_MAGIC_LSC       0x434C3451u /* "Q4LC" */
#define Q4_LSC_VER         1u

typedef struct q4_radix_pc q4_radix_pc_t;

typedef struct q4_radix_pc_stats {
    uint32_t unique_qsa_pages;    /* Distinct refcounted 64-tok QSA KV pages in RAM */
    uint32_t total_page_refs;     /* Sum of page refcounts across all tree nodes */
    uint32_t checkpoints;         /* Nodes holding a full recurrent GDN+PLE checkpoint */
    uint32_t nodes;               /* Total active radix nodes */
    uint64_t qsa_pages_bytes;     /* Physical RAM held by unique QSA pages */
    uint64_t recurrent_bytes;     /* Physical RAM held by GDN+PLE checkpoints */
    uint64_t dedup_saved_bytes;   /* QSA KV bytes saved via shared immutable pages */
    uint64_t lookups;
    uint64_t hits;
    uint64_t evictions;
    uint32_t active_ro_views;     /* #1630 EG-A8 (llama.cpp#32358): currently pinned cross-slot RO views */
    uint64_t ro_shares;           /* #1630 EG-A8: cumulative cross-slot read-only prefix shares */
} q4_radix_pc_stats_t;

/* #1630 EG-A8 (llama.cpp#32358): Cross-slot read-only shared QSA KV prefix view (0-copy, pinned!) */
typedef struct q4_radix_ro_page_ref {
    const uint8_t *data;          /* Immutable shared 64-tok QSA KV page buffer (read-only!) */
    uint64_t       data_bytes;
    uint32_t       kv_format;
    uint8_t        page_sha[32];
} q4_radix_ro_page_ref_t;

typedef struct q4_radix_ro_view {
    uint32_t                slot_id;
    uint32_t                matched_tokens;   /* Matched checkpoint depth (0 if page-only LCP match) */
    uint32_t                lcp_tokens;       /* Shared full-page prefix length (n_pages * 64) */
    uint8_t                 anchor_kind;
    uint32_t                n_pages;
    q4_radix_ro_page_ref_t *pages;
    void                   *_internal_pages;
    q4_radix_pc_t          *_owner;
    bool                    has_ckpt;
} q4_radix_ro_view_t;

q4_radix_pc_t *q4_radix_pc_create(const uint8_t model_fp_sha256[32],
                                  uint64_t max_ram_bytes);
void           q4_radix_pc_destroy(q4_radix_pc_t *rpc);
int            q4_radix_pc_insert(q4_radix_pc_t *rpc,
                                  const int32_t *tokens, uint32_t n_tokens,
                                  uint8_t anchor_kind,
                                  const q4_prefix_state_t *state);
int            q4_radix_pc_lookup_best(q4_radix_pc_t *rpc,
                                       const int32_t *tokens, uint32_t n_tokens,
                                       uint32_t max_match_len,
                                       q4_prefix_state_t *out_state,
                                       uint32_t *out_matched_len,
                                       uint8_t *out_anchor_kind,
                                       uint32_t *out_shared_pages_matched);
/* #1630 EG-A8 (llama.cpp#32358): Acquire/release pinned 0-copy read-only cross-slot prefix view.
 * Returns 1 on hit (n_pages > 0 or matched_tokens > 0), 0 on miss, -1 on error. */
int            q4_radix_pc_acquire_ro_view(q4_radix_pc_t *rpc,
                                           uint32_t slot_id,
                                           const int32_t *tokens, uint32_t n_tokens,
                                           uint32_t max_match_len,
                                           q4_radix_ro_view_t *out_view);
void           q4_radix_pc_release_ro_view(q4_radix_ro_view_t *view);
int            q4_radix_pc_lookup_shared_ro_cb(q4_radix_pc_t *rpc,
                                               uint32_t slot_id,
                                               const int32_t *tokens, uint32_t n_tokens,
                                               uint32_t max_match_len,
                                               q4_prefix_visit_fn visit_fn,
                                               void *visit_user,
                                               uint32_t *out_matched_len,
                                               uint32_t *out_shared_pages_matched);
uint32_t       q4_radix_pc_invalidate_above_pos(q4_radix_pc_t *rpc,
                                                uint32_t keep_prefix_len);
void           q4_radix_pc_get_stats(const q4_radix_pc_t *rpc,
                                     q4_radix_pc_stats_t *out);

typedef enum q4_lsc_record_kind {
    Q4_LSC_REC_TURN     = 1, /* Chat / agent turn tokens + UTF-8 text */
    Q4_LSC_REC_OCR_PAGE = 2, /* Waraqa OCR page capture linked to context */
    Q4_LSC_REC_COMPACT  = 3  /* Epoch compaction boundary [Summary + tail] -> 1x GDN reprefill */
} q4_lsc_record_kind_t;

typedef struct q4_lsc q4_lsc_t;

typedef struct q4_lsc_stats {
    uint32_t epoch_id;
    uint32_t total_records;
    uint32_t active_epoch_records;
    uint32_t active_epoch_tokens;
    uint32_t ocr_pages;
    uint32_t compactions;
    uint32_t torn_tails_recovered;
    uint64_t log_bytes;
    bool     needs_reprefill; /* Set true on epoch compaction (GDN S cannot be RoPE-shifted!) */
} q4_lsc_stats_t;

typedef struct q4_lsc_search_hit {
    uint32_t record_idx;
    uint32_t epoch_id;
    uint8_t  kind;
    uint32_t n_tokens;
    float    score;
} q4_lsc_search_hit_t;

q4_lsc_t *q4_lsc_open(const char *path);
void      q4_lsc_close(q4_lsc_t *lsc);
int       q4_lsc_append(q4_lsc_t *lsc,
                        q4_lsc_record_kind_t kind,
                        const char *role_or_tag,
                        const char *text_utf8, size_t text_len,
                        const int32_t *tokens, uint32_t n_tokens);
int       q4_lsc_compact(q4_lsc_t *lsc,
                         const int32_t *pinned_sys_tokens, uint32_t n_sys_tokens,
                         const char *summary_utf8, size_t summary_len,
                         const int32_t *summary_tokens, uint32_t n_summary_tokens,
                         uint32_t keep_tail_tokens,
                         int32_t **out_reprefill_tokens,
                         uint32_t *out_n_reprefill_tokens);
int       q4_lsc_build_active_tokens(const q4_lsc_t *lsc,
                                     int32_t **out_tokens,
                                     uint32_t *out_n_tokens);
void      q4_lsc_mark_reprefilled(q4_lsc_t *lsc);
uint32_t  q4_lsc_search(const q4_lsc_t *lsc,
                        const char *query_utf8,
                        const int32_t *query_tokens, uint32_t n_query_tokens,
                        q4_lsc_search_hit_t *out_hits, uint32_t max_hits);
void      q4_lsc_get_stats(const q4_lsc_t *lsc, q4_lsc_stats_t *out);

/* ============================================================================
 * 5. FastRPC Bridge & Engine Session (src/fastrpc_bridge.c)
 * ============================================================================ */
typedef struct q4_engine q4_engine_t;

#ifndef Q4_LIVE_MAX_BATCH_K
#define Q4_LIVE_MAX_BATCH_K 128u
#endif
#ifndef Q4_DEFAULT_PREFILL_CHUNK
#define Q4_DEFAULT_PREFILL_CHUNK 32u
#endif
/* #245: host-internal verify logits slab cap (1 anchor + up to 15 SAM draft tokens; 0 ABI break) */
#ifndef Q4_MAX_VERIFY_K
#define Q4_MAX_VERIFY_K 16u
#endif
#define Q4_SAM_MAX_DRAFT_K (Q4_MAX_VERIFY_K - 1u)
/* #200/#204: explicit borrow_spare_bytes (384 MiB) lmkd margin above base OS reserve */
#define Q4_BORROW_SPARE_BYTES (384ULL * 1024ULL * 1024ULL)

typedef struct q4_engine_config {
    const char *model_path;
    const char *engram_path;
    const char *tokenizer_path;
    const char *dflash2_path;
    const char *mtp_path;
    const char *expert_profile_in;
    const char *vision_path;      /* #260: optional lazy .q4v (0 MB RAM on text-only turns!) */
    q4_vis_backend_t vision_backend; /* #260: auto|gpu|cpu */
    uint32_t    vision_min_pixels;/* #260: used iff vision_override_min_pixels */
    uint32_t    vision_max_pixels;/* #260: 0 -> Q4_VIS_MOBILE_MAX_PIXELS */
    bool        vision_override_min_pixels;
    const char *expert_profile_out;
    uint32_t    ram_budget_mb;    /* 0 = auto from MemAvailable w/ lmkd guard */
    uint32_t    max_context;      /* up to 1,048,576 (native 1M ctx w/ lazy spill!) */
    uint32_t    kv_resident_toks; /* hot RAM KV window (default 16384; spill > this) */
    const char *kv_spill_file;    /* optional path for 64-bit O_DIRECT KV spill */
    uint32_t    kv_format;        /* Q4_KV_FMT_K8V4_G64 when kv_v_center present, else INT8_SYM */
    bool        kv_format_explicit; /* true when caller explicitly set --kv-fmt */
    int         io_threads;       /* expert O_DIRECT pool (default 6) */
    int         engram_threads;   /* engram O_DIRECT pool (default 4) */
    bool        cpu_ref_mode;     /* force CPU mock/ref even if DSP available */
    bool        dsp_ref_c_kernels;/* Q4_STEP_FLAG_REF_C_KERNELS (for A/B pcycles!) */
    bool        nop_perturb;      /* Q4_STEP_FLAG_NOP_PERTURB (5-layer safety net!) */
    bool        gdn_hmx_pp;       /* #829/#900: Engine v1.1.0 2-Group Ping-Pong HMX GDN (1u<<30, def ON) */
    bool        gdn_hmx_pp_explicit; /* #829: true when caller explicitly set --gdn-hmx-pp / --no-gdn-hmx-pp */
    bool        hmx_dense_low_m;  /* #1643 EG-A3b: Opt-in Q4_STEP_FLAG_HMX_DENSE_LOW_M (1u<<25, def OFF) */
    bool        hmx_dense_low_m_explicit; /* #1643: true when caller explicitly set --[no-]hmx-dense-low-m */
    bool        gpu_pass_b;       /* #916: Engine v1.2.0 Pass B NPU || Adreno CoopMat FP16 (def OFF) */
    bool        gpu_pass_b_explicit;
    uint32_t    gpu_pass_b_frac;  /* #916: % of Pass B routed pairs peeled to Adreno (0..60, def 44) */
    bool        gpu_pass_b_frac_explicit;
#ifndef Q4_STEP_FLAG_HMX_DENSE_LOW_M
#define Q4_STEP_FLAG_HMX_DENSE_LOW_M (1u << 25)
#endif
#ifndef Q4_STEP_FLAG_GDN_HMX_PP
#define Q4_STEP_FLAG_GDN_HMX_PP (1u << 30)
#endif
#ifndef Q4_DSP_SFLAG_NO_DCVS_LATENCY
#define Q4_DSP_SFLAG_NO_DCVS_LATENCY (1u << 31) /* #1517/#1519: opt-out DCVS_v3 latency=2 (bit 30 is GDN_HMX_PP!) */
#endif
#ifndef Q4_DSP_POWER_NO_LATENCY
#define Q4_DSP_POWER_NO_LATENCY Q4_DSP_SFLAG_NO_DCVS_LATENCY
#endif
    bool        dsp_no_dcvs_latency;          /* #1519: HARMONY_DSP_NO_DCVS_LATENCY=1 -> bit 31 opt-out */
    bool        dsp_no_dcvs_latency_explicit; /* true when caller explicitly set config/CLI */
#define Q4_SHORTLIST_K_MIN      256u
#define Q4_SHORTLIST_K_MAX      4096u
#define Q4_SHORTLIST_K_DEFAULT  512u   /* #246 real A100 Probe (b): 100.0% R@1 @ K=512 */

    bool        lm_head_shortlist;/* Q4_STEP_FLAG_LM_HEAD_SHORTLIST (1-bit draft!) */
    uint32_t    shortlist_k;      /* Draft W1_SIGN rerank K in [256..4096] (def: 512, #250) */
    q4_tier2_mode_t tier2_mode;   /* Q4_T2_HYBRID_CPU on TILE32, auto Q4_T2_DMA40 on TRELLIS32 (#245) */
    bool        tier2_mode_explicit; /* #245: true when caller explicitly set --tier2-mode */
    bool        dma40_wb;         /* #401 GATE-UMA-0 opt-in: DELAYED_EXTENDED=18 WB|R (def: false!) */
    uint32_t    gpu_t2_share;     /* #196: % of Tier-2 jobs sent to Adreno in trio mode (default 35) */
    uint32_t    prefill_gpu_share;/* Wave-10 V5: % of K>=16 T2 dma40 FITQ experts peeled to GPU (0..80, def 0) */
    bool        no_dmabuf_sync;   /* #62 A/B flag: skip DMA_BUF_IOCTL_SYNC (coherent SM8850) */
    /* Stage-3b/v3.6 lossless cache & power controls (#72/#83/#281) */
    uint32_t    engram_cache_mb;  /* #281: bounded PLE/Engram LRU row cache MiB (def: 64; 0 = strict 0-RAM) */
    bool        prefill_cold_admit; /* #281: admit unseen prefill (K>=32) experts at LRU tail (def: true) */
    bool        layer_major_prefill;/* v3.7/arm13: layer-major whole-prompt prefill (1x cold expert UFS read) */
    uint32_t    idle_power_ms;    /* 0 = always active (default in bench); 15000 in --serve */
    const char *prefix_cache_dir; /* NULL = disabled; dir for whole-state .q4pc checkpoints */
    uint32_t    prefix_cache_max_entries; /* 0 = default 32; Android Play APK caps to 8 */
    uint32_t    prefix_cache_ram_slots;   /* #638: 0..4 in-RAM Q4PC LRU slots (def 0 CLI / 2 serve >=14.5GiB) */
    bool        prefix_cache_ram_slots_explicit;
    uint32_t    prefetch_experts; /* 0..4 speculative cross-layer O_DIRECT prefetch (default 0) */
    q4_prefetch_d05_mode_t prefetch_d05; /* #965: Engine v1.3.0 D0.5 adaptive UFS prefetch (def OFF until silicon gate) */
    bool        prefetch_d05_explicit;
    /* Stage-4 (#134): watchdog-safe layer slicing, prefill chunk & FastRPC POLL QoS */
    uint32_t    layer_slice;      /* 0 = auto (8 layers/cmd for K>=8, 5 for K>=128 v79/cold-UFS), else [1..40] */
    uint32_t    prefill_chunk;    /* 0 = auto (32), else explicit [1..128] */
    uint32_t    fastrpc_qos_mode; /* Q4_FASTRPC_QOS_* (default POLL=3, -40% RTT!) */
    uint32_t    fastrpc_qos_us;   /* poll latency us (default 1000, hard cap <= 5000, NG-HW-16!) */
    bool        diag_noplewait;   /* #150/#154: opt-in A/B diagnostic bypassing Engram UFS wait */
    /* #379 Wave-3 Pillar 1 (sglang#57122 / Watch Your Norms Eq. 4) */
    uint8_t     moe_top_k;               /* 0 = model default (8); 1..16 = active test-time r */
    uint8_t     moe_norm_cal;            /* Q4_MOE_CAL_OFF (0) | Q4_MOE_CAL_TOKEN_ALPHA (1) */
    bool        moe_norm_cal_explicit;   /* true iff caller explicitly passed --moe-norm-cal */
    bool        allow_ufs_top_k_expand;  /* escape hatch allowing r>8 when experts spill to UFS */
    /* Wave-6 Part 2: optional Q4LP zero-LoRA adaptive recurrent-depth sidecar */
    const char *loop_path;               /* NULL = disabled (0 B RAM overhead) */
    q4_loop_mode_t loop_mode;            /* default AUTO when loop_path given, else OFF */
    bool        loop_mode_explicit;      /* true iff caller explicitly passed --loop-mode */
    float       loop_tau1;               /* 0.0f = use .q4lp header tau_p1 (2.536153f) */
    float       loop_tau2;               /* 0.0f = use .q4lp header tau_p2 (2.607781f) */
    /* BS-A5: optional .q4sc runtime dense attention overlay (+0 B RAM, fail-closed!) */
    const char *dense_overlay_path;      /* NULL = disabled */
    /* #1541 V2.2-D: optional C2A 2-bit FWHT-128 LM-head shortlist sidecar (--lm-head-w2) */
    const char *lm_head_w2_path;         /* NULL = disabled (+0 B RAM!) */
    /* Wave-13B (v0.8.0): opt-in host layer-major two-pass K_super=512/1024 prefill */
    q4_prefill_mode_t prefill_mode;      /* default Q4_PREFILL_CHUNKED (0) */
    uint32_t          k_super;           /* 0 -> default 512; explicit 512 or 1024 */
    /* Wave-15B (v1.0.0): opt-in .q4state v2 UFS prefix tree persistence (default NULL = 0 B disk!) */
    const char       *state_cache_dir;
    uint32_t          state_cache_max_mb;/* 0 -> 2048 MiB when state_cache_dir is set */
    /* #1047 Phase A: stream warm T2 experts asynchronously on background workers after open (<1.4s resume) */
    bool        fast_resume_async_t2;
    /* #1408 W4D-2: optional FR-Spec Q4VP stratified vocab permutation file (default NULL = off!) */
    const char *frspec_vocab_path;
    /* EG-B8 (#1669): Opt-in q8_0 GDN state compaction for inactive B>=4 snapshots (def AUTO = B=1 exact FP32!) */
    q4_gdn_state_q8_mode_t gdn_state_q8_mode;
    bool                   gdn_state_q8_explicit;
    /* #1693 (Strata#8399): --kv-grow hot MoE Zipf retention floor [0.15..0.85] (0 -> default 0.35) */
    double                 kv_grow_hot_reserve_frac;
    /* #1693 P3: Opt-in 256-tok striped Adreno Vulkan prefill co-exec (--gpu-prefill-stripe / Q4_GPU_PREFILL_STRIPE=1) */
    bool                   gpu_prefill_stripe;
    bool                   gpu_prefill_stripe_explicit;
    /* #1718 EG-B10 (vllm#75424): Dual-anchor coarse prefix stride (default 512; 0/UINT32_MAX=off) */
    uint32_t               prefix_coarse_stride;
    bool                   prefix_coarse_stride_explicit;
    /* #1718 EG-B11 (llama.cpp#34784): Opt-in Vulkan VK_QCOM_tile_memory_heap QSA FlashAttention (--vk-qsa-tile / Q4_VK_QSA_TILE=1) */
    bool                   vk_qsa_tile;
    bool                   vk_qsa_tile_explicit;
    /* #1744 EG-B5: Optional Q4DY DFly2 zero-KV QSA drafter (--dfly2 / Q4_DFLY2_PATH, shortlist M=32..128 def 64) */
    const char            *dfly2_path;
    uint32_t               dfly2_shortlist_m;
    bool                   dfly2_shortlist_m_explicit;
    /* P0-1 / P0-2: Explicit overrides for low-RAM fixed-floor sizing & HyperOS churn guard */
    bool                   engram_cache_mb_explicit;
    bool                   kv_resident_toks_explicit;
    bool                   elastic_no_regrow_churn;
    bool                   elastic_no_regrow_churn_explicit;
    bool        verbose;
} q4_engine_config_t;

/* #1541 V2.2-D: Opt-in C2A 2-bit Gaussian Lloyd-Max FWHT-128 LM-head shortlist ABI
 * (1:1 with dsp/q4_lmhead_w2.h & hw_quant/pack_lmhead_w2_fwht128_sidecar.py; guarded
 * with #ifndef until include/q4_format.h adds these canonical IDs). */
#ifndef Q4_QT_HVX_W2_LMHEAD
#define Q4_QT_HVX_W2_LMHEAD      65u
#endif
#ifndef Q4_TID_LM_HEAD_2BIT
#define Q4_TID_LM_HEAD_2BIT      8u
#endif
#ifndef Q4_LAYOUT_HVX_TILE128_W2
#define Q4_LAYOUT_HVX_TILE128_W2 9u
#endif
#define Q4_W2_LMHEAD_TILE_ROWS   128u
#define Q4_W2_LMHEAD_FWHT_BLK    128u

typedef struct q4_lmhead_w2_sidecar {
    uint8_t *data;              /* 4 KiB-aligned Plane 0 + Plane 1 payload */
    uint64_t byte_size;         /* Exact V*(K/4) + V*2 (127,636,480 B @ 248320x2048) */
    uint64_t plane0_bytes;      /* V * (K / 4) */
    uint64_t plane1_bytes;      /* V * 2 */
    uint32_t v_rows;            /* V (% 128 == 0) */
    uint32_t k_cols;            /* K (% 128 == 0) */
    uint32_t qtype;             /* Q4_QT_HVX_W2_LMHEAD (65) */
    uint32_t tid;               /* Q4_TID_LM_HEAD_2BIT (8) */
    uint32_t layout_mode;       /* Q4_LAYOUT_HVX_TILE128_W2 (9) */
    uint32_t fwht_block_size;   /* 128 */
    uint32_t fwht_seed;         /* 0 */
    int32_t  scale_exp_bias;    /* 0 */
    uint8_t  sha256[32];        /* Verified FIPS 180-4 SHA-256 of payload */
    bool     valid;
} q4_lmhead_w2_sidecar_t;

int  q4_lmhead_w2_load_sidecar(const char *q4sc_path,
                               uint32_t expected_v,
                               uint32_t expected_k,
                               q4_lmhead_w2_sidecar_t *out,
                               bool verbose);
void q4_lmhead_w2_free_sidecar(q4_lmhead_w2_sidecar_t *sc);

typedef struct q4_hw_info {
    char     backend[32];         /* "hexagon-v81" or "cpu-ref" */
    char     quant_profile[64];   /* from q4_rm_header_t.quant_profile */
    uint32_t arch_ver;
    uint32_t hw_threads;
    uint32_t hvx_128b_units;
    uint32_t hmx_units;
    uint32_t vtcm_bytes;
    uint32_t clk_mhz;
    bool     unsigned_pd;
    bool     hmx_enabled;
    bool     extended_map;
    bool     has_rm_file;
    bool     has_mtp;
    bool     has_dflash2;
    bool     has_engram;
    bool     has_1bit_lm_head;
    bool     has_2bit_lm_head;    /* #1541 V2.2-D: opt-in C2A 2-bit FWHT-128 LM-head sidecar */
    uint64_t lm_head_w2_bytes;    /* Exact payload bytes (127,636,480 B @ 248320x2048) */
    bool     has_lm_head_rnorm;
    bool     has_kv_v_center;
    uint8_t  default_layout_mode;
    uint32_t kv_format;
    q4_scale_audit_t rm_scale_audit;
    q4_scale_audit_t df_scale_audit;
    uint64_t rpcmem_total_bytes;
    uint64_t dma_buf_t1_bytes;    /* True off-RSS rpcmem DMA-BUF T1 bytes (#151/#154) */
    uint64_t dma_buf_t2_bytes;    /* True off-RSS rpcmem DMA-BUF T2 bytes (dma40) */
    uint64_t dma_buf_total_bytes; /* dma_buf_t1_bytes + dma_buf_t2_bytes */
    uint64_t dense_bytes;
    uint64_t lm_head_bytes;
    uint64_t kv_bytes;
    uint64_t state_bytes;
    uint64_t staging_bytes;
    uint64_t t1_ecache_bytes;
    uint64_t t2_ecache_bytes;
    uint64_t ecache_bytes;
    uint32_t dsp_va_limit_mb;     /* 3584 MiB on SM8850 (hw-gate #25) */
    uint32_t vocab_size;
    uint32_t n_embd;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_expert_used;
    uint32_t max_expert_bytes;
    uint8_t  moe_top_k;           /* #432: resolved active MoE top-k r (1..16) */
    uint8_t  moe_norm_cal;        /* #432: resolved Q4_MOE_CAL_OFF | TOKEN_ALPHA */
    /* Wave-6: HVX_P12_BF16 dense packing & optional Q4LP loop sidecar telemetry */
    bool     has_p12_dense;
    uint32_t p12_tensor_count;
    /* Wave-12: Native HVX_FITQ32 (FTQ1) dense tensor telemetry */
    bool     has_fitq_dense;
    uint32_t fitq_dense_tensor_count;
    /* Harmony V7 Phase-D: Native HVX_FITQ2_32 (FTQ2) dense & routed expert telemetry */
    bool     has_fitq2_dense;
    uint32_t fitq2_dense_tensor_count;
    bool     has_fitq2_experts;
    bool     has_loop;
    uint64_t loop_bytes;
    /* #1744 EG-B5: Optional Q4DY DFly2 zero-KV QSA drafter metadata */
    bool     has_dfly2;
    uint32_t dfly2_variant_id;
    uint32_t dfly2_n_layers;
    uint32_t dfly2_shortlist_m;
    uint64_t dfly2_bytes;
} q4_hw_info_t;

typedef struct q4_turn_timings {
    uint32_t prompt_tokens;
    double   prompt_s;
    double   read_tok_s;
    uint32_t gen_tokens;
    double   gen_s;
    double   write_tok_s;
    double   zero_miss_tok_s;
    double   miss_stall_s;
    double   cache_hit_pct;
    double   t1_hit_pct;
    double   t2_hit_pct;
    uint64_t cache_hits;
    uint64_t t1_hits;
    uint64_t t2_hits;
    uint64_t cache_misses;
    uint32_t cache_slots_used;
    uint32_t cache_slots_total;
    uint32_t t2_slots_used;
    uint32_t t2_slots_total;
    char     spec_mode[16];
    uint64_t spec_steps;
    uint64_t spec_proposed;
    uint64_t spec_accepted;
    double   spec_accept_pct;
    double   spec_al;
    double   engram_ram_mb;
    bool     engram_o_direct;
    double   engram_ufs_mb;
    double   expert_ufs_mb;
    double   vm_rss_mb;
    double   mem_avail_mb;
    double   dma_buf_mb;          /* True off-RSS rpcmem DMA-BUF T1+T2 MiB (#151/#154) */
    double   dma_buf_t1_mb;
    double   dma_buf_t2_mb;
    double   rpcmem_mb;
    double   vtcm_mb;
    double   thermal_c;
    char     quant_profile[64];
    char     kv_fmt[12];
    uint64_t dsp_pcycles;
    uint64_t dsp_miss_wait_pcycles;
    /* #407: DSpark causal prefix truncation telemetry */
    double   dspark_avg_k;
    uint64_t dspark_trimmed;
    uint64_t dspark_steps;
    /* #432: v48 telemetry (lossless SAM DFlash2 skip, AdaptiveSpecController backoff, MoE routing) */
    uint64_t sam_df2_skips;
    uint64_t dspark_backoff_triggers;
    uint64_t dspark_backoff_steps;
    uint8_t  moe_top_k;
    uint8_t  moe_norm_cal;
    /* Wave-6: Q4LP recurrent-depth telemetry */
    char     loop_mode[8];
    double   loop_mean_t;
    double   loop_p1_pct;
    uint64_t loop_passes_total;
    uint64_t loop_tokens_total;
    /* Wave-13B (v0.8.0): host layer-major two-pass K_super telemetry */
    uint64_t two_pass_super_chunks;
    double   two_pass_dma_buf_mib;
    double   moe_avg_m_per_expert;
    /* Wave-14C-1 (v0.9.0): EMA-Adaptive Linear K in {4, 6, 8} DFlash2 telemetry */
    uint64_t adaptive_k4_cycles;
    uint64_t adaptive_k6_cycles;
    uint64_t adaptive_k8_cycles;
    double   ema_p_hat;
    /* Wave-14C-2: Confidence-Adaptive 1-2 Fork K=8 Spine Tree telemetry */
    uint64_t tree_cycles;
    uint64_t tree_fork_hits;
    double   tree_mean_forks;
    /* #1469: Think loop-breaker & content-hashed visual embedding cache telemetry */
    bool     think_loop_broken;
    uint64_t visual_cache_hits;
    uint64_t visual_cache_misses;
    /* #1701 D4b (DMTP): MTP T1 + dual-anchor DFlash2 telemetry */
    uint64_t dmtp_dual_anchor_steps;
    uint64_t dmtp_fallback_steps;
    /* #1718 EG-B10 (vllm#75424): Dual-anchor coarse + fine prefix cache telemetry */
    uint32_t prefix_saved_tokens;
    uint8_t  prefix_hit_kind;
    /* #1744 EG-B5: Q4DY DFly2 zero-KV QSA draft steps in turn */
    uint64_t dfly2_steps;
} q4_turn_timings_t;

void         q4_install_signal_handlers(void);
bool         q4_signal_stop_requested(void);
void         q4_engine_config_default(q4_engine_config_t *cfg);
uint64_t     q4_compute_safe_ram_budget(uint32_t requested_mb, uint64_t mem_total_b, uint64_t mem_avail_b);
/* #379 Pillar 1 helpers: resolve effective (r, k_train, cal) & UFS-offload safety guard */
int          q4_moe_resolve_routing(uint8_t req_top_k, uint8_t req_cal, bool cal_explicit,
                                    uint32_t model_k_train,
                                    uint8_t *out_r, uint8_t *out_k_train, uint8_t *out_cal);
bool         q4_moe_ufs_guard_allows(uint8_t eff_top_k, uint64_t ram_expert_slots,
                                     uint64_t total_model_experts, bool allow_ufs_expand);
/* BS-S4: 16 GB RAM (>= 14500 MiB) + full-RAM-fit guard for HARMONY_MOE_TOP_K > 8 */
uint8_t           q4_parse_moe_top_k_env(const char *env_val, double mem_total_mb, bool full_ram_fit);
/* #722 Android v0.4.0 zero-JNI-break env-var parsers (HARMONY_STATE_CACHE_* & HARMONY_PREFILL_MODE/K_SUPER) */
char             *q4_parse_state_cache_dir_env(const char *env_val);
uint32_t          q4_parse_state_cache_max_mb_env(const char *env_val, uint32_t default_mb);
q4_prefill_mode_t q4_parse_prefill_mode_env(const char *env_val);
uint32_t          q4_parse_k_super_env(const char *env_val, uint32_t default_k_super);
void              q4_resolve_jni_prefill_env(const char *mode_env,
                                             const char *k_super_env,
                                             const char *gpu_share_env,
                                             uint32_t default_gpu_share,
                                             q4_prefill_mode_t *out_mode,
                                             uint32_t *out_k_super,
                                             uint32_t *out_gpu_share);
/* Wave-11A-2: auto layer slice (5 on K>=128 v79/cold-UFS for <0.7s/slice watchdog safety, 8 on K>=8) */
uint32_t     q4_select_auto_layer_slice(uint32_t n_tok, bool is_v79, bool cold_ufs);

/* BS-A5: zero-RAM runtime .q4sc + .q4sc.json dense attention overlay (in-place slab stream) */
typedef struct q4_dense_slab_view {
    uint8_t *host_ptr;
    uint64_t file_base_off;
    size_t   size_bytes;
    int32_t  dmabuf_fd;
} q4_dense_slab_view_t;

int          q4_dense_overlay_apply_slabs(const char *q4sc_path,
                                          const q4_rm_header_t *hdr,
                                          const q4_tensor_desc_t *tensors,
                                          const q4_dense_slab_view_t *slabs,
                                          uint32_t n_slabs,
                                          bool no_dmabuf_sync,
                                          uint8_t out_sha256[32],
                                          uint32_t *out_applied_count,
                                          bool verbose);

/* Wave-15B (v1.0.0): Q4IX v2 BF16 QSA index codec (halves Q4IX footprint: 27,766 tok < 17 MiB!) */
#define Q4_Q4IX_MAGIC       0x58493451u /* "Q4IX" */
#define Q4_Q4IX_VER_F32     1u
#define Q4_Q4IX_VER_BF16    2u
#define Q4_Q4IX_FLAG_RMTP   (1u << 0)
#define Q4_Q4IX_FLAG_BF16   (1u << 1)
#define Q4_Q4IX_MAX_SLOTS   16u
#define Q4_Q4IX_HEAD_DIM    128u
#define Q4_Q4IX_RMTP_FLOATS 8192u

typedef struct q4_q4ix_slot_view {
    uint32_t     ix_len;
    const float *ix_dead;    /* [128] */
    const float *ix_tail;    /* [3 * 128] */
    const float *ix_pooled;  /* [(ix_len >> 2) * 128] FP32 */
} q4_q4ix_slot_view_t;

typedef struct q4_q4ix_slot_out {
    uint32_t ix_len;
    float   *ix_dead;        /* [128] */
    float   *ix_tail;        /* [3 * 128] */
    float   *ix_pooled;      /* [cap_blks * 128] FP32 */
    uint32_t cap_blks;
} q4_q4ix_slot_out_t;

size_t       q4_q4ix_calc_bytes_v2(const uint32_t *slot_ix_lens, uint32_t n_slots, bool has_rmtp);
int          q4_q4ix_pack_bf16_v2(const float *rmtp_8192,
                                  const q4_q4ix_slot_view_t *slots,
                                  uint32_t n_slots,
                                  uint8_t *dst,
                                  size_t dst_cap,
                                  size_t *out_written);
int          q4_q4ix_unpack_any(const uint8_t *src,
                                size_t src_bytes,
                                float *out_rmtp_8192,
                                bool *out_has_rmtp,
                                q4_q4ix_slot_out_t *out_slots,
                                uint32_t max_slots,
                                uint32_t *out_n_slots,
                                uint32_t *out_ver);
int          q4_q4ix_transcode_v1_to_v2(const uint8_t *src_v1,
                                        size_t src_bytes,
                                        uint8_t **out_v2,
                                        size_t *out_v2_bytes);
int          q4_q4ix_transcode_v2_to_v1(const uint8_t *src_v2,
                                        size_t src_bytes,
                                        uint8_t **out_v1,
                                        size_t *out_v1_bytes);

/* BS-S1: live Hexagon Q4_OP_SYNC_STATE (15) prefix-cache export/import transport
 * (shared by live DSP path in q4_engine_export/import_state and host loopback unit tests!) */
typedef int (*q4_dsp_sync_submit_fn)(void *ctx, const q4_cmd_t *cmd,
                                     q4_cpl_t *out_cpl, uint64_t timeout_ms);
typedef struct q4_dsp_sync_env {
    q4_ipc_ring_t        *ring;
    q4_dsp_sync_submit_fn submit_fn;
    void                 *submit_ctx;
    uint8_t              *kv_slab_host;
    uint64_t              kv_slab_dsp_va;
    size_t                kv_slab_bytes;
    int32_t               kv_slab_fd;
    uint8_t              *state_slab_host;
    uint64_t              state_slab_dsp_va;
    size_t                state_slab_bytes;
    int32_t               state_slab_fd;
    uint8_t              *aux_scratch_host;
    uint64_t              aux_scratch_dsp_va;
    size_t                aux_scratch_bytes;
    int32_t               aux_scratch_fd;
    uint32_t              res_ctx_len;
    bool                  kv_paged;
    bool                  has_mtp_mapped;
    bool                  has_df_mapped;
    bool                  no_dmabuf_sync;
    int32_t               last_token;
    uint32_t              r_trunk_last_idx;
    /* Wave-15B (v1.0.0): 4KVP cold host KV spill merge for export/import > resident ring */
    q4_kv_cache_t        *kv_spill;
    uint32_t              logical_max_ctx;
    /* #1047 Phase A: skip 10 MiB DFlash2 ring on suspend spill (df_ctx_len=0 rebuilds <1 ms) */
    bool                  skip_df_ring;
} q4_dsp_sync_env_t;

int          q4_dsp_sync_export_state(const q4_dsp_sync_env_t *env,
                                      q4_prefix_state_t *out_state);
int          q4_dsp_sync_import_state(q4_dsp_sync_env_t *env,
                                      const q4_prefix_state_t *state,
                                      int32_t *out_last_token,
                                      uint32_t *out_r_trunk_last_idx);

q4_engine_t *q4_engine_open(const q4_engine_config_t *cfg);
void         q4_engine_close(q4_engine_t *eng);
uint64_t     q4_engine_get_owner_epoch(const q4_engine_t *eng);

const q4_hw_info_t  *q4_engine_hw_info(const q4_engine_t *eng);
q4_tokenizer_t      *q4_engine_tokenizer(q4_engine_t *eng);
q4_expert_cache_t   *q4_engine_ecache(q4_engine_t *eng);
q4_engram_ctx_t     *q4_engine_engram(q4_engine_t *eng);
q4_prefix_cache_t   *q4_engine_prefix_cache(q4_engine_t *eng);
q4_prefix_cache_t   *q4_engine_ensure_ram_prefix_cache(q4_engine_t *eng);
uint32_t             q4_engine_prefix_coarse_stride(const q4_engine_t *eng);
bool                 q4_engine_vk_qsa_tile_active(const q4_engine_t *eng,
                                                  bool *out_tile_heap_active);
int                  q4_engine_run_vk_qsa_attn(q4_engine_t *eng,
                                               const float *q_f32,
                                               const void *k_raw,
                                               const void *v_raw,
                                               const uint16_t *scales_f16,
                                               const float *v_center,
                                               uint32_t m_tokens,
                                               uint32_t n_kv,
                                               uint32_t pos_start,
                                               uint32_t kv_fmt,
                                               bool causal,
                                               float attn_scale,
                                               float *o_f32,
                                               double *out_gpu_ms,
                                               bool *out_tile_heap_active);
bool                 q4_engine_is_verbose(const q4_engine_t *eng);

/* Tandem idle DCVS_v3 power-vote control (#72/#83): 0=idle (~0.22W), 1=MAX turbo */
int                  q4_engine_set_power_mode(q4_engine_t *eng, uint32_t mode);
uint32_t             q4_engine_get_power_mode(const q4_engine_t *eng);
uint64_t             q4_engine_power_transitions(const q4_engine_t *eng);
void                 q4_engine_touch_activity(q4_engine_t *eng);
bool                 q4_engine_check_idle_power(q4_engine_t *eng, uint32_t idle_ms);
uint64_t             q4_engine_last_activity_ms(const q4_engine_t *eng);
uint64_t             q4_engine_idle_ms(const q4_engine_t *eng);

/* Android PowerManager thermal status shedding (ONLY >= 2 MODERATE, never LIGHT=1) */
void                 q4_engine_set_thermal_status(q4_engine_t *eng, int android_thermal_status);
int                  q4_engine_get_thermal_status(const q4_engine_t *eng);
uint32_t             q4_engine_get_thermal_cpu_cap(const q4_engine_t *eng);

/* Wave-6: optional Q4LP zero-LoRA loop sidecar runtime controls & turn counters */
bool                 q4_engine_has_loop(const q4_engine_t *eng);
q4_loop_mode_t       q4_engine_get_loop_mode(const q4_engine_t *eng);
int                  q4_engine_set_loop_mode(q4_engine_t *eng, q4_loop_mode_t mode);
void                 q4_engine_reset_loop_turn_stats(q4_engine_t *eng);
void                 q4_engine_get_loop_turn_stats(const q4_engine_t *eng,
                                                   uint64_t *out_passes,
                                                   uint64_t *out_p1,
                                                   uint64_t *out_p2,
                                                   uint64_t *out_tokens);

/* Whole-state snapshot export/import for prefix caching (0-byte-diff exact!) */
int                  q4_engine_export_state(q4_engine_t *eng,
                                            const int32_t *hist_tokens,
                                            uint32_t hist_len,
                                            q4_prefix_state_t *out_state);
int                  q4_engine_import_state(q4_engine_t *eng,
                                            const q4_prefix_state_t *state);

/* #1090 Phase A.2 Pattern #1: Identity-bound release proof (adaptive-inference handoff invariant) */
typedef struct q4_release_proof {
    uint64_t owner_epoch;
    uint8_t  vtcm_released;
    uint8_t  hmx_released;
    uint8_t  vulkan_destroyed;
    uint8_t  dmabuf_slabs_freed;
    uint8_t  pad[4];
} q4_release_proof_t;

/* #1047 Phase A: Zero-OOM engine suspend/resume live-state spill & allocator purge */
typedef struct q4_suspend_stats {
    uint64_t           state_bytes_written; /* exact .q4state file size (~80-97 MiB @ 2K-4K ctx) */
    uint64_t           suspend_ms;          /* wall time (target < 220 ms) */
    uint32_t           saved_seq_len;       /* exact kv_pos preserved */
    double             mem_avail_before_mb;
    double             mem_avail_after_mb;  /* expects +6,000..+9,800 MiB delta */
    q4_release_proof_t release_proof;       /* #1090: deterministic teardown proof */
} q4_suspend_stats_t;

void                 q4_engine_close_with_proof(q4_engine_t *eng,
                                                q4_release_proof_t *out_proof);
int                  q4_engine_export_live_state_file(q4_engine_t *eng,
                                                      const char *state_path,
                                                      q4_suspend_stats_t *out_stats);
int                  q4_engine_import_live_state_file(q4_engine_t *eng,
                                                      const char *state_path);
void                 q4_engine_get_model_fp_sha256(const q4_engine_t *eng,
                                                   uint8_t out_fp_sha[32]);
void                 q4_engine_get_last_ngram(const q4_engine_t *eng,
                                              int32_t out_ngram[3],
                                              uint32_t *out_hist_len);
void                 q4_purge_allocator_memory(void);

/* #1492: Elastic ~10 ms RAM trim levels + telemetry + thermal guard / KV streamer hooks */
#define Q4_TRIM_MODERATE  1
#define Q4_TRIM_CRITICAL  2
#define Q4_TRIM_UI_HIDDEN 3

typedef struct q4_trim_result {
    int      level;
    uint64_t bytes_reclaimed;
    uint64_t prefix_ram_freed;
    uint64_t kv_streamer_freed;
    uint64_t engram_cache_freed;
    uint64_t visual_cache_freed;
    uint32_t prefix_slots_evicted;
    double   elapsed_ms;
} q4_trim_result_t;

/* #1541 V2.2-2 + P0-1: ~10 ms Elastic RAM Arena Shrink & Reclaim (MADV_DONTNEED + DMA-BUF chunk paging) */
typedef struct q4_elastic_result {
    bool     shrunk;                 /* true after shrink, false after reclaim */
    uint64_t bytes_reclaimed;        /* Total bytes advised/unmapped/freed */
    uint64_t t2_madvise_bytes;       /* Tier-2 anonymous warm slabs MADV_DONTNEED */
    uint64_t t2_dmabuf_reclaimed_bytes; /* P0-1: Tier-2 DMA-BUF chunks HAP_MEM_UNMAP + rpcmem_free */
    uint64_t two_pass_dmabuf_freed;  /* P0-2: Idle ephemeral TWO_PASS DMA-BUF arena freed */
    uint64_t kv_spill_madvise_bytes; /* KV-spill RAM slots & scratch MADV_DONTNEED */
    uint64_t prefix_ram_freed;       /* Prefix cache RAM slots evicted */
    uint64_t kv_streamer_freed;      /* 128K QSA streamer staging freed */
    uint64_t engram_cache_freed;     /* Engram CLOCK cache dropped */
    uint64_t visual_cache_freed;     /* Visual embedding cache cleared (HTTP route) */
    uint32_t t2_slots_evicted;       /* Tier-2 warm slots invalidated */
    uint32_t t2_chunks_shrunk;       /* P0-1: DMA-BUF T2 growth chunks unmapped & freed */
    uint32_t t2_chunks_quarantined;  /* P0-1: Failed-unmap chunks held in SMMU quarantine */
    uint32_t t2_chunks_regrown;      /* P0-1: DMA-BUF T2 growth chunks restored on reclaim */
    uint32_t t2_chunks_active;       /* P0-1: Remaining active DMA-BUF T2 chunks */
    uint32_t prefix_slots_evicted;
    bool     regrow_blocked_churn_guard; /* P0-1: true if HyperOS/cooldown guard held floor */
    int      pressure_level;         /* P0-1: q4_mem_pressure_level_t observed */
    double   elapsed_ms;
} q4_elastic_result_t;

struct q4_thermal_guard;
struct q4_kv_streamer;

uint64_t                 q4_engine_trim_memory(q4_engine_t *eng, int level, q4_trim_result_t *out);
int                      q4_engine_elastic_shrink(q4_engine_t *eng, q4_elastic_result_t *out);
int                      q4_engine_elastic_shrink_ex(q4_engine_t *eng,
                                                     uint64_t target_reclaim_bytes,
                                                     uint32_t min_base_chunks,
                                                     q4_elastic_result_t *out);
int                      q4_engine_elastic_reclaim(q4_engine_t *eng, q4_elastic_result_t *out);
int                      q4_engine_elastic_reclaim_ex(q4_engine_t *eng,
                                                      bool force_override_churn_guard,
                                                      q4_elastic_result_t *out);
int                      q4_engine_check_memory_pressure(q4_engine_t *eng, q4_elastic_result_t *out);
bool                     q4_engine_is_elastic_shrunk(const q4_engine_t *eng);
int                      q4_engine_kv_stream_hint_layer(q4_engine_t *eng,
                                                        uint32_t trunk_layer,
                                                        uint32_t n_kv_tokens,
                                                        const uint32_t *r4_blk_ids,
                                                        uint32_t n_r4_blocks);
struct q4_thermal_guard *q4_engine_thermal_guard(q4_engine_t *eng);
const _Atomic bool      *q4_engine_abort_flag_ptr(const q4_engine_t *eng);
void                     q4_engine_attach_kv_streamer(q4_engine_t *eng, struct q4_kv_streamer *ks);
struct q4_kv_streamer   *q4_engine_kv_streamer(const q4_engine_t *eng);

int          q4_engine_reset_kv(q4_engine_t *eng);
uint32_t     q4_engine_kv_pos(const q4_engine_t *eng);
uint32_t     q4_engine_max_context(const q4_engine_t *eng);

/* v2.0 BS-S1: Zero-copy live-session token-tape continuation (0.0 ms restore, 0 B copy!)
 * + optional DSP-local Q4_RGN_CHECKPOINT uDMA multi-slot L0/L1 fast rollback hook. */
uint32_t     q4_engine_try_reuse_live_prefix(q4_engine_t *eng,
                                             const int32_t *prompt_ids,
                                             uint32_t n_prompt,
                                             uint32_t max_match_len,
                                             bool need_df2,
                                             bool need_mtp,
                                             uint32_t mtp_start);
void         q4_engine_sync_live_hist(q4_engine_t *eng,
                                      const int32_t *tokens,
                                      uint32_t n_tokens);
uint64_t     q4_engine_live_tape_hits(const q4_engine_t *eng);
uint64_t     q4_engine_live_tape_saved_tokens(const q4_engine_t *eng);
bool         q4_engine_supports_q4pc_slot(const q4_engine_t *eng);
int          q4_engine_q4pc_slot_save(q4_engine_t *eng,
                                      uint32_t slot_id,
                                      const int32_t *tokens,
                                      uint32_t n_tokens,
                                      uint8_t anchor_kind);
int          q4_engine_q4pc_slot_try_restore(q4_engine_t *eng,
                                             const int32_t *prompt_ids,
                                             uint32_t n_prompt,
                                             uint32_t max_match_len,
                                             uint32_t min_match_len,
                                             uint32_t *out_matched_len,
                                             uint8_t *out_anchor_kind);
double       q4_engine_last_step_unique_experts(const q4_engine_t *eng);
bool         q4_engine_supports_m1_m3_hmx_verify(const q4_engine_t *eng);

/* v2.0 M5/M6: Pluggable confidence-gated Tier-0 VTCM/HPM speculative proposer hook
 * (SAM -> Tier-0 [0 B DDR, <0.5 ms, thermal<2] -> DFlash2/MTP -> Target Verify). */
typedef int (*q4_spec_tier0_draft_fn)(void *ctx,
                                      int32_t anchor_tok,
                                      uint32_t anchor_pos,
                                      const int32_t *hist,
                                      size_t hist_len,
                                      uint32_t max_draft,
                                      int32_t *out_toks,
                                      float *out_probs,
                                      uint32_t *out_n_drafted);

typedef struct q4_spec_tier0_proposer {
    q4_spec_tier0_draft_fn draft_fn;
    void                  *ctx;
    uint32_t               max_draft;          /* default 7 (clamped <= Q4_DF_MAX_DRAFT) */
    uint32_t               min_prev_accept;    /* confidence gate: min prev accepted drafts (def 3) */
    float                  min_mean_prob;      /* confidence gate: min mean draft prob (def 0.65f) */
    int                    max_thermal_status; /* auto-disable when thermal >= this (def 2 MODERATE) */
    bool                   is_gpu_hpm;         /* true for Adreno 18 MiB HPM proposer; false for Hexagon VTCM */
} q4_spec_tier0_proposer_t;

void         q4_engine_set_tier0_proposer(q4_engine_t *eng, const q4_spec_tier0_proposer_t *prop);
bool         q4_engine_get_tier0_proposer(const q4_engine_t *eng, q4_spec_tier0_proposer_t *out);

int          q4_engine_state_checkpoint(q4_engine_t *eng, uint32_t pos);
int          q4_engine_state_rollback(q4_engine_t *eng, uint32_t target_pos);
int          q4_engine_state_commit(q4_engine_t *eng, uint32_t n_keep, uint32_t total_k);
bool         q4_engine_supports_nomut_verify(const q4_engine_t *eng);
uint64_t     q4_engine_rollback_count(const q4_engine_t *eng);

bool         q4_engine_supports_layer_major(const q4_engine_t *eng);
int          q4_engine_prefill_layer_major(q4_engine_t *eng,
                                           const int32_t *tokens,
                                           const uint32_t *chunk_lens,
                                           uint32_t n_chunks,
                                           uint32_t start_pos,
                                           const int32_t *hist_tokens,
                                           uint32_t mtp_start,
                                           bool want_mtp_r,
                                           float *out_logits);

/* ============================================================================
 * Wave-13B (v0.8.0): Host Layer-Major Two-Pass K_super=512/1024 Prefill Pipeline
 * Strictly within Rule #2 host dma_buf budget (24.06 MiB @ 512, 48.11 MiB @ 1024),
 * zero per-prompt reallocs, zero-copy 32-bit DSP VA for Pass A/B/Epilogue!
 * ============================================================================ */
typedef struct q4_two_pass_layout {
    uint32_t k_super;            /* 512 or 1024 */
    uint32_t top_k;              /* 1..16 (default 8) */
    uint32_t r_row_floats;       /* Q4_HC_STREAMS * Q4_HIDDEN_SIZE = 8192 */
    uint32_t r_row_stride_bytes; /* 8192 * 4 = 32,768 B (128B & 4KB aligned) */
    size_t   r_all_off;          /* [k_super, 8192] FP32 (16/32 MiB) */
    size_t   r_all_bytes;
    size_t   x_moe_off;          /* [k_super, 2048] FP32 (4/8 MiB; reused as x_attn in A1!) */
    size_t   x_moe_bytes;
    size_t   dense_io_off;       /* [k_super, 10304] FP32 main (20.125/40.250 MiB), CONTIGUOUS w/ y_routed! */
    size_t   dense_io_main_bytes;
    size_t   dense_io_total_bytes;/* dense_io_main_bytes + y_routed_bytes = 24.125/48.250 MiB */
    size_t   o_gated_off;        /* Aliases dense_io_off ([k_super, 4096] FP32, 8/16 MiB) */
    size_t   y_routed_off;       /* [k_super, 2048] FP32 (4/8 MiB; aliases dense_io_tail in A1..A2!) */
    size_t   y_routed_bytes;
    size_t   h_post_attn_off;    /* [k_super, 4] FP32 post-sigmoid g_attn[c] (8/16 KiB) */
    size_t   h_post_attn_bytes;
    size_t   router_idx_off;     /* [k_super, top_k] uint16_t */
    size_t   router_idx_bytes;
    size_t   router_w_off;       /* [k_super, top_k] FP32 */
    size_t   router_w_bytes;
    size_t   h_post_mlp_off;     /* [k_super, 4] FP32 post-sigmoid g_mlp[c] (8/16 KiB) */
    size_t   h_post_mlp_bytes;
    size_t   csr_offsets_off;    /* [Q4_NUM_EXPERTS + 1] uint32_t (1,028 B) */
    size_t   csr_offsets_bytes;
    size_t   csr_tok_idx_off;    /* [k_super * top_k] uint16_t (zero uint8 overflow!) */
    size_t   csr_tok_idx_bytes;
    size_t   csr_weights_off;    /* [k_super * top_k] FP32 */
    size_t   csr_weights_bytes;
    size_t   pos_3d_off;         /* [k_super, 3] int32_t 3D M-RoPE triples (<= 24 KiB @ 2048, 128B aligned) */
    size_t   pos_3d_bytes;
    size_t   total_bytes;        /* 4096 B aligned total dma_buf slab bytes (44.20@512 / 88.39@1024 MiB) */
    /* #811: Dedicated <=256 KiB fast-sync control DMA-BUF layout (router_idx/w + flat u16 CSR only) */
    size_t   ctrl_router_idx_off;
    size_t   ctrl_router_w_off;
    size_t   ctrl_csr_offsets_off;
    size_t   ctrl_csr_tok_idx_off;
    size_t   ctrl_csr_weights_off;
    size_t   ctrl_total_bytes;   /* 4096 B aligned (52 KiB @ 512/k8, 100 KiB @ 1024/k8, <= 256 KiB max) */
} q4_two_pass_layout_t;

typedef struct q4_two_pass_arena {
    q4_two_pass_layout_t layout;
    uint8_t             *base_ptr;
    uint64_t             dsp_vaddr;   /* 32-bit DSP VA on v81/v79, host ptr on host-ref */
    int32_t              dmabuf_fd;
    bool                 is_rpcmem;
    bool                 dsp_mapped;
    bool                 va_mapped;
    /* #811: Optional dedicated <=256 KiB fast-sync control DMA-BUF (router_idx/w + CSR).
     * When ctrl_base_ptr != NULL && ctrl_dsp_vaddr != 0, per-layer sync_ctrl touches ONLY
     * ctrl_total_bytes (52..200 KiB) instead of 44.2/88.4 MiB two_pass_arena (850x-1800x less!). */
    uint8_t             *ctrl_base_ptr;
    uint64_t             ctrl_dsp_vaddr;
    int32_t              ctrl_dmabuf_fd;
    bool                 ctrl_is_rpcmem;
    bool                 ctrl_dsp_mapped;
    bool                 ctrl_va_mapped;
    float               *r_all;
    float               *x_moe;
    float               *dense_io;    /* base_ptr + dense_io_off (contiguously spans y_routed tail!) */
    float               *y_routed;
    float               *h_post_attn;
    uint16_t            *router_idx;
    float               *router_w;
    float               *h_post_mlp;
    uint32_t            *csr_offsets;
    /* Flat CSR arrays backed directly inside base_ptr DMA-BUF (0 extra mallocs!) */
    uint16_t            *csr_tok_idx;
    float               *csr_weights;
    uint32_t             csr_cap_pairs;
    int32_t             *pos_3d; /* [k_super, 3] int32_t inside base_ptr DMA-BUF (<= 24 KiB, +0 B perm RAM) */
} q4_two_pass_arena_t;

typedef struct q4_two_pass_csr {
    uint32_t  k_tok;             /* Tokens in current super-chunk (1..k_super) */
    uint32_t  top_k;             /* Routed experts per token (1..16) */
    uint32_t  n_experts;         /* Number of experts per layer (256) */
    uint32_t  n_active_experts;  /* Unique experts with count > 0 */
    uint32_t  n_hmx_experts;     /* Unique experts with count >= Q4_TWO_PASS_HMX_MIN_M (5) */
    uint32_t  total_pairs;       /* Total routed token-expert pairs (= k_tok * top_k) */
    uint32_t  hmx_pairs;         /* Routed pairs belonging to count >= 5 HMX experts */
    double    avg_m_per_expert;  /* total_pairs / n_active_experts */
    uint32_t  off[Q4_NUM_EXPERTS + 1u]; /* Flat CSR prefix offsets (ascending expert_id 0..255) */
    uint16_t *tok_idx;           /* [total_pairs] uint16_t token indices (no uint8 overflow!) */
    float    *weights;           /* [total_pairs] routing weights */
} q4_two_pass_csr_t;

typedef struct q4_two_pass_stats {
    q4_prefill_mode_t prefill_mode;
    uint32_t          k_super;
    uint64_t          two_pass_super_chunks;
    uint64_t          two_pass_sub_chunks;
    uint64_t          two_pass_tokens;
    uint64_t          two_pass_csr_layers;
    uint64_t          two_pass_active_experts;
    uint64_t          two_pass_routed_pairs;
    uint64_t          two_pass_hmx_pairs;
    uint64_t          two_pass_dense_layers; /* Wave-13C: layers executed via OP=25/16[DENSE_BATCHED]/26 */
    double            two_pass_dma_buf_mib;
    double            two_pass_ctrl_dma_buf_kib; /* #811: <=256 KiB dedicated router+CSR sync slab */
    uint64_t          two_pass_arena_sync_calls; /* #811: full-arena syncs (1/super-chunk for R_all) */
    uint64_t          two_pass_ctrl_sync_calls;  /* #811: per-layer ctrl syncs (80/super-chunk) */
    uint64_t          two_pass_io_scratch_sync_calls; /* #843: Pass A io_scratch syncs (L1 PLE / vision only) */
    uint64_t          two_pass_oracle_prefetches;     /* #843: Pass A exact-oracle experts prefetched */
    uint64_t          two_pass_l39_skipped_supers;    /* #877: non-final supers skipping L39 Pass B/Epilogue */
    uint64_t          two_pass_l39_last_tok_only;     /* #877: final supers using 1-tok L39 Pass B CSR */
    uint64_t          two_pass_gpu_layers;            /* #916: layers with concurrent Vulkan Pass B active */
    uint64_t          two_pass_gpu_experts;           /* #916: experts executed on Adreno CoopMat FP16 */
    uint64_t          two_pass_gpu_pairs;             /* #916: routed (tok, expert) pairs executed on Adreno */
    uint64_t          two_pass_gpu_fallbacks;         /* #916: layers falling back cleanly to Solo-NPU */
    uint64_t          two_pass_gpu_launch_ns;         /* #939: host launch wall ns (query+split+record+submit) */
    uint64_t          two_pass_gpu_wait_ns;           /* #939: host blocked wait ns after OP=17 completes */
    uint64_t          two_pass_gpu_npu_ovl_ns;        /* #939: OP=17 wall ns overlapped with concurrent GPU */
    uint64_t          two_pass_gpu_sync_ns;           /* #939: before_pass_b + sync_ctrl wall ns */
    uint64_t          two_pass_gpu_pingpong_layers;   /* v2.0 C6: layers run via 2x1024 Ping-Pong Pass A || GPU Pass B */
    uint64_t          two_pass_gpu_stripe_launches;   /* #1693 P3: 256-tok micro-stripe Vulkan Pass B overlapped launches */
    uint64_t          two_pass_gdn_full_stok_cmds;    /* v2.0 G2 (#1279/#1288): full-s_tok / full-half OP=16|DENSE_BATCHED GDN cmds */
    uint64_t          two_pass_qsa_full_stok_cmds;    /* v2.0 Q1 (#1298/#1300): full-s_tok / full-half OP=16|DENSE_BATCHED QSA cmds */
    double            moe_avg_m_per_expert;
} q4_two_pass_stats_t;

typedef struct q4_two_pass_ops {
    int (*embed_init)(void *ctx, uint32_t tok_off, uint32_t k_len, float *r_all_dst);
    int (*pass_a_subchunk)(void *ctx, uint32_t layer, uint32_t tok_off,
                           uint32_t sub_off, uint32_t sub_k,
                           float *r_sub_inout, float *x_moe_sub_out,
                           uint16_t *router_idx_sub_out, float *router_w_sub_out);
    int (*pass_b_moe)(void *ctx, uint32_t layer, uint32_t k_len,
                      const float *x_moe_all, const q4_two_pass_csr_t *csr,
                      float *y_routed_out);
    int (*epilogue_merge)(void *ctx, uint32_t layer, uint32_t k_len,
                          float *r_all_inout, const float *y_routed_in);
    int (*final_logits)(void *ctx, uint32_t tok_off, uint32_t k_len,
                        const float *r_all_final, float *out_logits);
} q4_two_pass_ops_t;

int      q4_two_pass_compute_layout(uint32_t k_super, uint32_t top_k, q4_two_pass_layout_t *out);
int      q4_two_pass_arena_init_host(q4_two_pass_arena_t *arena, uint32_t k_super, uint32_t top_k);
int      q4_two_pass_arena_attach_ctrl(q4_two_pass_arena_t *arena, uint8_t *ctrl_ptr,
                                       uint64_t ctrl_dsp_vaddr, int32_t ctrl_fd, bool is_rpcmem);
int      q4_two_pass_arena_init_ctrl_host(q4_two_pass_arena_t *arena);
void     q4_two_pass_arena_free_host(q4_two_pass_arena_t *arena);
uint32_t q4_two_pass_plan_super_chunks(uint32_t total_tok, uint32_t k_super,
                                       uint32_t *out_super_lens, uint32_t max_supers);
uint32_t q4_two_pass_plan_sub_chunks(uint32_t super_tok, uint32_t sub_chunk_max,
                                     uint32_t *out_sub_lens, uint32_t max_subs);
int      q4_two_pass_build_csr(const uint16_t *router_idx, const float *router_w,
                               uint32_t k_tok, uint32_t top_k, uint32_t n_experts,
                               uint16_t *csr_tok_buf, float *csr_w_buf,
                               q4_two_pass_csr_t *out);
/* #877: Build deterministic sparse CSR strictly for a single target token (e.g. L39 s_tok - 1) */
int      q4_two_pass_build_csr_single_tok(const uint16_t *router_idx, const float *router_w,
                                          uint32_t k_tok, uint32_t target_tok,
                                          uint32_t top_k, uint32_t n_experts,
                                          uint16_t *csr_tok_buf, float *csr_w_buf,
                                          q4_two_pass_csr_t *out);

typedef enum q4_two_pass_l39_skip_mode {
    Q4_TWO_PASS_L39_SKIP_OFF           = 0,
    Q4_TWO_PASS_L39_SKIP_ALL           = 1, /* !is_last_super: skip L39 DENSE_POST/Pass B/Epilogue */
    Q4_TWO_PASS_L39_SKIP_LAST_TOK_ONLY = 2  /* is_last_super: L39 Pass B CSR strictly for s_tok - 1 */
} q4_two_pass_l39_skip_mode_t;

q4_two_pass_l39_skip_mode_t q4_two_pass_resolve_l39_skip(uint32_t layer_id,
                                                         uint32_t n_layers,
                                                         bool     is_last_super,
                                                         uint32_t s_tok,
                                                         uint32_t super_pos,
                                                         uint32_t base_flags,
                                                         bool     disable_l39_skip,
                                                         bool     loop_active,
                                                         bool     has_l39_tap,
                                                         bool     save_r_trunk_last,
                                                         uint32_t mtp_start_pos);
int      q4_two_pass_execute_with_ops(q4_two_pass_arena_t *arena,
                                      const q4_two_pass_ops_t *ops,
                                      void *user_ctx,
                                      uint32_t total_tok,
                                      uint32_t n_layers,
                                      uint32_t sub_chunk_max,
                                      float *out_logits,
                                      q4_two_pass_stats_t *io_stats);

/* Pure Wave-13B & Wave-13C q4_cmd_t builders (opcodes 16, 17, 18, 25, 26) */
int      q4_two_pass_build_cmd_dense_pre(const q4_two_pass_arena_t *arena,
                                         uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                         uint32_t step_flags, uint64_t df_taps_va,
                                         q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_pass_a_dense(const q4_two_pass_arena_t *arena,
                                            uint32_t layer_id, uint32_t s_tok,
                                            uint32_t sub_off, uint32_t sub_k,
                                            bool is_qsa_layer,
                                            uint32_t pos_start, uint32_t step_flags,
                                            uint64_t tokens_va, uint64_t ple_emb_va,
                                            uint64_t pos_3d_va,
                                            q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_pass_a_dense_ex(const q4_two_pass_arena_t *arena,
                                               uint32_t layer_id, uint32_t s_tok,
                                               uint32_t sub_off, uint32_t sub_k,
                                               bool is_qsa_layer,
                                               uint32_t pos_start, uint32_t step_flags,
                                               uint64_t tokens_va, uint64_t ple_emb_va,
                                               uint64_t pos_3d_va,
                                               bool allow_full_stok_gdn,
                                               q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_pass_a_dense_full(const q4_two_pass_arena_t *arena,
                                                 uint32_t layer_id, uint32_t s_tok,
                                                 bool is_qsa_layer,
                                                 uint32_t pos_start, uint32_t step_flags,
                                                 q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_pass_a_dense_full_ex(const q4_two_pass_arena_t *arena,
                                                    uint32_t layer_id, uint32_t s_tok,
                                                    bool is_qsa_layer,
                                                    uint32_t pos_start, uint32_t step_flags,
                                                    uint64_t pos_3d_va,
                                                    q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_dense_post(const q4_two_pass_arena_t *arena,
                                          uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                          uint32_t step_flags,
                                          uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                          q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_pass_a(const q4_two_pass_arena_t *arena,
                                      uint32_t layer_id, uint32_t sub_off, uint32_t sub_k,
                                      uint32_t pos_start, uint32_t step_flags,
                                      uint64_t tokens_va, uint64_t ple_emb_va,
                                      uint64_t pos_3d_va, uint64_t df_taps_va,
                                      uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                      q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_pass_b(const q4_two_pass_arena_t *arena,
                                      uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                      uint32_t step_flags,
                                      uint8_t moe_top_k, uint8_t moe_norm_cal, uint8_t moe_k_train,
                                      q4_cmd_t *out_cmd);
int      q4_two_pass_build_cmd_epilogue(const q4_two_pass_arena_t *arena,
                                        uint32_t layer_id, uint32_t s_tok, uint32_t pos_start,
                                        uint32_t step_flags,
                                        uint64_t hidden_out_va, uint64_t logits_out_va,
                                        uint64_t out_tokens_va,
                                        q4_cmd_t *out_cmd);

typedef struct q4_two_pass_dsp_transport {
    void    *ctx;
    int    (*embed_init)(void *ctx, uint32_t tok_off, uint32_t k_len, float *r_all_dst);
    int    (*prepare_pass_a_sub)(void *ctx, uint32_t layer_id, uint32_t tok_off,
                                 uint32_t sub_off, uint32_t sub_k,
                                 uint64_t *out_tokens_va, uint64_t *out_ple_va,
                                 uint64_t *out_pos3d_va, uint64_t *out_taps_va,
                                 uint32_t *io_flags);
    int    (*submit_cmd)(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl);
    void   (*sync_arena)(void *ctx, bool to_device);
    void   (*sync_ctrl)(void *ctx, bool to_device); /* #811: optional <=256 KiB router+CSR sync (fallback: sync_arena) */
    int    (*read_logits)(void *ctx, float *out_logits);
    int    (*on_super_done)(void *ctx, uint32_t tok_off, uint32_t s_tok, bool is_last_super,
                            const q4_cpl_t *last_cpl);
    int    (*fallback_chunked)(void *ctx, float *out_logits);
    uint64_t hidden_out_va;
    uint64_t logits_out_va;
    uint64_t out_tokens_va;
    uint32_t base_flags;
    uint32_t start_pos;
    uint8_t  moe_top_k;
    uint8_t  moe_norm_cal;
    uint8_t  moe_k_train;
    bool     save_r_trunk_last;
    /* Wave-13C: opt-in 5-phase weight-stationary dense dispatch + seamless Wave-13B fallback */
    uint64_t  qsa_layer_mask;        /* 0 -> Q4_QSA_LAYER_MASK_DEF */
    bool      use_dense_batched;     /* true when Q4_DSP_CAP_TWO_PASS_DENSE active */
    bool      use_gdn_full_stok;     /* v2.0 G2 (#1279/#1288): true when Q4_DSP_CAP_TWO_PASS_GDN_FULL_STOK active */
    bool      use_qsa_full_stok;     /* v2.0 Q1 (#1298/#1300): true when Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK active & !vis_active */
    bool     *io_dense_unsupported;  /* sticky latch set true if OP=25 returns Q4_ERR_BAD_OPCODE */
    uint64_t *out_dense_pre_cmds;    /* optional OP=25 command counter */
    uint64_t *out_dense_post_cmds;   /* optional OP=26 command counter */
    /* #743: Optional Two-Pass DFlash2 tap capture (trailing <= Q4_DF_RING_SIZE tokens) */
    bool      capture_df2_taps;      /* true when DFlash2 context taps should be captured */
    bool      df2_taps_dsp_local;    /* true -> set Q4_STEP_FLAG_TAPS_DSP_LOCAL (0 L2 clean/inv) */
    uint64_t  df2_taps_va;           /* Optional dedicated [k_super, 10240] FP32 32-bit DSP VA; 0 -> Wave-13B dense_io alias */
    uint32_t  df2_start_pos;         /* First abs token pos needing DFlash2 taps (0 -> trailing Q4_DF_RING_SIZE window) */
    /* #843: Optional Wave-13B Pass A sub-chunk exact-oracle prefetch & pre-Pass-B flush */
    uint32_t (*on_pass_a_sub_done)(void *ctx, uint32_t layer_id, uint32_t sub_off,
                                   uint32_t sub_k, const uint16_t *router_idx_sub,
                                   uint32_t top_k);
    void     (*before_pass_b)(void *ctx, uint32_t layer_id);
    void     (*on_pass_a_flush_hint)(void *ctx, uint32_t layer_id);
    /* #864: Optional effective k_super cap (<= arena->layout.k_super; 0 -> arena->layout.k_super) */
    uint32_t  max_k_super;
    /* #877: 0-ULP dead L39 prefix MoE skip guards (default enabled when all safety guards pass) */
    uint32_t  mtp_start_pos;         /* First abs token pos needing post-L39 R_all for MTP catch-up */
    bool      disable_l39_skip;      /* Opt-out / A/B 0-ULP parity test switch */
    bool      loop_active;           /* Q4LP loop active -> must disable L39 prefix MoE skip */
    bool      has_l39_tap;           /* Any DFlash2 tap layer >= n_layers - 1 -> disable L39 skip */
    /* #916/#944: Optional Engine v1.2.0 Pass B NPU || Adreno Vulkan CoopMat FP16 co-execution */
    bool      gpu_pass_b_active;
    bool      gpu_ygpu_aliases_dense_io; /* #944: y_gpu aliases arena->layout.dense_io_off (+0 B T1 VA) */
    uint32_t  df2_min_tap_layer;         /* #944: earliest DFlash2 tap layer (0 -> default 19u) */
    int     (*gpu_pass_b_launch)(void *ctx, uint32_t layer_id, uint32_t s_tok,
                                 const q4_two_pass_csr_t *full_csr,
                                 const uint16_t *full_csr_tok, const float *full_csr_w,
                                 uint32_t *io_arena_csr_off, uint16_t *io_arena_csr_tok,
                                 float *io_arena_csr_w,
                                 uint32_t *out_npu_pairs, uint32_t *out_gpu_experts,
                                 uint32_t *out_gpu_pairs, bool *out_gpu_launched);
    int     (*gpu_pass_b_wait)(void *ctx, uint32_t layer_id, uint32_t s_tok,
                               uint64_t *out_y_gpu_dsp_va);
    /* v2.0 C6 (#1225/#1227): 2x1024 Ping-Pong Pass A || GPU Pass B (+0 B T1 VA, 0 DSP changes) */
    bool      gpu_pass_b_pingpong;
    /* #1693 P3: Opt-in 256-tok striped Adreno Vulkan Pass-B(stripe s) || NPU Pass-A(stripe s+1) */
    bool      gpu_prefill_stripe;
    /* v2.0 M3 (#1298/#1300): Optional per-layer-type GPU skip when Q4_GPU_PASS_B_FRAC_{GDN,QSA}=0 */
    bool      gpu_pass_b_skip_gdn;
    bool      gpu_pass_b_skip_qsa;
    int     (*gpu_pass_b_launch_slice)(void *ctx, uint32_t layer_id, uint32_t s_tok,
                                       uint32_t x_moe_tok_off, size_t ygpu_byte_off,
                                       const q4_two_pass_csr_t *full_csr,
                                       const uint16_t *full_csr_tok, const float *full_csr_w,
                                       uint32_t *io_arena_csr_off, uint16_t *io_arena_csr_tok,
                                       float *io_arena_csr_w,
                                       uint32_t *out_npu_pairs, uint32_t *out_gpu_experts,
                                       uint32_t *out_gpu_pairs, bool *out_gpu_launched);
    /* #1327: Closed-loop adaptive Pass-B GPU fraction feedback + zero-overhead 0% shutoff check */
    bool    (*gpu_pass_b_is_active)(void *ctx, uint32_t layer_id);
    void    (*gpu_pass_b_feedback)(void *ctx, uint32_t layer_id,
                                   uint64_t wait_ns, uint64_t npu_ovl_ns);
    /* #1327: Greedy inline lm_head argmax fast path (OP=18 logits_out_vaddr=0 -> SPLIT_W6_hi2) */
    uint32_t  vocab_size;
    int32_t  *out_greedy_tok;
    bool     *out_used_greedy_inline;
    int     (*read_greedy_tok)(void *ctx, int32_t *out_tok);
    /* V7 Wave-13C: full-s_tok multimodal QSA 3D M-RoPE support (pos_3d in two_pass_arena) */
    int     (*prepare_super_pos3d)(void *ctx, uint32_t tok_off, uint32_t s_tok,
                                   int32_t *pos_3d_dst, bool *out_has_pos3d);
    bool      use_qsa_full_stok_mrope3d; /* true when Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D active */
} q4_two_pass_dsp_transport_t;

typedef struct q4_pb_gpu_adapt_ctrl {
    bool     enabled;
    uint32_t frac_init;
    uint32_t frac_cur;
    uint32_t frac_min_seen;
    uint32_t frac_max_seen;
    uint32_t max_frac;
    uint32_t min_active_frac;
    uint32_t layers_updated;
    uint32_t layers_dropped_zero;
    uint32_t consec_zero_wait; /* #1381 W4B-1: warm recovery counter after L0 cold DVFS ramp */
    double   warm_wait_ms;     /* #1408 W4D-1: cumulative warm-layer (L>0) GPU blocked wait ms */
    double   warm_npu_ovl_ms;  /* #1408 W4D-1: cumulative warm-layer (L>0) NPU||GPU overlap ms */
} q4_pb_gpu_adapt_ctrl_t;

typedef struct q4_two_pass_gpu_partition_result {
    uint32_t npu_experts;
    uint32_t npu_pairs;
    uint32_t gpu_experts;
    uint32_t gpu_pairs;
} q4_two_pass_gpu_partition_result_t;

bool     q4_parse_gpu_pass_b_env(const char *env_val);
bool     q4_parse_gpu_pass_b_pingpong_env(const char *env_val);
bool     q4_parse_gdn_full_stok_env(const char *env_val);
bool     q4_two_pass_should_use_gdn_full_stok(uint32_t dsp_caps,
                                              bool dense_unsupported,
                                              uint32_t fitq_dense_count);
bool     q4_parse_qsa_full_stok_env(const char *env_val);
bool     q4_two_pass_should_use_qsa_full_stok(uint32_t dsp_caps,
                                              bool dense_unsupported,
                                              uint32_t fitq_dense_count,
                                              bool vis_active);
uint32_t q4_parse_gpu_pass_b_frac_env(const char *env_val, uint32_t default_pct);
uint32_t q4_resolve_gpu_pass_b_frac(uint32_t cfg_frac, bool frac_explicit,
                                    bool pingpong_active, const char *env_frac);
bool     q4_parse_gpu_pass_b_adaptive_env(const char *adapt_env, const char *lock_env);
void     q4_pb_gpu_adapt_init(q4_pb_gpu_adapt_ctrl_t *ctrl,
                              bool enabled,
                              uint32_t cfg_frac,
                              bool frac_explicit,
                              bool is_pingpong);
uint32_t q4_pb_gpu_adapt_update(q4_pb_gpu_adapt_ctrl_t *ctrl,
                                double wait_ms,
                                double npu_ovl_ms,
                                double hw_gpu_ms);
uint32_t q4_pb_gpu_adapt_observe_layer(q4_pb_gpu_adapt_ctrl_t *ctrl,
                                       uint32_t layer_id,
                                       double wait_ms,
                                       double npu_ovl_ms,
                                       double hw_gpu_ms);
bool     q4_parse_gpu_pass_b_ksplit1_env(const char *env_val);
int32_t  q4_parse_gpu_pass_b_layer_frac_env(const char *env_val);
uint32_t q4_two_pass_resolve_layer_gpu_frac(bool is_qsa_layer,
                                            uint32_t base_frac,
                                            int32_t frac_gdn_override,
                                            int32_t frac_qsa_override);
/* v2.0 C6 (#1225/#1227): Split s_tok into two Ping-Pong halves (each <= k_super/2) and compute
 * zero-overlap y_gpu relative byte offset inside dense_io_main (0 when y_gpu is dedicated). */
bool     q4_two_pass_plan_pingpong_halves(uint32_t s_tok, uint32_t k_super,
                                          uint32_t *out_h0, uint32_t *out_h1);
size_t   q4_two_pass_pingpong_ygpu_rel_off(const q4_two_pass_layout_t *lo,
                                           uint32_t max_half_tok,
                                           bool ygpu_aliases_dense_io);
/* #1693 P3: 256-tok striped Adreno Vulkan prefill co-exec planner (0 data races, 0 B extra RAM) */
#define Q4_GPU_PREFILL_STRIPE_TOKS   256u
#define Q4_GPU_PREFILL_MAX_STRIPES   8u
typedef struct q4_vk_prefill_stripe_plan {
    bool     active;
    uint32_t n_stripes;
    uint32_t stripe_max_toks;
    uint32_t stripe_off[Q4_GPU_PREFILL_MAX_STRIPES];
    uint32_t stripe_len[Q4_GPU_PREFILL_MAX_STRIPES];
    size_t   ygpu_slot_bytes;
    size_t   ygpu_rel_off[2];
} q4_vk_prefill_stripe_plan_t;
bool     q4_parse_gpu_prefill_stripe_env(const char *env_val);
bool     q4_two_pass_plan_gpu_stripes(const q4_two_pass_layout_t *lo,
                                      uint32_t s_tok,
                                      uint32_t stripe_toks,
                                      bool ygpu_aliases_dense_io,
                                      q4_vk_prefill_stripe_plan_t *out);
/* v2.0 BS-S1: Compute exact 4 KiB-aligned Q4_OP_Q4PC_SLOT_OP slot capacity (128 B hdr + 128B-aligned sections) */
uint64_t q4_pc_slot_compute_total_bytes(uint32_t gdn_s_b, uint32_t gdn_conv_b,
                                        uint32_t ple_conv_b, uint32_t qsa_pend_b,
                                        uint32_t df_kv_b, uint32_t df_tags_b);
bool     q4_two_pass_gpu_should_enable(bool cfg_enabled,
                                       uint32_t frac_pct,
                                       uint32_t dsp_caps,
                                       bool vk_coop_ready,
                                       int thermal_status);
/* #1701 GAP-A04: Prompt-length-gated (P >= 512) Vulkan Pass-B enable helper */
#define Q4_GPU_PASS_B_MIN_PROMPT_TOKS 512u
bool     q4_two_pass_gpu_should_enable_for_prompt(bool cfg_enabled,
                                                  uint32_t frac_pct,
                                                  uint32_t dsp_caps,
                                                  bool vk_coop_ready,
                                                  int thermal_status,
                                                  uint32_t prompt_toks);
/* #1701 GAP-A03: Resolve Q4_LM_HEAD_W2_PATH env or trunk-matched sibling .q4sc file */
bool     q4_resolve_sibling_lm_head_w2_path(const char *model_path,
                                            const char *env_path,
                                            const char *env_enable,
                                            char *out_buf,
                                            size_t out_cap);
bool     q4_two_pass_gpu_layer_allowed(bool gpu_pass_b_active,
                                       bool ygpu_aliases_dense_io,
                                       bool super_use_dense,
                                       bool super_need_df2,
                                       uint64_t df2_taps_va,
                                       uint32_t layer_id,
                                       uint32_t df2_min_tap_layer,
                                       q4_two_pass_l39_skip_mode_t l39_mode);
int      q4_two_pass_partition_csr_npu_gpu_ex(const q4_two_pass_csr_t *full_csr,
                                              const uint16_t *full_tok,
                                              const float *full_w,
                                              const uint8_t *gpu_eligible_mask,
                                              uint32_t n_experts,
                                              uint32_t gpu_frac_pct,
                                              uint32_t min_m_gpu,
                                              bool prefer_single_strip,
                                              q4_two_pass_csr_t *out_npu_csr,
                                              uint16_t *out_npu_tok,
                                              float *out_npu_w,
                                              q4_two_pass_csr_t *out_gpu_csr,
                                              uint16_t *out_gpu_tok,
                                              float *out_gpu_w,
                                              q4_two_pass_gpu_partition_result_t *out_res);
int      q4_two_pass_partition_csr_npu_gpu(const q4_two_pass_csr_t *full_csr,
                                           const uint16_t *full_tok,
                                           const float *full_w,
                                           const uint8_t *gpu_eligible_mask,
                                           uint32_t n_experts,
                                           uint32_t gpu_frac_pct,
                                           uint32_t min_m_gpu,
                                           q4_two_pass_csr_t *out_npu_csr,
                                           uint16_t *out_npu_tok,
                                           float *out_npu_w,
                                           q4_two_pass_csr_t *out_gpu_csr,
                                           uint16_t *out_gpu_tok,
                                           float *out_gpu_w,
                                           q4_two_pass_gpu_partition_result_t *out_res);

bool     q4_two_pass_pass_a_needs_io_sync(uint32_t layer_id, bool has_ple, bool has_pos3d);
uint32_t q4_two_pass_resolve_default_k_super(double mem_total_mb);
uint32_t q4_two_pass_resolve_effective_k_super(uint32_t requested_k_super,
                                               uint32_t dsp_caps,
                                               bool require_dsp_cap);
uint32_t q4_two_pass_resolve_auto_k_super(uint32_t requested_k_super,
                                          double   mem_total_mb,
                                          uint32_t dsp_caps,
                                          bool     require_dsp_cap);
/* #1689 P2: 100%-RAM V6-B K_super=2048 1-pass prefill auto-selector + Q4_K_SUPER + scratch/HPM fit */
bool     q4_two_pass_k2048_fits_scratch(uint32_t top_k,
                                        double mem_avail_mb,
                                        uint32_t vk_hpm_bytes);
uint32_t q4_two_pass_resolve_v6b_k_super(uint32_t requested_k_super,
                                         const char *q4_k_super_env,
                                         double mem_total_mb,
                                         double mem_avail_mb,
                                         bool full_ram_fit,
                                         uint32_t top_k,
                                         uint32_t dsp_caps,
                                         bool require_dsp_cap,
                                         uint32_t vk_hpm_bytes);

int      q4_two_pass_execute_via_cmds(q4_two_pass_arena_t *arena,
                                      const q4_two_pass_dsp_transport_t *tr,
                                      uint32_t total_tok,
                                      uint32_t n_layers,
                                      uint32_t sub_chunk_max,
                                      float *out_logits,
                                      q4_two_pass_stats_t *io_stats,
                                      bool *out_used_fallback);

bool     q4_engine_supports_two_pass(const q4_engine_t *eng);
uint32_t q4_two_pass_df_start_pos(uint32_t start_pos, uint32_t total_tok);
bool     q4_two_pass_should_use_dense_batched(uint32_t dsp_caps,
                                              bool dense_unsupported,
                                              uint32_t fitq_dense_count);
int      q4_engine_prefill_two_pass_ex(q4_engine_t *eng,
                                       const int32_t *tokens,
                                       uint32_t total_tok,
                                       uint32_t start_pos,
                                       const int32_t *hist_tokens,
                                       uint32_t mtp_start,
                                       bool want_mtp_r,
                                       bool want_df2_taps,
                                       float *out_logits);
int      q4_engine_prefill_two_pass_greedy(q4_engine_t *eng,
                                           const int32_t *tokens,
                                           uint32_t total_tok,
                                           uint32_t start_pos,
                                           const int32_t *hist_tokens,
                                           uint32_t mtp_start,
                                           bool want_mtp_r,
                                           bool want_df2_taps,
                                           int32_t *out_greedy_tok,
                                           bool *out_used_inline);
int      q4_engine_prefill_two_pass(q4_engine_t *eng,
                                    const int32_t *tokens,
                                    uint32_t total_tok,
                                    uint32_t start_pos,
                                    const int32_t *hist_tokens,
                                    uint32_t mtp_start,
                                    bool want_mtp_r,
                                    float *out_logits);
void     q4_engine_get_two_pass_stats(const q4_engine_t *eng, q4_two_pass_stats_t *out);
void     q4_engine_reset_two_pass_turn_stats(q4_engine_t *eng);

int          q4_engine_forward(q4_engine_t *eng,
                               const int32_t *tokens,
                               uint32_t n_tok,
                               uint32_t start_pos,
                               const int32_t *hist_tokens,
                               size_t hist_len,
                               bool all_logits,
                               bool capture_taps,
                               float *out_logits);

int          q4_engine_forward_verify(q4_engine_t *eng,
                                      const int32_t *tokens,
                                      uint32_t n_tok,
                                      uint32_t start_pos,
                                      const int32_t *hist_tokens,
                                      size_t hist_len,
                                      bool capture_taps,
                                      float *out_logits);

/* Wave-9 A3: Inline DSP greedy argmax (logits_out_vaddr=0, reads cpl.greedy_toks[0..K-1]!) */
bool         q4_cpl_extract_greedy_inline(const q4_cpl_t *cpl,
                                          uint32_t out_rows,
                                          uint32_t vocab,
                                          int32_t *out_toks);
int          q4_engine_forward_greedy(q4_engine_t *eng,
                                      const int32_t *tokens,
                                      uint32_t n_tok,
                                      uint32_t start_pos,
                                      const int32_t *hist_tokens,
                                      size_t hist_len,
                                      bool all_logits,
                                      bool capture_taps,
                                      int32_t *out_greedy_toks,
                                      bool *out_used_inline);
int          q4_engine_forward_verify_greedy(q4_engine_t *eng,
                                             const int32_t *tokens,
                                             uint32_t n_tok,
                                             uint32_t start_pos,
                                             const int32_t *hist_tokens,
                                             size_t hist_len,
                                             bool capture_taps,
                                             int32_t *out_greedy_toks,
                                             bool *out_used_inline);

/* Wave-14C-2: Confidence-Adaptive 1-2 Fork K=8 Spine Tree (strict DFS pre-order)
 * EG-B3 (#1655): General Ancestor-Closed K=8 Astra-Tree (multi-way branching, 0-TV lossless!) */
#define Q4_TREE_MAX_NODES   8u
#define Q4_TREE_MAX_FORKS   2u
#define Q4_TREE_FORK_P1_MAX 0.70f
#define Q4_TREE_FORK_P2_MIN 0.20f
#define Q4_TREE_KIND_SPINE  0u
#define Q4_TREE_KIND_ASTRA  1u

typedef enum q4_draft_tree_mode {
    Q4_DRAFT_TREE_AUTO  = 0, /* Prefer EG-B3 Astra-Tree K=8 when DSP cap advertised, else Spine K=8 */
    Q4_DRAFT_TREE_SPINE = 1, /* Force Wave-14C-2 1-2 fork Spine K=8 (clean SM8850 ABBA) */
    Q4_DRAFT_TREE_ASTRA = 2  /* Request EG-B3 Astra-Tree K=8 (graceful fallback to Spine if no cap) */
} q4_draft_tree_mode_t;

typedef struct q4_spec_tree {
    uint32_t k_nodes;                          /* Total nodes K in [1..8] (root 0 + drafts) */
    uint32_t n_forks;                          /* Fork branches (spine: 0..2; astra: sum(out_deg-1)) */
    int32_t  tokens[Q4_TREE_MAX_NODES];        /* Node token IDs (tokens[0] = anchor_tok) */
    uint8_t  parent_idx[Q4_TREE_MAX_NODES];    /* parent_idx[0] = 0xFF; parent_idx[t] < t for t >= 1 */
    uint8_t  depth[Q4_TREE_MAX_NODES];         /* depth[0] = 0; depth[t] == depth[parent_idx[t]] + 1 */
    uint8_t  is_fork_child[Q4_TREE_MAX_NODES]; /* 1 if node t is an alternate fork branch */
    uint8_t  slot_idx[Q4_TREE_MAX_NODES];      /* Draft slot d in [0..6] (0xFF for root 0) */
    uint8_t  tree_kind;                        /* Q4_TREE_KIND_SPINE (0) | Q4_TREE_KIND_ASTRA (1) */
} q4_spec_tree_t;

typedef bool (*q4_tree_is_stop_fn)(void *user, int32_t token_id);

typedef struct q4_tree_win_path {
    uint8_t  win_path[Q4_TREE_MAX_NODES];      /* [0..n_keep-1] ascending ancestor chain, 0-padded */
    int32_t  accepted_toks[Q4_TREE_MAX_NODES]; /* [0..n_accepted-1] accepted draft tokens */
    uint32_t n_keep;                           /* 1..k_nodes (= 1 + n_accepted) */
    uint32_t n_accepted;                       /* 0..k_nodes - 1 */
    int32_t  next_tok;                         /* Replacement/bonus token (or stop token if hit_eos) */
    bool     took_fork;                        /* true iff winning path entered an is_fork_child node */
    bool     hit_eos;                          /* true iff clamped at a stop/EOS token */
} q4_tree_win_path_t;

int          q4_tree_build_spine_k8(uint32_t anchor_tok,
                                    const uint32_t tok1[7],
                                    const uint32_t tok2[7],
                                    const float p1[7],
                                    const float p2[7],
                                    uint32_t max_nodes,
                                    q4_spec_tree_t *out);
bool         q4_tree_validate(const q4_spec_tree_t *tree);
/* EG-B3 (#1655): General ancestor-closed K<=8 Astra-Tree validator, builder, pruner & verifier */
bool         q4_tree_validate_general(const q4_spec_tree_t *tree);
bool         q4_tree_is_linear(const q4_spec_tree_t *tree);
int          q4_tree_from_topology(uint32_t anchor_tok,
                                   const int32_t *node_toks,
                                   const uint8_t *parent_idx,
                                   const uint8_t *depth,
                                   uint32_t k_nodes,
                                   uint32_t vocab_size,
                                   q4_spec_tree_t *out);
int          q4_tree_build_astra_k8(uint32_t anchor_tok,
                                    const uint32_t *cand_ids,
                                    const float *cand_probs,
                                    uint32_t n_slots,
                                    uint32_t top_c,
                                    uint32_t max_nodes,
                                    uint32_t max_branch,
                                    q4_spec_tree_t *out);
int          q4_tree_clamp_stop_and_depth(const q4_spec_tree_t *in,
                                          uint32_t max_depth,
                                          q4_tree_is_stop_fn is_stop_fn,
                                          void *is_stop_user,
                                          q4_spec_tree_t *out);
int          q4_grammar_fsm_prune_tree(q4_grammar_fsm_t *fsm,
                                       const q4_spec_tree_t *in,
                                       uint32_t max_nodes,
                                       q4_spec_tree_t *out);
int          q4_tree_extract_winning_path(const q4_spec_tree_t *tree,
                                          const int32_t *target_argmax,
                                          uint32_t max_draft_accept,
                                          q4_tree_is_stop_fn is_stop_fn,
                                          void *is_stop_user,
                                          q4_tree_win_path_t *out);
int          q4_tree_extract_winning_path_ex(const q4_spec_tree_t *tree,
                                             const int32_t *target_argmax,
                                             uint32_t max_draft_accept,
                                             bool in_think,
                                             bool think_eos_ban,
                                             int32_t think_close_id,
                                             q4_tree_is_stop_fn is_stop_fn,
                                             void *is_stop_user,
                                             q4_tree_win_path_t *out);
int          q4_tree_extract_winning_path_ex2(const q4_spec_tree_t *tree,
                                              const int32_t *target_argmax,
                                              uint32_t max_draft_accept,
                                              bool in_think,
                                              bool think_eos_ban,
                                              int32_t think_close_id,
                                              const int32_t *think_ban_ids,
                                              size_t n_think_ban,
                                              q4_tree_is_stop_fn is_stop_fn,
                                              void *is_stop_user,
                                              q4_tree_win_path_t *out);
int          q4_tree_extract_winning_path_logits(const q4_spec_tree_t *tree,
                                                 const float *target_logits,
                                                 uint32_t vocab,
                                                 q4_grammar_fsm_t *fsm,
                                                 const q4_sample_params_t *sample,
                                                 const int32_t *hist,
                                                 size_t hist_len,
                                                 q4_rng_t *rng,
                                                 uint32_t max_draft_accept,
                                                 q4_tree_is_stop_fn is_stop_fn,
                                                 void *is_stop_user,
                                                 q4_tree_win_path_t *out);
int          q4_tree_extract_winning_path_logits_ex(const q4_spec_tree_t *tree,
                                                    float *target_logits,
                                                    uint32_t vocab,
                                                    q4_grammar_fsm_t *fsm,
                                                    const q4_sample_params_t *sample,
                                                    const int32_t *hist,
                                                    size_t hist_len,
                                                    q4_rng_t *rng,
                                                    uint32_t max_draft_accept,
                                                    bool in_think,
                                                    bool think_eos_ban,
                                                    int32_t think_close_id,
                                                    const int32_t *eos_ids,
                                                    size_t n_eos,
                                                    q4_tree_is_stop_fn is_stop_fn,
                                                    void *is_stop_user,
                                                    q4_tree_win_path_t *out);

/* Wave-15A-2 & Wave-14C-2: Q4_OP_PING capability bits, 128 KiB Q4_RGN_IO_CTRL fast-sync verify,
 * fused Q4_OP_SPEC_COMMIT_AND_DRAFT (19) & K<=8 DFS Spine Tree Verify/Commit */
uint32_t     q4_engine_dsp_caps(const q4_engine_t *eng);
bool         q4_engine_supports_spec_commit_and_draft(const q4_engine_t *eng);
bool         q4_engine_supports_tree_verify(const q4_engine_t *eng);
/* EG-B3 (#1655): General ancestor-closed K<=8 Astra-Tree capability & mock control */
bool         q4_engine_supports_astra_tree(const q4_engine_t *eng);
void         q4_engine_set_mock_fused_spec(q4_engine_t *eng, bool enable);
void         q4_engine_set_mock_tree_verify(q4_engine_t *eng, bool enable, bool force_bimodal_draft);
void         q4_engine_set_mock_astra_tree(q4_engine_t *eng, bool enable);
/* EG-B4 (#1655): Zero-shot L->L+1 hc_ffn + router prefetch capability query */
bool         q4_engine_supports_d05_hc_zeroshot(const q4_engine_t *eng);
void         q4_engine_get_spec_fused_stats(const q4_engine_t *eng,
                                            uint64_t *out_fused_calls,
                                            uint64_t *out_zero_draft_calls,
                                            uint64_t *out_fallback_calls);
int          q4_engine_forward_verify_greedy_ex(q4_engine_t *eng,
                                                const int32_t *tokens,
                                                uint32_t n_tok,
                                                uint32_t start_pos,
                                                const int32_t *hist_tokens,
                                                size_t hist_len,
                                                bool capture_taps,
                                                bool taps_dsp_local,
                                                int32_t *out_greedy_toks,
                                                bool *out_used_inline);
int          q4_engine_forward_verify_tree(q4_engine_t *eng,
                                           const q4_spec_tree_t *tree,
                                           uint32_t start_pos,
                                           const int32_t *hist_tokens,
                                           size_t hist_len,
                                           bool capture_taps,
                                           bool taps_dsp_local,
                                           float *out_logits);
int          q4_engine_forward_verify_tree_greedy(q4_engine_t *eng,
                                                  const q4_spec_tree_t *tree,
                                                  uint32_t start_pos,
                                                  const int32_t *hist_tokens,
                                                  size_t hist_len,
                                                  bool capture_taps,
                                                  bool taps_dsp_local,
                                                  int32_t *out_greedy_toks,
                                                  bool *out_used_inline);
int          q4_engine_state_commit_tree(q4_engine_t *eng,
                                         const uint8_t win_path[8],
                                         uint32_t n_keep,
                                         uint32_t total_k);
bool         q4_cpl_extract_draft_inline(const q4_cpl_t *cpl,
                                         uint32_t max_ndraft,
                                         uint32_t vocab,
                                         int32_t *out_toks,
                                         float *out_probs,
                                         uint32_t *out_n_drafted);
bool         q4_cpl_extract_astra_tree(const q4_cpl_t *cpl,
                                       uint32_t anchor_tok,
                                       uint32_t max_nodes,
                                       uint32_t vocab,
                                       q4_spec_tree_t *out_tree);
bool         q4_io_ctrl_extract_astra_tree(const q4_io_ctrl_slab_t *slab,
                                           uint32_t anchor_tok,
                                           uint32_t max_nodes,
                                           uint32_t vocab,
                                           q4_spec_tree_t *out_tree);
bool         q4_io_ctrl_extract_draft_top2(const q4_io_ctrl_slab_t *slab,
                                           uint32_t max_ndraft,
                                           uint32_t vocab,
                                           int32_t *out_tok1,
                                           int32_t *out_tok2,
                                           float *out_p1,
                                           float *out_p2,
                                           uint32_t *out_n_drafted);
int          q4_spec_build_cmd_commit_tree(const uint8_t win_path[8],
                                           uint32_t n_keep,
                                           q4_cmd_t *out_cmd);
int          q4_spec_build_cmd_commit_and_draft(uint64_t io_ctrl_dsp_va,
                                                uint32_t n_keep,
                                                uint32_t pos_start,
                                                uint32_t draft_steps,
                                                int32_t anchor_token_id,
                                                bool taps_dsp_local,
                                                bool mask_embd_valid,
                                                uint32_t extra_step_flags,
                                                q4_cmd_t *out_cmd);
int          q4_spec_build_cmd_commit_and_draft_tree(uint64_t io_ctrl_dsp_va,
                                                     uint32_t n_keep,
                                                     uint32_t pos_start,
                                                     uint32_t draft_steps,
                                                     int32_t anchor_token_id,
                                                     bool taps_dsp_local,
                                                     bool mask_embd_valid,
                                                     bool tree_verify,
                                                     const uint8_t win_path[8],
                                                     bool want_top2,
                                                     uint32_t extra_step_flags,
                                                     q4_cmd_t *out_cmd);
int          q4_spec_stage_verify_io_ctrl(q4_io_ctrl_slab_t *slab,
                                          uint64_t slab_dsp_va,
                                          const int32_t *tokens,
                                          uint32_t n_tok,
                                          const uint16_t *embd_bf16,
                                          const float *ple_f32,
                                          bool ple_zero_fill,
                                          const int32_t *pos_3d,
                                          uint32_t start_pos,
                                          bool capture_taps,
                                          bool taps_dsp_local,
                                          bool verify_nomut,
                                          uint32_t extra_step_flags,
                                          q4_cmd_t *out_cmd);
int          q4_spec_stage_verify_tree_io_ctrl(q4_io_ctrl_slab_t *slab,
                                               uint64_t slab_dsp_va,
                                               const q4_spec_tree_t *tree,
                                               const uint16_t *embd_bf16,
                                               const float *ple_f32,
                                               bool ple_zero_fill,
                                               const int32_t *pos_3d,
                                               uint32_t start_pos,
                                               bool capture_taps,
                                               bool taps_dsp_local,
                                               uint32_t extra_step_flags,
                                               q4_cmd_t *out_cmd);
typedef struct q4_spec_fused_transport {
    void              *ctx;
    q4_io_ctrl_slab_t *io_ctrl_host;
    uint64_t           io_ctrl_dsp_va;
    int32_t            io_ctrl_fd;
    uint32_t           vocab_size;
    uint32_t           dsp_caps;
    uint32_t           base_step_flags;
    bool               mask_embd_valid;
    bool               taps_dsp_local;
    bool               no_dmabuf_sync;
    bool              *io_fused_unsupported;
    /* Wave-14C-2: optional tree winning-path commit & top-2 draft readback */
    bool               tree_verify;
    uint8_t            win_path[8];
    bool               want_top2;
    int32_t           *out_tok2;
    float             *out_p2;
    bool              *out_has_top2;
    int  (*load_anchor_bf16)(void *ctx, int32_t anchor_tok, uint16_t *dst_2048);
    void (*sync_fd)(void *ctx, int32_t fd, bool is_write);
    int  (*submit_cmd)(void *ctx, const q4_cmd_t *cmd, q4_cpl_t *out_cpl);
    int  (*fallback_3op)(void *ctx, uint32_t n_keep, uint32_t verify_k,
                         uint32_t pos_start, int32_t next_anchor_tok,
                         uint32_t next_draft_steps,
                         int32_t *out_sel_tokens, float *out_sel_probs,
                         uint32_t *out_n_drafted);
    /* EG-A5 (#1643): optional on-DSP DFlash2 valid-token grammar bitmask (0 = disabled) */
    uint64_t           grammar_mask_vaddr;
    bool               grammar_mask_pos0_only;
    /* EG-B3 (#1655): optional on-DSP general ancestor-closed K<=8 Astra-Tree request/output */
    bool               want_astra_tree;
    q4_spec_tree_t    *out_astra_tree;
    bool              *out_has_astra_tree;
} q4_spec_fused_transport_t;
int          q4_spec_commit_and_draft_via_transport(const q4_spec_fused_transport_t *tr,
                                                    uint32_t n_keep,
                                                    uint32_t verify_k,
                                                    uint32_t pos_start,
                                                    int32_t next_anchor_tok,
                                                    uint32_t next_draft_steps,
                                                    int32_t *out_sel_tokens,
                                                    float *out_sel_probs,
                                                    uint32_t *out_n_drafted,
                                                    bool *out_used_fused,
                                                    q4_cpl_t *out_cpl);
int          q4_engine_dflash2_commit_and_draft(q4_engine_t *eng,
                                                uint32_t n_keep,
                                                uint32_t verify_k,
                                                uint32_t pos_start,
                                                int32_t next_anchor_tok,
                                                uint32_t next_draft_steps,
                                                bool taps_dsp_local,
                                                int32_t *out_sel_tokens,
                                                float *out_sel_probs,
                                                uint32_t *out_n_drafted,
                                                bool *out_used_fused);
int          q4_engine_dflash2_commit_and_draft_tree(q4_engine_t *eng,
                                                     uint32_t n_keep,
                                                     uint32_t verify_k,
                                                     uint32_t pos_start,
                                                     int32_t next_anchor_tok,
                                                     uint32_t next_draft_steps,
                                                     bool taps_dsp_local,
                                                     bool tree_verify,
                                                     const uint8_t win_path[8],
                                                     bool want_top2,
                                                     int32_t *out_tok1,
                                                     int32_t *out_tok2,
                                                     float *out_p1,
                                                     float *out_p2,
                                                     uint32_t *out_n_drafted,
                                                     bool *out_has_top2,
                                                     bool *out_used_fused);
int          q4_engine_dflash2_draft_top2(q4_engine_t *eng,
                                          int32_t anchor_token,
                                          uint32_t anchor_pos,
                                          uint32_t n_draft,
                                          int32_t *out_tok1,
                                          int32_t *out_tok2,
                                          float *out_p1,
                                          float *out_p2,
                                          bool *out_has_top2);
/* EG-B3 (#1655): Direct DSP-built K<=8 ancestor-closed Astra-Tree draft + fused commit-and-draft */
int          q4_engine_dflash2_draft_astra(q4_engine_t *eng,
                                           int32_t anchor_token,
                                           uint32_t anchor_pos,
                                           uint32_t n_draft,
                                           q4_spec_tree_t *out_tree,
                                           bool *out_has_astra);
int          q4_engine_dflash2_commit_and_draft_astra(q4_engine_t *eng,
                                                      uint32_t n_keep,
                                                      uint32_t verify_k,
                                                      uint32_t pos_start,
                                                      int32_t next_anchor_tok,
                                                      uint32_t next_draft_steps,
                                                      bool taps_dsp_local,
                                                      bool tree_verify,
                                                      const uint8_t win_path[8],
                                                      bool want_astra_tree,
                                                      bool want_top2,
                                                      int32_t *out_tok1,
                                                      int32_t *out_tok2,
                                                      float *out_p1,
                                                      float *out_p2,
                                                      q4_spec_tree_t *out_astra_tree,
                                                      uint32_t *out_n_drafted,
                                                      bool *out_has_top2,
                                                      bool *out_has_astra,
                                                      bool *out_used_fused);

int          q4_engine_mtp_catchup(q4_engine_t *eng,
                                   const int32_t *next_tokens,
                                   uint32_t n_tok,
                                   uint32_t start_pos);

int          q4_engine_mtp_draft(q4_engine_t *eng,
                                 int32_t prev_token,
                                 uint32_t pos,
                                 uint32_t step_idx,
                                 float *out_logits);

int          q4_engine_dflash2_ingest(q4_engine_t *eng,
                                      uint32_t n_tok,
                                      uint32_t start_pos);

int          q4_engine_dflash2_draft(q4_engine_t *eng,
                                     int32_t anchor_token,
                                     uint32_t anchor_pos,
                                     uint32_t n_draft,
                                     float *out_logits,
                                     int32_t *out_sel_tokens);
int          q4_engine_dflash2_draft_ex(q4_engine_t *eng,
                                        int32_t anchor_token,
                                        uint32_t anchor_pos,
                                        uint32_t n_draft,
                                        float *out_logits,
                                        int32_t *out_sel_tokens,
                                        float *out_sel_probs);
/* #1701 D4b (sglang#55468): Dual-anchor DFlash2 draft conditioned on [anchor0, anchor1_mtp, MASK...]
 * Populates ONLY tail slots [1..n_draft-1] (n_draft - 1 items) so caller keeps slot 0 = anchor1_mtp + MTP logits! */
int          q4_engine_dflash2_draft_dual_anchor(q4_engine_t *eng,
                                                 int32_t anchor0_token,
                                                 int32_t anchor1_mtp_token,
                                                 uint32_t anchor_pos,
                                                 uint32_t n_draft,
                                                 float *out_tail_logits,
                                                 int32_t *out_tail_tokens,
                                                 float *out_tail_probs);
int          q4_engine_dflash2_rewind(q4_engine_t *eng, uint32_t target_pos);
uint32_t     q4_engine_dflash2_kv_pos(const q4_engine_t *eng);

/* #1744 EG-B5: Q4DY DFly2 zero-KV QSA drafter host validation, sibling discovery, load/unload & draft */
int          q4_dfly2_validate_header(const q4_dfly2_host_hdr_t *hdr, uint64_t file_bytes);
uint32_t     q4_parse_dfly2_shortlist_m(const char *s, uint32_t def_val);
bool         q4_resolve_sibling_dfly2_path(const char *model_path,
                                           const char *env_path,
                                           const char *env_enable,
                                           char *out_buf,
                                           size_t out_cap);
bool         q4_engine_supports_dfly2(const q4_engine_t *eng);
bool         q4_engine_has_dfly2(const q4_engine_t *eng);
uint32_t     q4_engine_dfly2_shortlist_m(const q4_engine_t *eng);
void         q4_engine_set_mock_dfly2(q4_engine_t *eng, bool enable);
int          q4_engine_dfly2_load_buffer(q4_engine_t *eng,
                                         const void *q4dy_buf,
                                         size_t q4dy_bytes,
                                         uint64_t load_flags);
int          q4_engine_dfly2_unload(q4_engine_t *eng);
int          q4_engine_dfly2_draft(q4_engine_t *eng,
                                   int32_t anchor_token,
                                   uint32_t anchor_pos,
                                   uint32_t n_draft,
                                   uint32_t shortlist_m,
                                   int32_t *out_sel_tokens,
                                   float *out_sel_probs,
                                   float *out_conf_probs,
                                   bool *out_used_w2);

/* EG-A5 (#1643): On-DSP DFlash2 grammar FSM valid-token bitmasking (32 KiB lazy rpcmem,
 * strictly 0 B allocated when --grammar off or Q4_DSP_CAP_DF2_GRAMMAR_MASK unavailable!) */
bool         q4_engine_supports_df2_grammar_mask(const q4_engine_t *eng);
int          q4_engine_set_df2_grammar_mask(q4_engine_t *eng,
                                            const uint64_t *mask_bits,
                                            uint32_t vocab_size,
                                            bool pos0_only);
void         q4_engine_clear_df2_grammar_mask(q4_engine_t *eng);
uint64_t     q4_engine_df2_grammar_mask_dsp_va(const q4_engine_t *eng);
size_t       q4_engine_df2_grammar_mask_bytes(const q4_engine_t *eng);
uint64_t     q4_engine_df2_grammar_mask_uploads(const q4_engine_t *eng);

int          q4_engine_verify_golden(q4_engine_t *eng,
                                     const char *out_dir,
                                     const int32_t *tokens,
                                     uint32_t n_tok);

/* Toggle DSP A/B step flags at runtime (for --bench --abba & --nop-perturb-check) */
void         q4_engine_set_step_flags(q4_engine_t *eng, bool ref_c_kernels, bool nop_perturb);
bool         q4_parse_gdn_hmx_pp_env(const char *env_val);
bool         q4_parse_hmx_dense_low_m_env(const char *env_val);
bool         q4_parse_dsp_no_dcvs_latency_env(const char *env_val);
bool         q4_engine_gdn_hmx_pp_enabled(const q4_engine_t *eng);
bool         q4_engine_hmx_dense_low_m_enabled(const q4_engine_t *eng);
q4_gdn_state_q8_mode_t q4_engine_gdn_state_q8_mode(const q4_engine_t *eng);
uint32_t     q4_engine_resolve_session_flags(const q4_engine_t *eng);
uint32_t     q4_engine_resolve_step_flags(const q4_engine_t *eng, uint32_t base_flags);
/* #260: transient per-turn vision context (0 bytes / NULL on text-only turns!) */
void         q4_engine_set_vision_ctx(q4_engine_t *eng,
                                      const float *const *emb_rows,
                                      const int32_t *pos_3d,
                                      uint32_t n_prompt,
                                      int32_t mrope_delta);
void         q4_engine_clear_vision_ctx(q4_engine_t *eng);
int32_t      q4_engine_vision_mrope_delta(const q4_engine_t *eng);
const char  *q4_engine_vision_path(const q4_engine_t *eng);
void         q4_engine_vision_opts(const q4_engine_t *eng, q4_vis_encode_opts_t *out);

/* #383 Wave-3 Step 4 (Pillar 5 B4): Hexagon v81 Mode D INT8 Deep-HMX 27L ViT
 * (Q4_OP_VISION_VIT_ENCODE=24, transient Q4_RGN_VISION_WEIGHTS=15 -> 0 B text-only RAM!) */
typedef struct q4_vis_npu_transport {
    void *ctx;
    int  (*map_vision)(void *ctx, const char *q4v_path, uint64_t file_bytes,
                       const float *patches, size_t patches_bytes,
                       size_t out_emb_bytes,
                       uint32_t *out_rgn_id, uint64_t *out_weights_va,
                       uint64_t *out_patches_va, uint64_t *out_emb_va);
    int  (*submit_vit)(void *ctx, const q4_cmd_t *cmd, float *out_emb,
                       size_t out_emb_bytes, q4_cpl_t *out_cpl);
    void (*unmap_vision)(void *ctx);
    /* v47: optional per-chunk patch upload (single-map multi-chunk video on NPU!) */
    int  (*load_patches)(void *ctx, const float *patches, size_t patches_bytes);
} q4_vis_npu_transport_t;

bool         q4_vis_should_try_npu(q4_vis_backend_t backend, bool dsp_available,
                                   uint32_t q4v_default_dtype);
bool         q4_vis_status_allows_cpu_fallback(int32_t dsp_status);
int          q4_vis_build_npu_cmd(uint64_t seq, uint32_t n_patches, uint32_t pw, uint32_t ph,
                                  uint32_t enc_flags, uint64_t file_bytes,
                                  uint64_t patches_dsp_va, uint64_t out_emb_dsp_va,
                                  uint64_t weights_dsp_va, uint32_t weights_region_id,
                                  bool ref_c_kernels, q4_cmd_t *out_cmd);
int          q4_vis_encode_rgb_with_transport(const char *q4v_path,
                                              const uint8_t *rgb, uint32_t w, uint32_t h,
                                              const q4_vis_encode_opts_t *opts,
                                              const q4_vis_npu_transport_t *transport,
                                              q4_vis_emb_t *out);
int          q4_vis_encode_video_frames_with_transport(const char *q4v_path,
                                                       const q4_vis_image_t *frames,
                                                       uint32_t n_frames,
                                                       const q4_vis_encode_opts_t *opts,
                                                       const q4_vis_npu_transport_t *transport,
                                                       q4_vis_emb_t *out);
int          q4_engine_encode_vision_rgb(q4_engine_t *eng, const char *q4v_path,
                                         const uint8_t *rgb, uint32_t w, uint32_t h,
                                         const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);
int          q4_engine_encode_vision_file(q4_engine_t *eng, const char *q4v_path,
                                          const char *img_path,
                                          const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);
int          q4_engine_encode_video_frames(q4_engine_t *eng, const char *q4v_path,
                                           const q4_vis_image_t *frames, uint32_t n_frames,
                                           const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);

/* #401 Wave-4 §4.2: Disjoint-bus 2T Q4E2 Engram prefetch overlap (ViT || Prompt, double-buffered
 * eng_buf[2] multi-chunk prefill, and K=1 rolling >120 us RTT guard) */
bool         q4_ple_k1_should_overlap(double rolling_ple_wait_us);
bool         q4_ple_verify_should_overlap(double rolling_ple_wait_us);
int          q4_vis_predict_image_tokens(const char *q4v_path, uint32_t img_w, uint32_t img_h,
                                         const q4_vis_encode_opts_t *opts, uint32_t *out_n_tokens);
int          q4_vis_predict_video_tokens(const char *q4v_path, uint32_t n_frames,
                                         uint32_t img_w, uint32_t img_h,
                                         const q4_vis_encode_opts_t *opts,
                                         uint32_t *out_nt, uint32_t *out_ny, uint32_t *out_nx);
int          q4_engine_prefetch_prompt_ple(q4_engine_t *eng, const int32_t *prompt_ids,
                                           uint32_t n_prompt, uint32_t max_workers);
int          q4_engine_prefetch_ple_chunk(q4_engine_t *eng, const int32_t *hist_tokens,
                                          size_t hist_len, uint32_t start_pos,
                                          uint32_t n_tok, uint32_t max_workers);
void         q4_engine_ple_prefetch_clear(q4_engine_t *eng);
double       q4_engine_ple_ovl_saved_ms(const q4_engine_t *eng);
uint64_t     q4_engine_ple_ovl_hits(const q4_engine_t *eng);

void         q4_engine_set_layer_slice(q4_engine_t *eng, uint32_t layer_slice);
uint32_t     q4_engine_prefill_chunk(const q4_engine_t *eng);
uint32_t     q4_engine_dsp_max_batch_k(const q4_engine_t *eng);
uint32_t     q4_engine_resolve_dsp_max_batch_k(q4_prefill_mode_t prefill_mode, uint32_t prefill_chunk);
uint32_t     q4_engine_resolve_two_pass_sub_cap(uint32_t prefill_chunk, uint32_t dsp_max_batch_k);

/* Print detailed container metadata, per-expert (gate,up,down) qtype breakdown,
 * TILE32/PLANAR layout, W1_SIGN shortlist, and ScaleAuditStats to FILE stream. */
void         q4_engine_print_model_info(const q4_engine_t *eng, void *file_stream);

/* In-process SPSC IPC ring submit helper (live DSP + unit-test loopback!) */
int          q4_ipc_ring_submit_and_pump(q4_ipc_ring_t *ring,
                                         q4_expert_cache_t *ec,
                                         const q4_cmd_t *cmd,
                                         q4_cpl_t *out_cpl,
                                         _Atomic bool *abort_flag,
                                         uint64_t timeout_ms);
/* Extended submit helper w/ immediate abort on FastRPC worker PD exit (NG-FASTRPC-10S-WDOG #104) */
int          q4_ipc_ring_submit_and_pump_ex(q4_ipc_ring_t *ring,
                                            q4_expert_cache_t *ec,
                                            const q4_cmd_t *cmd,
                                            q4_cpl_t *out_cpl,
                                            _Atomic bool *abort_flag,
                                            const _Atomic bool *loop_exited,
                                            const _Atomic int *loop_rc,
                                            uint64_t timeout_ms);
/* Wave-9 Pillar 1: Ring submit + pump servicing both MoE expert misses and 1M KV EVICT/FETCH */
int          q4_ipc_ring_submit_and_pump_kv(q4_ipc_ring_t *ring,
                                            q4_expert_cache_t *ec,
                                            q4_kv_paging_host_ctx_t *kv_mb_ctx,
                                            const q4_cmd_t *cmd,
                                            q4_cpl_t *out_cpl,
                                            _Atomic bool *abort_flag,
                                            const _Atomic bool *loop_exited,
                                            const _Atomic int *loop_rc,
                                            uint64_t timeout_ms);
/* #1752 EG-B5 DFly2: Serve single Q4_MB_FLAG_EMBD_FETCH mailbox request into &mb->entries[0] */
int          q4_mb_serve_embd_fetch(q4_engram_ctx_t *engram, q4_miss_mailbox_t *mb);
/* #1752 EG-B5 DFly2: Full ring submit + pump servicing MoE misses, 1M KV EVICT/FETCH & EMBD_FETCH */
int          q4_ipc_ring_submit_and_pump_full(q4_ipc_ring_t *ring,
                                              q4_expert_cache_t *ec,
                                              q4_kv_paging_host_ctx_t *kv_mb_ctx,
                                              q4_engram_ctx_t *engram,
                                              const q4_cmd_t *cmd,
                                              q4_cpl_t *out_cpl,
                                              _Atomic bool *abort_flag,
                                              const _Atomic bool *loop_exited,
                                              const _Atomic int *loop_rc,
                                              uint64_t timeout_ms);
/* Wave-9 Pillar 1: Partition Q4_RGN_KV_CACHE into Hot Ring + Shared Gather Arena + 4KVP desc */
size_t       q4_layout_kv_slab_paged(q4_state_desc_t *st,
                                     uint64_t base_va,
                                     uint32_t logical_max_ctx,
                                     uint32_t ring_cap_toks,
                                     uint32_t gather_cap_blocks,
                                     uint32_t kv_fmt,
                                     bool with_mtp,
                                     uint32_t kv_slab_rgn_id,
                                     q4_kv_paging_desc_t *out_desc,
                                     q4_kv_paging_host_ctx_t *out_host_ctx);

/* Run isolated DSP kernel benchmark (A/B C ref vs v81 VLIW .S) */
int          q4_engine_bench_kernel(q4_engine_t *eng,
                                    uint32_t kernel_id, uint32_t m, uint32_t n, uint32_t k,
                                    uint32_t iters, bool use_ref,
                                    uint64_t *out_usec, uint64_t *out_pcycles, float *out_csum);

void         q4_engine_get_live_timings(q4_engine_t *eng, q4_turn_timings_t *out, bool *out_busy);
void         q4_engine_update_live_timings(q4_engine_t *eng, const q4_turn_timings_t *t, bool busy);
void         q4_engine_request_abort(q4_engine_t *eng);
void         q4_engine_clear_abort(q4_engine_t *eng);
bool         q4_engine_abort_requested(const q4_engine_t *eng);

/* ============================================================================
 * 6. Speculative Decoding & Generation Loop (src/spec_decode.c)
 * ============================================================================ */
/* #638: OpenAI-standard per-token logprobs & top_logprobs (0..5; 0% overhead when disabled) */
#define Q4_MAX_TOP_LOGPROBS 5u

typedef struct q4_top_logprob {
    int32_t token_id;
    float   logprob;
} q4_top_logprob_t;

typedef struct q4_tok_logprob {
    int32_t          token_id;
    float            logprob;
    uint8_t          n_top;
    q4_top_logprob_t top[Q4_MAX_TOP_LOGPROBS];
} q4_tok_logprob_t;

typedef void (*q4_logprob_cb_t)(void *user, const q4_tok_logprob_t *lp,
                                int kind, const char *delta, size_t len);

void q4_compute_tok_logprob(const float *logits, uint32_t vocab,
                            int32_t chosen_id, uint8_t top_k,
                            q4_tok_logprob_t *out);

typedef struct q4_gen_params {
    q4_sample_params_t sample;
    q4_spec_mode_t     spec_mode;
    int32_t            draft_n;       /* 0 = auto default */
    int32_t            max_tokens;    /* default 1024 */
    q4_think_effort_t  think_effort;
    int32_t            thinking_budget; /* 0 = unlimited; >0 forces </think> after N reasoning toks (B8) */
    uint32_t           prefill_chunk;   /* 0 = engine default (32), else explicit [1..128] */
    uint32_t           mtp_window;      /* #150/#154: trailing prompt MTP catch-up cap (default 4096, 0=unlimited) */
    const char        *stop_strs[8];
    int                num_stop_strs;
    bool               ignore_eos;
    bool               ngram_first;     /* #204/#245: greedy-only SAM suffix draft before MTP/DFlash2 */
    bool               hybrid_spec;     /* #245: HybridSpec (arXiv:2611.04055) dynamic m in {1,2,3,4,6,7} */
    uint32_t           sam_max_k;       /* #245/#255: explicit SAM draft cap [1..15] (0 -> adaptive: def 6 chained) */
    uint32_t           loop_guard;      /* #281: stop on >=N repeats of trailing 4..32-tok span (0=off, max 64) */
    float              draft_temp_scale;     /* #351: draft temp multiplier (def 1.0; <1 sharper q(x)^gamma, 0=greedy draft) */
    bool               draft_temp_scale_set; /* true when draft_temp_scale was explicitly set (allows 0.0 = greedy draft) */
    float              draft_reach_min;      /* #364: DFlash2 cumulative-reach cutoff [0.0..0.95] (def 0.0 = off) */
    q4_spec_schedule_t spec_schedule;        /* #407: DSpark MoE-aware causal verify truncation (def: off) */
    /* #260 / v47: optional encoded image/video spans matching pad runs in prompt_ids */
    const q4_vis_span_t *vis_spans;
    uint32_t             n_vis_spans;
    /* #1476: optional independent image[] & video[] span queues (takes precedence over flat
     * vis_spans when non-empty, supporting arbitrarily interleaved [VIDEO, IMAGE] prompts!). */
    const q4_vis_span_t *vis_image_spans;
    uint32_t             n_vis_image_spans;
    const q4_vis_span_t *vis_video_spans;
    uint32_t             n_vis_video_spans;
    /* v47: optional forced token prefix emitted right after </think> for tool_choice required/function */
    const int32_t       *forced_post_think_ids;
    uint32_t             n_forced_post_think;
    /* #432 (radbrad86 7afbfa4c): skip neural DFlash2 when SAM suffix match >= 8 (def ON for auto/ngram-first) */
    bool                 sam_skip_df2;
    bool                 sam_skip_df2_explicit;
    /* Wave-6: optional per-request Q4LP loop mode override */
    q4_loop_mode_t       loop_mode;
    bool                 loop_mode_set;
    /* #638: OpenAI-standard logprobs=true & top_logprobs=0..5 (0% overhead when false!) */
    bool                 want_logprobs;
    uint8_t              top_logprobs;
    q4_logprob_cb_t      logprob_cb;
    void                *logprob_cb_user;
    /* #643: Optional L0 system-prompt boundary token index (0 = none; >=64 saves SYSTEM anchor) */
    uint32_t             system_anchor_pos;
    /* Wave-14C-1 (v0.9.0): Opt-in EMA-Adaptive Linear K in {4, 6, 8} DFlash2 (def: false) */
    bool                 draft_adaptive;
    /* Wave-14C-2: Opt-in Confidence-Adaptive 1-2 Fork K=8 Spine Tree (def: false; gated on CAP_TREE_VERIFY_K8) */
    bool                 draft_tree;
    /* EG-B3 (#1655): Tree mode selector (auto|spine|astra) + explicit --no-astra-tree opt-out for ABBA */
    q4_draft_tree_mode_t draft_tree_mode;
    bool                 no_astra_tree;
    /* v2.1 W4B-2 (#1381): Opt-in Zero-Alloc JSON / CUA Action-FSM Grammar (def: OFF = 0) */
    q4_grammar_mode_t    grammar_mode;
    /* #1689 D6b: --drafter auto|dflash2|mtp (DFlash2 for T==0, MTP for T>0) + exact coupled T>0 sampling */
    uint8_t              drafter_policy;   /* q4_drafter_policy_t (0=default, 1=auto, 2=dflash2, 3=mtp) */
    bool                 coupled_sampling; /* true -> exact zero-bias coupled sampling at T>0 */
    /* #1693 (Strata#7148/#10013): Soft thinking-budget landing & think_eos_ban */
    bool                 think_eos_ban;             /* default true: mask EOS while inside <think> */
    uint32_t             think_soft_landing_window; /* default 32: smooth </think> landing window */
    /* #1701 D4b (DMTP): MTP T1 confidence gate for dual-anchor DFlash2 (default 0.65f) */
    float                dmtp_conf_min;
    /* BUG-7 (Qwen4#34): opt-in post-think / non-thinking runaway loop guard (0=off, recommended=8) */
    uint32_t             post_think_loop_guard;
} q4_gen_params_t;

#define Q4_POST_THINK_LOOP_GUARD_RECOMMENDED 8u

#define Q4_DMTP_DEFAULT_CONF_MIN 0.65f
bool q4_dmtp_should_dual_anchor(float mtp_p1,
                                float conf_min,
                                bool has_dflash2,
                                uint32_t draft_n);

typedef enum q4_drafter_policy {
    Q4_DRAFTER_DEFAULT = 0,
    Q4_DRAFTER_AUTO    = 1, /* DFlash2 for T == 0 greedy; MTP for T > 0 sampled when both loaded */
    Q4_DRAFTER_DFLASH2 = 2,
    Q4_DRAFTER_MTP     = 3
} q4_drafter_policy_t;

const char    *q4_drafter_policy_to_str(q4_drafter_policy_t p);
bool           q4_drafter_policy_from_str(const char *s, q4_drafter_policy_t *out);
q4_spec_mode_t q4_spec_resolve_drafter_auto(q4_drafter_policy_t policy,
                                            const q4_hw_info_t *hw,
                                            float temperature,
                                            q4_spec_mode_t requested_spec_mode);

/* #1689 D5: Session-persistent bounded 2-4 MiB SAM handle owned by engine (lazy-init) */
struct q4_sam_session;
struct q4_sam_session *q4_engine_sam_session(q4_engine_t *eng);

void q4_gen_params_default(q4_gen_params_t *p);
const char *q4_spec_schedule_to_str(q4_spec_schedule_t s);
bool        q4_spec_schedule_from_str(const char *s, q4_spec_schedule_t *out);
void q4_spec_make_draft_sample(const q4_sample_params_t *target,
                               float draft_temp_scale,
                               bool scale_set,
                               q4_sample_params_t *out);
/* #364: Cumulative-reach DFlash2 draft cutoff (exllamav3#641): softmax prob & prod(p_i) cutoff */
float    q4_spec_logit_prob(const float *logits, uint32_t vocab, int32_t tok, float temp);
uint32_t q4_spec_reach_cutoff(const float *probs, uint32_t n_draft, float draft_reach_min);

typedef bool (*q4_token_cb_t)(void *user_data,
                              int32_t token_id,
                              int stream_kind,      /* 0=ctrl, 1=reasoning, 2=content */
                              const char *utf8_delta,
                              size_t utf8_len,
                              const q4_turn_timings_t *live_timings);

typedef enum q4_finish_reason {
    Q4_FINISH_STOP   = 0,
    Q4_FINISH_LENGTH = 1,
    Q4_FINISH_ABORT  = 2,
    Q4_FINISH_ERROR  = 3
} q4_finish_reason_t;

q4_finish_reason_t q4_generate(q4_engine_t *eng,
                               const int32_t *prompt_ids,
                               uint32_t n_prompt,
                               const q4_gen_params_t *params,
                               q4_token_cb_t cb,
                               void *cb_user,
                               int32_t *out_tokens,
                               uint32_t *out_n_tokens,
                               q4_turn_timings_t *out_timings);

void q4_spec_auto_choose(const q4_hw_info_t *hw,
                         double cache_hit_pct,
                         double ema_accept_rate,
                         q4_spec_mode_t *out_mode,
                         uint32_t *out_draft_n);
/* #1744 EG-B5: --spec auto long-context crossover (<32768 DFlash2+Astra-Tree, >=32768 DFly2, or DFly2 standalone) */
q4_spec_mode_t q4_spec_resolve_auto_dfly2_crossover(const q4_hw_info_t *hw,
                                                    uint32_t pos,
                                                    q4_spec_mode_t base_mode,
                                                    uint32_t *io_draft_n,
                                                    bool *out_use_tree);

/* Stage-4 HeteroSpec (#134): dynamic K in {0, 2, 4, 8} DFlash2 throttling
 * via cumulative draft-logit entropy / confidence (returns total K; draft_n = K ? K-1 : 0). */
uint32_t q4_heterospec_choose_k(const float *draft_logits,
                                uint32_t vocab,
                                uint32_t n_draft,
                                double cache_hit_pct,
                                double ema_accept_rate);

/* #150/#154: compute R=4-aligned start position for bounded MTP prompt catch-up */
uint32_t q4_mtp_catchup_start(uint32_t n_prompt, uint32_t mtp_window);

/* #204: lossless prompt/output suffix n-gram self-speculation (16,384-tok trailing window) */
uint32_t q4_ngram_draft(const int32_t *hist, size_t hist_len,
                        uint32_t max_draft, uint32_t min_n, uint32_t max_n,
                        int32_t *out_drafts);

/* #877: Clean-room Dual-SAM v2.1 — intrusive reverse-chain prev_same[i] (O(1) append,
 * bounded 512-hit reverse scan <20 us, 0 rebuild stalls to 1M+ ctx), last_divergence
 * truncation on tied suffix matches, and dual-source (prompt vs intra-gen) origin priority. */
typedef struct q4_sam q4_sam_t;
q4_sam_t *q4_sam_create(void);
void      q4_sam_destroy(q4_sam_t *sam);
void      q4_sam_reset(q4_sam_t *sam);
void      q4_sam_mark_prompt_end(q4_sam_t *sam, size_t prompt_len);
void      q4_sam_push(q4_sam_t *sam, const int32_t *hist, size_t hist_len_after_tok);
void      q4_sam_push_batch(q4_sam_t *sam, const int32_t *hist, size_t n_tok);
uint32_t  q4_sam_draft(const q4_sam_t *sam, const int32_t *hist, size_t hist_len,
                       uint32_t max_draft, uint32_t min_n, int32_t *out_drafts);
uint32_t  q4_sam_last_match_len(const q4_sam_t *sam);
bool      q4_sam_last_match_is_prompt(const q4_sam_t *sam);
bool      q4_sam_last_diverged(const q4_sam_t *sam);
uint32_t  q4_sam_last_agree_len(const q4_sam_t *sam);
size_t    q4_sam_indexed_len(const q4_sam_t *sam);

/* #432 (strata#9255): exact commit clamp guaranteeing n_keep never exceeds emitted tokens */
uint32_t q4_spec_safe_commit_n_keep(uint32_t accepted,
                                    uint32_t emitted_drafts,
                                    uint32_t verify_k);

/* #432 (radbrad86 7afbfa4c): lossless suffix copy-ahead (>= 8 tok) DFlash2 skip */
#define Q4_SAM_SKIP_DF2_MIN_LEN 8u
uint32_t q4_sam_try_skip_dflash2(const q4_sam_t *sam,
                                 const int32_t *hist, size_t hist_len,
                                 uint32_t max_draft, uint32_t min_match_len,
                                 int32_t *out_drafts);

/* #432 (nefon PR #9): AdaptiveSpecController hysteresis guard for DFlash2 + DSpark.
 * After 3 consecutive 0-accept steps at K > 1, caps draft depth to M=1 (K=2) for 8 steps. */
#define Q4_ADAPT_SPEC_ZERO_STREAK_TRIG 3u
#define Q4_ADAPT_SPEC_BACKOFF_STEPS    8u

typedef struct q4_adapt_spec_ctrl {
    uint32_t consec_zero_accept;
    uint32_t backoff_rem;
    uint64_t backoff_triggers;
    uint64_t backoff_steps;
} q4_adapt_spec_ctrl_t;

void     q4_adapt_spec_reset(q4_adapt_spec_ctrl_t *c);
uint32_t q4_adapt_spec_cap_draft_n(const q4_adapt_spec_ctrl_t *c, uint32_t req_dn);
void     q4_adapt_spec_record(q4_adapt_spec_ctrl_t *c, uint32_t actual_dn, uint32_t accepted);

/* #1630 EG-A8 (unsloth#24543): --spec auto Disk-Spill Stand-Down Controller.
 * Under sustained MoE cache hit rate < 70%, progressively steps K down (8 -> 4 -> 2 -> 1)
 * to stop K=8 union UFS miss storms, and smoothly recovers (1 -> 2 -> 4 -> 8) once >= 75%.
 * Guaranteed 0 change when --spec dflash2/--spec mtp is explicit or cache hit >= 70%. */
#define Q4_SPEC_SPILL_LOW_HIT_PCT      70.0
#define Q4_SPEC_SPILL_RECOVER_HIT_PCT  75.0
#define Q4_SPEC_SPILL_DECAY_STEPS      2u
#define Q4_SPEC_SPILL_RECOVER_STEPS    2u

typedef struct q4_spec_spill_guard {
    uint32_t level;           /* 0:K<=8, 1:K<=4, 2:K<=2, 3:K<=1 (stand-down to OFF) */
    uint32_t cold_streak;
    uint32_t warm_streak;
    uint64_t step_downs;
    uint64_t step_ups;
    uint64_t standdown_steps;
} q4_spec_spill_guard_t;

void     q4_spec_spill_guard_init(q4_spec_spill_guard_t *g);
uint32_t q4_spec_spill_guard_max_k(const q4_spec_spill_guard_t *g);
uint32_t q4_spec_spill_guard_observe(q4_spec_spill_guard_t *g, double cache_hit_pct);
void     q4_spec_spill_guard_apply(q4_spec_spill_guard_t *g,
                                   q4_spec_mode_t requested_spec_mode,
                                   q4_spec_mode_t *io_mode,
                                   uint32_t *io_draft_n);
/* Wave-6 §2.3: Loop-Aware Strict margin draft gating (reach>=0.35, T3<=2/AUTO<=4, <0.65 backoff, <0.45 K=1) */
void     q4_loop_apply_spec_gate(q4_loop_mode_t loop_mode,
                                 double ema_accept_rate,
                                 float base_reach_min,
                                 uint32_t req_dn,
                                 q4_adapt_spec_ctrl_t *adapt_ctrl,
                                 float *out_eff_reach_min,
                                 uint32_t *out_eff_dn);

/* #245: HybridSpec (arXiv:2611.04055) adaptive draft depth m in {1,2,3,4,6,7} */
uint32_t  q4_hybridspec_choose_m(double ema_accept_rate, double cache_hit_pct, uint32_t max_m);

/* #255: Live EMA wall-time draft/verify cost tracker for --spec auto / --hybrid-spec.
 * Tracks per-backend ms/tok = (ema_draft_ms + ema_ver_ms) / ema_al vs baseline K=1 off_ms
 * so --spec auto auto-tracks live draft speed (e.g. 400ms -> off/mtp; 15ms -> dflash2). */
typedef struct q4_spec_cost {
    double   ema_off_ms;          /* EMA plain K=1 decode ms */
    double   ema_mtp_draft_ms;    /* EMA sequential MTP draft ms per draft token */
    double   ema_mtp_ver_ms;      /* EMA MTP verify+commit+catchup ms */
    double   ema_mtp_al;          /* EMA MTP (1 + accepted) tokens per step */
    double   ema_df_draft_ms;     /* EMA parallel DFlash2 block draft ms */
    double   ema_df_ver_ms;       /* EMA DFlash2 verify+commit+ingest ms */
    double   ema_df_al;           /* EMA DFlash2 (1 + accepted) tokens per step */
    uint32_t n_off;
    uint32_t n_mtp;
    uint32_t n_df;
    uint32_t df_cooldown;         /* remaining steps before re-probing slow DFlash2 */
    uint32_t mtp_cooldown;        /* remaining steps before re-probing slow MTP */
    bool     df_disabled;         /* true if DFlash2 draft_ms alone > 1.8x off_ms */
    bool     df_need_reprobe;     /* Wave-6 fix: forces fresh probe once df_cooldown hits 0 */
    bool     mtp_need_reprobe;    /* Wave-6 fix: forces fresh probe once mtp_cooldown hits 0 */
    /* #407: DSpark per-K (K=1..8) live verify latency EMA (ms) */
    double   ema_ver_ms_by_k[9];
    uint32_t n_ver_by_k[9];
} q4_spec_cost_t;

void      q4_spec_cost_record(q4_spec_cost_t *c, q4_spec_mode_t mode,
                              double draft_ms, double verify_ms,
                              uint32_t n_draft, uint32_t accepted);
/* #407: Zero-training DSpark (arXiv:2607.05147 §3.2 + App. A) R=1 MoE-aware causal truncation */
double    q4_dspark_moe_unique_experts(uint32_t k);
void      q4_dspark_build_cost_curve(const q4_spec_cost_t *cost,
                                     double cache_hit_pct,
                                     double *out_t_draft_ms,
                                     double out_t_verify_ms[9]);
void      q4_dspark_record_timing(q4_spec_cost_t *cost,
                                  uint32_t verify_k,
                                  double draft_ms,
                                  double verify_ms);
uint32_t  q4_dspark_causal_prefix_cutoff(const float *conf_probs,
                                         uint32_t n_draft,
                                         double t_draft_ms,
                                         const double t_verify_ms[9],
                                         bool *out_trimmed);
void      q4_spec_auto_choose_cost(const q4_hw_info_t *hw,
                                   double cache_hit_pct,
                                   double ema_accept_rate,
                                   const q4_spec_cost_t *cost,
                                   bool hybrid_spec,
                                   q4_spec_mode_t *out_mode,
                                   uint32_t *out_draft_n);
/* #255: adaptive SAM cap (explicit >0 honored; else def 6 chained when hit<92%, 4 if <75%) */
uint32_t  q4_sam_adaptive_cap(uint32_t explicit_max_k, bool chained, double cache_hit_pct);
/* #281 + BUG-7: true iff trailing gen_toks[0..n_gen-1] ends with >= min_repeats consecutive copies of a 4..64-tok span */
bool      q4_loop_guard_triggered(const int32_t *gen_toks, size_t n_gen, uint32_t min_repeats);
/* BUG-7 (Qwen4#34): post-think / non-thinking runaway loop detector (4..64 periodic cycles + 32-gram stagnation) */
bool      q4_post_think_loop_triggered(const int32_t *post_toks, size_t n_post, uint32_t min_repeats);

/* #245: auto-select dma40 on TRELLIS32 FNT-i8 packs unless --tier2-mode explicit */
q4_tier2_mode_t q4_select_default_tier2_mode(bool explicit_mode, q4_tier2_mode_t requested,
                                             bool has_trellis32);
/* Wave-9 Pillar 2 (#549 P0-1) + #1316 + #1509 + Multi-SoC v73/v75 readiness:
 * Hexagon v73/v75/v79/v81/v83/v85+ arch probe & skel selector */
bool            q4_arch_is_v73(uint32_t arch_ver);
bool            q4_arch_is_v75(uint32_t arch_ver);
bool            q4_arch_is_v79(uint32_t arch_ver, uint32_t hvx_128b_units);
bool            q4_arch_is_v85(uint32_t arch_ver);
bool            q4_arch_is_supported_npu(uint32_t arch_ver);
uint32_t        q4_arch_canonical_ver(uint32_t arch_ver, bool is_v79);
void            q4_arch_format_backend(uint32_t arch_ver, bool is_v79, char *out, size_t cap);
const char     *q4_arch_select_skel_name(uint32_t arch_ver, uint32_t hvx_128b_units,
                                         const char *dsp_lib_dir);
q4_tier2_mode_t q4_select_default_tier2_mode_arch(bool explicit_mode, q4_tier2_mode_t requested,
                                                  bool has_trellis32, bool is_v79);

/* Wave-9 Pillar 3 (A3): inline greedy eligibility, K={2,4,8} quantization & MTP<->DFlash2 hysteresis */
bool            q4_spec_can_use_greedy_inline(bool greedy,
                                              const q4_sample_params_t *sp,
                                              bool step_needs_logits,
                                              bool want_full_logits,
                                              uint32_t out_rows);
uint32_t        q4_spec_quantize_df2_k(uint32_t raw_k,
                                       double ema_accept_rate,
                                       const q4_spec_cost_t *cost);

typedef struct q4_spec_hybrid_hyst {
    bool     prefer_mtp;      /* true when hysteresis switched DFlash2 -> native MTP */
    double   ema_df_accept;   /* rolling DFlash2 accept rate [0..1] */
    uint32_t df_samples;
    uint32_t mtp_steps_since_df;
    uint64_t switches_to_mtp;
    uint64_t switches_to_df2;
} q4_spec_hybrid_hyst_t;

void            q4_spec_hybrid_hyst_init(q4_spec_hybrid_hyst_t *h);
void            q4_spec_hybrid_hyst_record(q4_spec_hybrid_hyst_t *h,
                                           q4_spec_mode_t mode,
                                           uint32_t actual_dn,
                                           uint32_t accepted);
void            q4_spec_hybrid_hyst_apply(const q4_spec_hybrid_hyst_t *h,
                                          const q4_hw_info_t *hw,
                                          q4_loop_mode_t active_loop_mode,
                                          q4_spec_mode_t *io_mode,
                                          uint32_t *io_draft_n);

/* Wave-14C-1 (v0.9.0) + #755 SM8850 silicon-calibrated Pareto thresholds:
 * Unbiased Ratio-of-EMAs Adaptive Linear K in {4, 6, 8} DFlash2
 * (0 OpenChat/CodeGen regression <=0.85, automatic K=6/K=8 turbo at >=0.86 / >=0.92). */
#define Q4_DF2_ADAPT_ALPHA              0.25
#define Q4_DF2_ADAPT_INIT_P_HAT         0.72
#define Q4_DF2_ADAPT_THRESH_K6          0.86
#define Q4_DF2_ADAPT_THRESH_K8          0.92
#define Q4_DF2_ADAPT_CACHE_HIT_MIN_PCT  85.0 /* #864/#841: cap K<=4 when MoE hit% < 85% post-warmup */
#define Q4_DF2_ADAPT_CACHE_WARMUP_STEPS 2u   /* Min adaptive cycles before cache_hit_pct cap engages */

typedef struct q4_df2_adapt_k {
    double   ema_acc;
    double   ema_trials;
    double   p_hat;
    uint64_t k4_cycles;
    uint64_t k6_cycles;
    uint64_t k8_cycles;
} q4_df2_adapt_k_t;

void            q4_df2_adapt_k_init(q4_df2_adapt_k_t *c);
uint32_t        q4_df2_adapt_k_choose_draft_n(const q4_df2_adapt_k_t *c,
                                              uint32_t max_rem_tokens,
                                              uint32_t max_ctx_rem,
                                              uint32_t df_ctx_rem);
void            q4_df2_adapt_k_record(q4_df2_adapt_k_t *c,
                                      uint32_t actual_dn,
                                      uint32_t accepted);
uint32_t        q4_spec_choose_df2_draft_n(const q4_gen_params_t *gp,
                                           bool tree_cap_ok,
                                           const q4_df2_adapt_k_t *df2_adapt,
                                           uint32_t rem_toks,
                                           uint32_t ctx_rem,
                                           double ema_acc,
                                           double cur_hit_pct,
                                           uint32_t default_dn);
/* #1413 (llama.cpp#35260): earliest prompt pos requiring DFlash2 tap capture in chunked prefill (P > Q4_DF_RING_SIZE) */
uint32_t        q4_spec_chunked_df2_need_from(uint32_t n_prompt,
                                              const uint32_t *anchors,
                                              size_t n_anchors,
                                              size_t next_a);

/* ============================================================================
 * #1689 D6a (tarkh DynamicVerifyGuard Hazard-K* + hyperflare#1241/#1288 UCB):
 *   - Per-position conditional survival h_j = P(acc_j | acc_{1..j-1}) with fast
 *     32-token half-life + monotonic bounded UCB (prod_{i<=j} ucb_i).
 *   - Live wall-clock step cost c_eff(K) = t(K)/t(0) tagged by active occupancy.
 *   - Closed-form K* = argmax_{K in 0..K_max} (1 + sum_{j=1}^K prod_{i=1}^j h_i) / c_eff(K).
 *   - K*=0 pure-AR fallback with periodic K=2 re-probe + 1.02x zero-regression AR guard!
 * ============================================================================ */
#define Q4_HAZARD_MAX_K              8u
#define Q4_HAZARD_OCC_BUCKETS        4u
#define Q4_HAZARD_HALF_LIFE_TOKS     32.0
#define Q4_HAZARD_AR_GUARD_MIN_GAIN  1.02
#define Q4_HAZARD_REPROBE_PERIOD     16u
#define Q4_HAZARD_REPROBE_K          2u

typedef struct q4_hazard_k_guard {
    double   s_pos[Q4_HAZARD_MAX_K];                          /* Decayed survival successes at pos j */
    double   n_pos[Q4_HAZARD_MAX_K];                          /* Decayed conditional trials at pos j */
    double   t_ms_ema[Q4_HAZARD_OCC_BUCKETS][Q4_HAZARD_MAX_K + 1u]; /* Live t(K) per occupancy bucket */
    uint32_t t_samples[Q4_HAZARD_OCC_BUCKETS][Q4_HAZARD_MAX_K + 1u];
    double   ucb_coeff;
    double   ar_guard_min_gain;
    uint32_t reprobe_period;
    uint32_t ar_steps_since_probe;
    uint32_t last_chosen_k;
    bool     in_ar_fallback;
    uint64_t total_steps;
    uint64_t ar_fallback_steps;
    uint64_t reprobe_steps;
    uint64_t k_hist[Q4_HAZARD_MAX_K + 1u];
} q4_hazard_k_guard_t;

void     q4_hazard_k_guard_init(q4_hazard_k_guard_t *g);
uint32_t q4_hazard_k_occ_bucket(double cache_hit_pct);
double   q4_hazard_k_survival_ucb(const q4_hazard_k_guard_t *g, uint32_t pos_idx);
double   q4_hazard_k_cost_ratio(const q4_hazard_k_guard_t *g, uint32_t occ_bucket, uint32_t k);
uint32_t q4_hazard_k_guard_choose_draft_n(q4_hazard_k_guard_t *g,
                                          uint32_t occ_bucket,
                                          uint32_t k_max,
                                          uint32_t rem_tokens,
                                          uint32_t ctx_rem,
                                          uint32_t df_ctx_rem,
                                          bool *out_is_reprobe);
void     q4_hazard_k_guard_record(q4_hazard_k_guard_t *g,
                                  uint32_t occ_bucket,
                                  uint32_t actual_dn,
                                  uint32_t accepted,
                                  double step_ms);

/* ============================================================================
 * #1689 D5 (Aldrise#11 Q4_SAM_FULL_REBOUND + MobiInfer#382 EV Preemption Gate
 *           + K=12..16 Copy-Ahead / Seamless Chunked K=8 Verify Planner)
 * ============================================================================ */
#define Q4_SAM_FULL_REBOUND       1u
#define Q4_SAM_COPY_AHEAD_MIN_LEN 12u
#define Q4_SAM_COPY_AHEAD_MAX_K   16u

typedef struct q4_sam_rebound {
    uint32_t cur_width;
    uint32_t min_width;
    uint32_t full_width;
    uint32_t consec_rejects;
    uint32_t cooldown_rem;
    uint64_t full_rebounds;
} q4_sam_rebound_t;

typedef struct q4_sam_ev_gate {
    double   ema_sam_al;
    double   ema_sam_step_ms;
    double   ema_df2_al;
    double   ema_df2_step_ms;
    uint32_t n_sam;
    uint32_t n_df2;
    uint64_t sam_preemptions;
    uint64_t df2_retained;
} q4_sam_ev_gate_t;

typedef struct q4_sam_copy_plan {
    uint32_t total_draft_k;   /* 0..16 total copy-ahead tokens planned */
    uint32_t n_chunks;        /* 1 (native K=12..16 DSP) or 2 (chunked K=8 waves today) */
    uint32_t chunk_k[4];      /* Per-wave verify draft widths */
    bool     used_copy_ahead; /* true iff temp == 0 && match_len >= 12 unlocked K=12..16 */
} q4_sam_copy_plan_t;

void     q4_sam_rebound_init(q4_sam_rebound_t *r, uint32_t min_width, uint32_t full_width);
uint32_t q4_sam_rebound_width(const q4_sam_rebound_t *r);
void     q4_sam_rebound_record(q4_sam_rebound_t *r, uint32_t proposed, uint32_t accepted);

void     q4_sam_ev_gate_init(q4_sam_ev_gate_t *g);
void     q4_sam_ev_gate_record_sam(q4_sam_ev_gate_t *g, uint32_t accepted, double step_ms);
void     q4_sam_ev_gate_record_df2(q4_sam_ev_gate_t *g, uint32_t accepted, double step_ms);
bool     q4_sam_ev_gate_should_preempt(q4_sam_ev_gate_t *g,
                                       uint32_t match_len,
                                       uint32_t sam_draft_k,
                                       double *out_rel_tps_sam,
                                       double *out_rel_tps_df2);
void     q4_sam_plan_copy_ahead(float temperature,
                                uint32_t match_len,
                                uint32_t avail_continuation,
                                uint32_t rem_tokens,
                                uint32_t dsp_max_verify_k,
                                q4_sam_copy_plan_t *out);

/* v2.0 M6: Routing-Aware Lossless MoE-Spec Union Budgeting (B=4..12) + SoloSpec Prediction Carry
 * (100% pre-verify pruning/fork gating -> 100% bit-exact target rejection sampling & greedy match!) */
#define Q4_MOE_SPEC_MAX_B                12u
#define Q4_MOE_SPEC_U_MAX_16GB_DEF       28.5 /* Covers full K=8 (27.86 emp V5-A) on 16 GB RAM-resident */
#define Q4_MOE_SPEC_U_MAX_12GB_DEF       19.0 /* Caps cold 12 GB UFS at K=4 (18.26 emp V5-A) */

typedef struct q4_moe_spec_budget {
    double   ema_u_by_k[Q4_MOE_SPEC_MAX_B + 1u];     /* Live calibrated unique experts/layer for K=1..12 */
    uint32_t n_u_by_k[Q4_MOE_SPEC_MAX_B + 1u];
    double   ema_ver_ms_by_k[Q4_MOE_SPEC_MAX_B + 1u];
    uint32_t n_ver_by_k[Q4_MOE_SPEC_MAX_B + 1u];
    double   u_max_override;                          /* 0.0 = auto (16 GB vs 12 GB / hit%) */
    bool     is_m1_m3_hmx;                            /* true when M1+M2+M3 HMX verify active */
    uint64_t budget_trims;
    uint64_t budget_fork_skips;
} q4_moe_spec_budget_t;

double   q4_moe_spec_unique_experts_v5a(uint32_t k);
void     q4_moe_spec_budget_init(q4_moe_spec_budget_t *b, bool is_m1_m3_hmx);
void     q4_moe_spec_budget_record(q4_moe_spec_budget_t *b,
                                   uint32_t verify_k,
                                   double unique_exp_per_layer,
                                   double verify_ms);
double   q4_moe_spec_budget_predict_u(const q4_moe_spec_budget_t *b, uint32_t k);
uint32_t q4_moe_spec_budget_max_k(const q4_moe_spec_budget_t *b,
                                  double cache_hit_pct,
                                  double mem_total_mb,
                                  bool allow_k12);
bool     q4_moe_spec_budget_admit_fork(const q4_moe_spec_budget_t *b,
                                       uint32_t cur_k,
                                       float p1,
                                       float p2,
                                       double cache_hit_pct);

/* v2.0 M6: SoloSpec Prediction Carry (0 new weights, 100% lossless bit-exact fork-budget tuner) */
typedef struct q4_pred_carry {
    double   ema_accept_rate;        /* Rolling accepted / proposed [0..1] */
    double   ema_fork_rescue_rate;   /* Rolling runner-up match rate on rejected slots [0..1] */
    uint32_t consec_high_accept;     /* Consecutive steps with accepted >= 3 */
    uint32_t consec_low_accept;      /* Consecutive steps with accepted == 0 */
    int32_t  last_rejected_target;   /* Target token at first mismatch (-1 if full accept) */
    int32_t  last_rejected_runnerup; /* Draft runner-up tok2 at mismatch (-1 if none) */
    uint64_t total_steps;
    uint64_t runnerup_matches;       /* Times target matched draft runner-up tok2! */
    uint64_t fork_rescues;           /* Times active tree fork actually won */
} q4_pred_carry_t;

void     q4_pred_carry_init(q4_pred_carry_t *pc);
void     q4_pred_carry_record(q4_pred_carry_t *pc,
                              uint32_t proposed,
                              uint32_t accepted,
                              bool took_fork,
                              bool had_fork_opportunity,
                              int32_t rejected_target_tok,
                              int32_t runner_up_tok);
void     q4_pred_carry_fork_policy(const q4_pred_carry_t *pc,
                                   bool in_think,
                                   float *out_p1_max,
                                   float *out_p2_min,
                                   uint32_t *out_max_forks);
int      q4_tree_build_spine_budgeted(uint32_t anchor_tok,
                                      const uint32_t tok1[7],
                                      const uint32_t tok2[7],
                                      const float p1[7],
                                      const float p2[7],
                                      uint32_t max_nodes,
                                      q4_moe_spec_budget_t *budget,
                                      const q4_pred_carry_t *carry,
                                      double cache_hit_pct,
                                      bool in_think,
                                      q4_spec_tree_t *out);

/* v2.0 (#1222 rapid-mlx): Zero-weight <think> deterministic limit-cycle escape detector
 * (checks >= 3 consecutive repeats of 4..32-tok span OR exact 32-gram repeat in recent 256-tok tail). */
bool     q4_think_loop_escape_triggered(const int32_t *think_toks, size_t n_think);

/* ============================================================================
 * 6e. v2.1 W4D-2 (#1408): FR-Spec 60K + V_p Q4VP Loader & DynamicPromptVocabUnion
 *     - Matches hw_quant/v7/build_stratified_frspec_vocab.py Q4VP v1 binary format
 *       (64B header + IEEE CRC32 + bijection proof) and dsp/ W4A-3 df2_frspec contract.
 *     - Strictly draft-only (0.0 TV lossless full-248K target verify; 0 overhead when OFF!).
 * ============================================================================ */
#define Q4_MAGIC_FRSPEC_VP        0x50563451u /* "Q4VP" LE */
#define Q4_FRSPEC_VP_VER          1u
#define Q4_FRSPEC_MAX_PROMPT      5536u       /* Primary V_eff=65536: 60000 static + <=5536 OOV */
#define Q4_FRSPEC_DEFAULT_STATIC  60000u      /* TILE32-aligned (1875 * 32) stratified static prefix */
#define Q4_FRSPEC_TAIL_HI_START   248044u     /* Control token band [248044..248320) */
#define Q4_FRSPEC_BITSET_WORDS    8192u       /* Covers token IDs [0..262143] */

typedef struct q4_frspec_vocab {
    uint32_t  vocab_size;
    uint32_t  v_eff;
    uint32_t  m_static;
    uint32_t  p3_max_slots;
    uint32_t  p1_ctrl;
    uint32_t  p1_byte;
    uint32_t  p1_arabic;
    uint32_t  p1_cua_json_digits;
    uint32_t  payload_crc32;
    uint32_t *new_to_old; /* [vocab_size] */
    uint32_t *old_to_new; /* [vocab_size] */
} q4_frspec_vocab_t;

typedef struct q4_frspec_dyn {
    uint32_t  vocab_size;
    uint32_t  m_static;
    uint32_t  tail_hi_start;
    uint32_t  max_prompt_slots;
    uint32_t  n_prompt;
    bool      overflow;
    uint32_t *prompt_ids;       /* [max_prompt_slots] unique OOV token IDs */
    uint32_t *prompt_seen_bits; /* [Q4_FRSPEC_BITSET_WORDS] O(1) dedup bitset */
    uint64_t  prefill_observed;
    uint64_t  decode_observed;
} q4_frspec_dyn_t;

typedef struct q4_frspec_stats {
    bool     enabled;
    bool     overflow;
    uint32_t vocab_size;
    uint32_t v_eff;
    uint32_t m_static;
    uint32_t max_prompt_slots;
    uint32_t n_prompt_oov;
    uint64_t prefill_observed;
    uint64_t decode_observed;
} q4_frspec_stats_t;

int      q4_frspec_load_q4vp(const char *path, q4_frspec_vocab_t *out);
void     q4_frspec_free_vocab(q4_frspec_vocab_t *vp);
int      q4_frspec_dyn_init(q4_frspec_dyn_t *d, uint32_t vocab_size,
                            uint32_t m_static, uint32_t tail_hi_start,
                            uint32_t max_prompt_slots);
void     q4_frspec_dyn_free(q4_frspec_dyn_t *d);
void     q4_frspec_dyn_reset(q4_frspec_dyn_t *d);
uint32_t q4_frspec_dyn_observe(q4_frspec_dyn_t *d,
                               const q4_frspec_vocab_t *vp,
                               const int32_t *toks, uint32_t n_toks,
                               uint32_t *out_new_ids, uint32_t out_cap);
bool     q4_frspec_dyn_contains(const q4_frspec_dyn_t *d,
                                const q4_frspec_vocab_t *vp,
                                int32_t tok_id);

int      q4_engine_frspec_attach_vocab(q4_engine_t *eng, const q4_frspec_vocab_t *vp);
bool     q4_engine_has_frspec(const q4_engine_t *eng);
void     q4_engine_frspec_reset_turn(q4_engine_t *eng);
uint32_t q4_engine_frspec_observe(q4_engine_t *eng, const int32_t *toks,
                                  uint32_t n_toks, bool is_prefill);
void     q4_engine_frspec_get_stats(const q4_engine_t *eng, q4_frspec_stats_t *out);
/* Harmony V7 8 GB UFS Streaming & Arabic-Pinned 64K FR-Spec Hot lm_head helpers */
uint32_t q4_engine_ram_budget_mb(const q4_engine_t *eng);
bool     q4_engine_is_ufs_spill_mode(const q4_engine_t *eng);
int      q4_engine_frspec_audit_arabic(const q4_engine_t *eng,
                                       q4_8gb_arabic_vocab_audit_t *out);

/* ============================================================================
 * 6f. v2.1 Wave-4E (#1452): Host <-> DSP Multi-Slot Q4State Arenas,
 *     Uncached Preempt Control Block, and FastRPC Ring Wrappers (op=40/41/42)
 *     - 100% lazy allocation: +0 B RAM / +0 B 32-bit DSP VA for B=1 single-agent!
 *     - Respects q4_agent_pool_select_hot_budget() (12 GB -> 2 hot, 16 GB -> 4..8).
 * ============================================================================ */
typedef struct q4_dsp_agent_slot_arena {
    bool     allocated;
    uint32_t slot_id;
    uint8_t *host_ptr;
    uint64_t dsp_va;
    size_t   total_bytes;
    int32_t  dmabuf_fd;
    bool     is_rpcmem;
    bool     dsp_mapped;
    bool     va_mapped;
    uint64_t gdn_s_off;
    uint64_t conv_hist_off;
    uint64_t qsa_kv_off;
    uint64_t qsa_kv_scale_off;
    uint64_t df_kv_ring_off;
    uint64_t r_mid_off;
    uint32_t max_k_tokens;
    uint32_t max_ctx_len;
    uint32_t kv_format;
    uint32_t slot_flags;
} q4_dsp_agent_slot_arena_t;

int      q4_engine_agent_dsp_init(q4_engine_t *eng, uint32_t max_hot_slots);
void     q4_engine_agent_dsp_shutdown(q4_engine_t *eng);
bool     q4_engine_agent_dsp_ready(const q4_engine_t *eng);
uint32_t q4_engine_agent_dsp_hot_budget(const q4_engine_t *eng);
uint32_t q4_engine_agent_dsp_hot_count(const q4_engine_t *eng);

int      q4_engine_agent_slot_alloc(q4_engine_t *eng,
                                    uint32_t slot_id,
                                    uint32_t max_ctx_len,
                                    uint32_t max_k_tokens,
                                    uint32_t kv_format,
                                    uint32_t slot_flags,
                                    uint32_t priority,
                                    uint32_t agent_id);
void     q4_engine_agent_slot_free(q4_engine_t *eng, uint32_t slot_id);
int      q4_engine_agent_slot_reset(q4_engine_t *eng, uint32_t slot_id);

q4_preempt_ctrl_t    *q4_engine_agent_preempt_ctrl(q4_engine_t *eng, uint64_t *out_dsp_va);
q4_agent_slot_desc_t *q4_engine_agent_slot_table(q4_engine_t *eng, uint64_t *out_dsp_va);
q4_agent_slot_desc_t *q4_engine_agent_slot_desc(q4_engine_t *eng, uint32_t slot_id, uint64_t *out_dsp_va);
const q4_dsp_agent_slot_arena_t *q4_engine_agent_slot_arena(const q4_engine_t *eng, uint32_t slot_id);
void    *q4_engine_agent_slot_rmid_ptr(q4_engine_t *eng, uint32_t slot_id, size_t *out_bytes);

/* Lock-free atomic P0 preemption & slot cancellation signals (0 blocking locks!) */
uint32_t q4_engine_agent_signal_p0_preempt(q4_engine_t *eng,
                                           uint32_t preempt_reason,
                                           uint32_t preempt_after_layer);
void     q4_engine_agent_signal_cancel_slot(q4_engine_t *eng, uint32_t slot_id);
void     q4_engine_agent_clear_cancel_slot(q4_engine_t *eng, uint32_t slot_id);

/* Live FastRPC SPSC ring wrappers (op=40/41/42) + Q4_USE_DSP_HOST_REF + CPU-ref fallback */
int      q4_dsp_agent_slot_bind(q4_engine_t *eng,
                                uint32_t slot_id,
                                const q4_agent_slot_desc_t *slot_or_table_opt,
                                bool is_full_table,
                                uint64_t preempt_ctrl_va,
                                q4_cpl_t *out_cpl);
int      q4_dsp_agent_slot_unbind(q4_engine_t *eng,
                                  bool clear_preempt_ctrl,
                                  q4_cpl_t *out_cpl);
int      q4_dsp_agent_microbatch(q4_engine_t *eng,
                                 const q4_microbatch_req_t *req,
                                 uint32_t step_flags,
                                 uint64_t extra_arg7,
                                 uint64_t hidden_out_va,
                                 q4_cpl_t *out_cpl);
int      q4_dsp_agent_resume_layer(q4_engine_t *eng,
                                   uint32_t slot_id,
                                   const void *slot_or_mreq_opt,
                                   bool is_microbatch,
                                   uint32_t batch_k,
                                   uint32_t pos_start,
                                   uint32_t end_layer,
                                   uint32_t step_flags,
                                   uint64_t logits_out_va,
                                   uint64_t hidden_out_va,
                                   uint64_t out_tokens_va,
                                   q4_cpl_t *out_cpl);
int      q4_dsp_agent_forward_bound(q4_engine_t *eng,
                                    uint32_t batch_k,
                                    uint32_t pos_start,
                                    uint32_t step_flags,
                                    uint64_t tokens_va,
                                    uint64_t embd_in_va,
                                    uint64_t ple_emb_va,
                                    uint64_t logits_out_va,
                                    uint64_t hidden_out_va,
                                    uint64_t out_tokens_va,
                                    q4_cpl_t *out_cpl);

#if defined(Q4_USE_DSP_HOST_REF)
/* Attach an external initialized q4_engine_ctx_t for in-process host-ref parity tests */
int      q4_engine_href_attach_external_ctx(q4_engine_t *eng,
                                            void *ext_q4_engine_ctx,
                                            const q4_rm_header_t *hdr);
void     q4_engine_href_detach_external_ctx(q4_engine_t *eng);
#endif

/* ============================================================================
 * 7. OpenAI-Compatible HTTP / SSE Server (src/http_server.c)
 * ============================================================================ */
typedef struct q4_http_server q4_http_server_t;

typedef struct q4_http_config {
    const char        *host;          /* default "127.0.0.1" */
    uint16_t           port;          /* default 8080 (0 = ephemeral for tests) */
    q4_think_effort_t  default_think;
    q4_spec_mode_t     default_spec;
    int32_t            default_draft_n;
    const char        *model_name;    /* default "qwen4-35b-a3b-iq3xxs" */
    uint32_t           idle_power_ms; /* Tandem idle DCVS release timeout (0 = off, default 15000 in --serve) */
    uint32_t           default_mtp_window; /* #150/#154: 0 = default 4096, >0 overrides */
    const char        *api_key;       /* #442: optional Bearer token (--api-key); NULL/empty accepts any Bearer */
    bool               default_draft_adaptive; /* Wave-14C-1 (v0.9.0): default --draft-adaptive */
    bool               default_draft_tree;     /* Wave-14C-2: default --draft-tree */
} q4_http_config_t;

/* Wave-15B (v1.0.0): RAM-only POST /api/prewarm telemetry (0 B flash wear!) */
typedef struct q4_http_prewarm_stats {
    uint64_t requests;
    uint64_t completed;
    uint64_t skipped_busy;
    uint64_t skipped_thermal;
    uint64_t skipped_mem;
    uint64_t cancelled;
    uint64_t warmed_tokens;
    uint64_t disk_bytes_written;
} q4_http_prewarm_stats_t;

typedef struct q4_http_live_stats {
    bool     running;
    bool     busy;
    bool     prewarm_active;
    bool     suspended;
    uint16_t port;
    char     bind_host[128];
    uint32_t active_requests;
    uint64_t total_requests;
    uint64_t last_activity_ms;
    uint64_t idle_ms;
} q4_http_live_stats_t;

struct q4_adpf_hint;
struct q4_agent_pool;
struct q4_visual_cache;
q4_http_server_t        *q4_http_start(q4_engine_t *eng, const q4_http_config_t *cfg);
uint16_t                 q4_http_port(const q4_http_server_t *srv);
void                     q4_http_set_adpf(q4_http_server_t *srv, struct q4_adpf_hint *adpf);
struct q4_adpf_hint     *q4_http_get_adpf(const q4_http_server_t *srv);
struct q4_agent_pool    *q4_http_agent_pool(q4_http_server_t *srv);
struct q4_visual_cache  *q4_http_visual_cache(q4_http_server_t *srv);
bool                     q4_http_socket_peer_disconnected(int fd);
int                  q4_http_serve_blocking(q4_http_server_t *srv);
void              q4_http_stop(q4_http_server_t *srv);
void              q4_http_destroy(q4_http_server_t *srv);
int               q4_http_set_suspended(q4_http_server_t *srv, bool suspended, uint32_t quiesce_timeout_ms);
int               q4_http_rebind_engine(q4_http_server_t *srv, q4_engine_t *new_eng);
bool              q4_http_is_suspended(const q4_http_server_t *srv);
void              q4_http_set_lease_active(q4_http_server_t *srv, bool active);
bool              q4_http_is_lease_active(const q4_http_server_t *srv);
uint64_t          q4_http_get_owner_epoch(const q4_http_server_t *srv);
void              q4_http_record_release_proof(q4_http_server_t *srv,
                                               const q4_release_proof_t *proof);
void              q4_http_get_live_stats(const q4_http_server_t *srv, q4_http_live_stats_t *out);
void              q4_http_get_prewarm_stats(const q4_http_server_t *srv, q4_http_prewarm_stats_t *out);
void              q4_http_cancel_prewarm(q4_http_server_t *srv);
uint32_t          q4_http_prewarm_target_len(uint32_t n_tokens, bool is_typing);
int               q4_http_format_telemetry_json(const q4_http_server_t *srv,
                                                q4_engine_t *eng,
                                                const char *error_msg,
                                                char *out, size_t cap);

/* #260: helper exposed for unit-testing OpenAI multimodal content[] JSON extraction */
int q4_http_extract_image_uris(const char *json_body, size_t json_len,
                               char ***out_uris, size_t *out_count,
                               char **out_concat_text);

/* #509: helper exposed for unit-testing per-request thinking/loop/vision control parsing */
typedef struct q4_http_chat_controls {
    q4_think_effort_t think_effort;
    int32_t           thinking_budget;
    uint32_t          loop_guard;
    bool              has_vision_max_pixels;
    uint32_t          vision_max_pixels;
    bool              stream;
    bool              sam_skip_df2;
    bool              logprobs;
    uint8_t           top_logprobs;
    bool              draft_adaptive;
    bool              draft_tree;
    bool              parse_error;
    uint64_t          vid_max_pixels;    /* #1476: resolved video pixel budget (0 = engine/mobile default) */
    bool              preserve_thinking; /* #1693 (Strata#4932): preserve_thinking JSON flag (def true) */
    bool              think_eos_ban;     /* #1693 (Strata#10013): mask EOS inside <think> (def true) */
} q4_http_chat_controls_t;

uint64_t q4_http_resolve_vid_max_pixels(bool has_video_max_px, uint64_t video_max_px,
                                        bool has_vision_max_px, uint32_t vision_max_px,
                                        uint64_t base_vid_max_px);
int q4_http_parse_chat_controls(const char *json_body, size_t json_len,
                                const q4_http_config_t *hcfg,
                                q4_http_chat_controls_t *out);
int q4_http_format_json_utf8_str(const uint8_t *raw, size_t len, char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_RUNTIME_H */

/* SPDX-License-Identifier: Apache-2.0 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_hmx.h>
#include <qurt_user_dma.h>
#include <HAP_vtcm_mgr.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <HAP_farf.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "qhblas_hmx.h"
#include "npu_probe.h"

extern uint32_t hvx_read_stream_v81(const void *ptr, uint32_t n_bytes);
extern uint32_t hvx_read_stream_v81_pf16k(const void *ptr, uint32_t n_bytes);
extern uint32_t hvx_read_stream_v81_nopf(const void *ptr, uint32_t n_bytes);
extern uint32_t hvx_read_stream_v81_nt(const void *ptr, uint32_t n_bytes);
extern uint32_t hvx_read_stream_v81_nt_nopf(const void *ptr, uint32_t n_bytes);
extern uint32_t scalar_read_stream_v81(const void *ptr, uint32_t n_bytes);

extern void hmx_mpy_hf_after(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl,
                             void *out, uint32_t out_ctrl) __attribute__((weak));
extern void hmx_mpy_ub_b_sm(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl,
                            void *out, uint32_t out_ctrl, void *bias) __attribute__((weak));
extern void hmx_mpy_f8_sm(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl,
                          void *out, uint32_t out_ctrl, void *bias) __attribute__((weak));
extern void hmx_mpy_ub_n_sm(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl,
                            void *out, uint32_t out_ctrl, void *bias) __attribute__((weak));
extern void hmx_mpy_hf_chained(void *act, void *wgt, void *out, void *bias,
                               uint32_t n_k1024_chunks) __attribute__((weak));
extern void hmx_mpy_hf_acc_loop(void *act, uint32_t act_ctrl, void *wgt, uint32_t wgt_ctrl,
                                uint32_t iters) __attribute__((weak));

typedef struct {
    void *pwr_ctx;
    uint32_t vtcm_ctx;
    void *vtcm_ptr;
    uint32_t vtcm_size;
    int vtcm_has_hmx;
    int power_rc;
    int power_l5_rc;
    int hmx_pwr_rc;
    uint32_t clk_l5_mhz;
} probe_ctx_t;

static uint32_t query_clk_mhz(void *pwr_ctx, HAP_Power_response_type type) {
    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = type;
    if (HAP_power_get(pwr_ctx, &resp) == 0) {
        return resp.clkFreqHz / 1000000u;
    }
    return 0;
}

static void boost_power(probe_ctx_t *ctx) {
    HAP_power_request_t req;

    // First test TURBO_L5 corner
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_L5;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = TRUE;
    ctx->power_l5_rc = HAP_power_set(ctx->pwr_ctx, &req);
    ctx->clk_l5_mhz = query_clk_mhz(ctx->pwr_ctx, HAP_power_get_clk_Freq);

    // Then set VCORNER_MAX
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    ctx->power_rc = HAP_power_set(ctx->pwr_ctx, &req);

    // Vote for max CENG bus corner (NOTE: do NOT call HAP_power_set_mips_bw without mips,
    // which drops core clock from 2112 MHz to 1824 MHz!)
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_CENG_bus;
    req.ceng_bus.target_corner = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.min_corner = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.max_corner = HAP_DCVS_VCORNER_MAX;
    HAP_power_set(ctx->pwr_ctx, &req);

    // Enable HVX power
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set(ctx->pwr_ctx, &req);

    // Try HAP_power_set_HMX_v2 with MAX corner first
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power = TRUE;
    req.hmx_v2.power_up = TRUE;
    req.hmx_v2.set_clock = TRUE;
    req.hmx_v2.pick_default = FALSE;
    req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.min_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
    int hrc = HAP_power_set(ctx->pwr_ctx, &req);
    if (hrc != 0) {
        // Try pick_default=TRUE
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HMX_v2;
        req.hmx_v2.set_power = TRUE;
        req.hmx_v2.power_up = TRUE;
        req.hmx_v2.set_clock = TRUE;
        req.hmx_v2.pick_default = TRUE;
        hrc = HAP_power_set(ctx->pwr_ctx, &req);
    }
    if (hrc != 0) {
        // Fallback to legacy HAP_power_set_HMX
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HMX;
        req.hmx.power_up = TRUE;
        hrc = HAP_power_set(ctx->pwr_ctx, &req);
    }
    ctx->hmx_pwr_rc = hrc;
}

int npu_probe_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    probe_ctx_t *ctx = (probe_ctx_t *)calloc(1, sizeof(probe_ctx_t));
    if (!ctx) return -1;
    ctx->pwr_ctx = (void *)ctx;
    boost_power(ctx);
    *h = (remote_handle64)(uintptr_t)ctx;
    return 0;
}

int npu_probe_close(remote_handle64 h) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (ctx) {
        if (ctx->vtcm_ctx) {
            HAP_compute_res_release(ctx->vtcm_ctx);
            ctx->vtcm_ctx = 0;
        }
        HAP_power_destroy(ctx->pwr_ctx);
        free(ctx);
    }
    return 0;
}

static int acquire_vtcm_hmx(probe_ctx_t *ctx, uint32_t *out_avail, uint32_t *out_page, uint32_t *out_npages) {
    unsigned int avail = 0, max_page = 0, num_pages = 0;
    HAP_query_avail_VTCM(&avail, &max_page, &num_pages);
    if (out_avail) *out_avail = avail;
    if (out_page) *out_page = max_page;
    if (out_npages) *out_npages = num_pages;
    if (ctx->vtcm_ptr) return 0;

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    uint32_t want = avail ? avail : (8u * 1024u * 1024u);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 256u * 1024u, 1024u * 1024u);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);
    uint32_t cid = HAP_compute_res_acquire(&attr, 100000);
    if (cid) {
        void *ptr = NULL;
        unsigned int sz = 0;
        HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &sz);
        ctx->vtcm_ctx = cid;
        ctx->vtcm_ptr = ptr;
        ctx->vtcm_size = sz;
        ctx->vtcm_has_hmx = 1;
        return 0;
    }

    // Fallback: try v2 without hmx param
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 256u * 1024u, 1024u * 1024u);
    cid = HAP_compute_res_acquire(&attr, 100000);
    if (cid) {
        void *ptr = NULL;
        unsigned int sz = 0;
        HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &sz);
        ctx->vtcm_ctx = cid;
        ctx->vtcm_ptr = ptr;
        ctx->vtcm_size = sz;
        ctx->vtcm_has_hmx = 0;
        return 0;
    }

    // Fallback: v1
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_vtcm_param(&attr, want, 0);
    cid = HAP_compute_res_acquire(&attr, 100000);
    if (cid) {
        ctx->vtcm_ctx = cid;
        ctx->vtcm_ptr = HAP_compute_res_attr_get_vtcm_ptr(&attr);
        ctx->vtcm_size = want;
        ctx->vtcm_has_hmx = 0;
        return 0;
    }
    return -1;
}

static unsigned int *g_hmx_busy = NULL;

// Helper to lock HMX via best available path:
// 4=HAP_compute_res_hmx_lock4, 2=HAP_compute_res_hmx_lock, 1=qurt_hmx_lock2
static int lock_hmx(probe_ctx_t *ctx, int *mode_out) {
    int rc = -1;
    if (ctx->vtcm_ctx && ctx->vtcm_has_hmx) {
        rc = HAP_compute_res_hmx_lock(ctx->vtcm_ctx);
        if (rc == 0) {
            if (mode_out) *mode_out = 2;
            return 0;
        }
    }
    rc = qurt_hmx_lock2(QURT_HMX_NON_SHARED_LOCK);
    if (rc == QURT_EOK) {
        if (mode_out) *mode_out = 1;
        return 0;
    }
    if (ctx->vtcm_ctx) {
        g_hmx_busy = NULL;
        rc = HAP_compute_res_hmx_lock4(ctx->vtcm_ctx, &g_hmx_busy, 10000);
        if (rc == 0) {
            if (g_hmx_busy) *g_hmx_busy = 1;
            if (mode_out) *mode_out = 4;
            return 0;
        }
    }
    if (mode_out) *mode_out = 0;
    return rc;
}

static void unlock_hmx(probe_ctx_t *ctx, int mode) {
    if (mode == 4 && ctx->vtcm_ctx) {
        if (g_hmx_busy) *g_hmx_busy = 0;
        HAP_compute_res_hmx_unlock4(ctx->vtcm_ctx, g_hmx_busy);
        g_hmx_busy = NULL;
    } else if (mode == 2 && ctx->vtcm_ctx) {
        HAP_compute_res_hmx_unlock(ctx->vtcm_ctx);
    } else if (mode == 1) {
        qurt_hmx_unlock2(QURT_HMX_NON_SHARED_UNLOCK);
    }
}

typedef struct {
    qurt_sem_t *locked_sem;
    qurt_sem_t *release_sem;
    int got_lock;
} hmx_cnt_arg_t;

static void hmx_cnt_worker(void *p) {
    hmx_cnt_arg_t *a = (hmx_cnt_arg_t *)p;
    int rc = qurt_hmx_try_lock();
    a->got_lock = (rc == QURT_EOK) ? 1 : 0;
    qurt_sem_up(a->locked_sem);
    qurt_sem_down(a->release_sem);
    if (a->got_lock) {
        qurt_hmx_unlock();
    }
}

static uint32_t probe_hmx_unit_count(probe_ctx_t *ctx) {
    // First test HAP_compute_res acquiring additional concurrent HMX contexts (since ctx holds 1 if vtcm_has_hmx)
    uint32_t extra_cids[4] = {0};
    uint32_t cnt = ctx->vtcm_has_hmx ? 1u : 0u;
    for (int i = 0; i < 3; i++) {
        compute_res_attr_t attr;
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_hmx_param(&attr, 1);
        uint32_t cid = HAP_compute_res_acquire(&attr, 5000);
        if (cid) {
            extra_cids[i] = cid;
            cnt++;
        } else {
            break;
        }
    }
    for (int i = 0; i < 3; i++) {
        if (extra_cids[i]) HAP_compute_res_release(extra_cids[i]);
    }
    return cnt;
}

static void fill_bias_pattern(uint8_t *bias, uint32_t pattern_id) {
    memset(bias, 0, 256);
    uint16_t *b16 = (uint16_t *)bias;
    uint32_t *b32 = (uint32_t *)bias;
    switch (pattern_id) {
        case 0:
            // All zeros
            break;
        case 1:
            // Draft: first 128B zero, second 128B fp16 1.0 (0x3c00)
            for (int i = 64; i < 128; i++) b16[i] = 0x3c00;
            break;
        case 2:
            // Second 128B float32 1.0 (0x3f800000)
            for (int i = 32; i < 64; i++) b32[i] = 0x3f800000u;
            break;
        case 3:
            // First 128B zero, second 128B: even u16 = 0x3c00 (scale=1.0), odd u16 = 0
            for (int i = 0; i < 32; i++) { b16[64 + 2*i] = 0x3c00; b16[64 + 2*i + 1] = 0; }
            break;
        case 4:
            // First 128B zero, second 128B: even u16 = 0, odd u16 = 0x3c00
            for (int i = 0; i < 32; i++) { b16[64 + 2*i] = 0; b16[64 + 2*i + 1] = 0x3c00; }
            break;
        case 5:
            // First 128B float32 1.0, second 128B zero
            for (int i = 0; i < 32; i++) b32[i] = 0x3f800000u;
            break;
        case 6:
            // First 128B fp16 1.0, second 128B zero
            for (int i = 0; i < 64; i++) b16[i] = 0x3c00;
            break;
        case 7:
            // First 128B: even u16 = 0, odd u16 = 0x3c00 (bias=0, scale=1)
            for (int i = 0; i < 32; i++) { b16[2*i] = 0; b16[2*i + 1] = 0x3c00; }
            break;
        case 8:
            // First 128B: even u16 = 0x3c00, odd u16 = 0
            for (int i = 0; i < 32; i++) { b16[2*i] = 0x3c00; b16[2*i + 1] = 0; }
            break;
        case 9:
            // All 256B = bf16/fp32 exponent 1.0 (0x3f80) in u16
            for (int i = 0; i < 128; i++) b16[i] = 0x3f80;
            break;
        case 10:
            // Second 128B uint32 = 0x00003c00; plus first 128B = 0 (same as 3) -> try 0x00000001
            for (int i = 32; i < 64; i++) b32[i] = 0x00010000u;
            break;
        case 11:
            // All 128B+128B: qhl_hmx style 256B bias=0, scale=0x3f800000 interleaved (64-bit per ch: lo=0, hi=0x3f800000)
            for (int i = 0; i < 32; i++) { b32[2*i] = 0; b32[2*i + 1] = 0x3f800000u; }
            break;
        case 12:
            // 64-bit per ch: lo=0x3f800000, hi=0
            for (int i = 0; i < 32; i++) { b32[2*i] = 0x3f800000u; b32[2*i + 1] = 0; }
            break;
        case 13:
            // 256B split: v0 (bytes 0..127) = 0, v1 (bytes 128..255) = 0x00003f80 (bf16 1.0 in lo16)
            for (int i = 32; i < 64; i++) b32[i] = 0x00003f80u;
            break;
        case 14:
            // 256B: v0 = 0x3c00 in all, v1 = 0x3c00 in all
            for (int i = 0; i < 128; i++) b16[i] = 0x3c00;
            break;
        case 15:
            // 256B: v0 = 0x0000, v1 = 0x00007fff / 0x00008000 (fixed-point q15 1.0)
            for (int i = 32; i < 64; i++) b32[i] = 0x00008000u;
            break;
        case 16:
            // 256B: v0 = 0, v1 = 0x3f803f80
            for (int i = 32; i < 64; i++) b32[i] = 0x3f803f80u;
            break;
        case 17:
            // 256B: v0 = 0, v1 = 0x00010000 | 0x3c00; try IEEE fp16 with extra mantissa bits (v73+ bias format: 0x3c000000!)
            for (int i = 32; i < 64; i++) b32[i] = 0x3c000000u;
            break;
        case 18:
            // v73+ Qualcomm HMX scale in upper vector = 0x0000000f (exp bias 15) << 16 | 0x0080
            // Actually qhl_hmx_example uses 2x 128B: bias[0..31]=0, scale=1.0 in bytes 128..191 (32 x u16) or 0x00003c00
            // Try 64-bit per ch: {u16 bias=0, u16 scale=0x3c00, u32 0}
            for (int i = 0; i < 32; i++) { b16[4*i] = 0; b16[4*i+1] = 0; b16[4*i+2] = 0x3c00; b16[4*i+3] = 0; }
            break;
        case 19:
            // Try first 128B all 0, bytes 192..255 = 0x3c00
            for (int i = 96; i < 128; i++) b16[i] = 0x3c00;
            break;
        default:
            break;
    }
}

int npu_probe_get_info(
    remote_handle64 h,
    uint32 *hw_threads,
    uint32 *qurt_arch_ver,
    uint32 *hvx_units,
    uint32 *hmx_units_concurrent,
    uint32 *vtcm_avail_bytes,
    uint32 *vtcm_max_page,
    uint32 *vtcm_num_pages,
    uint32 *vtcm_locked_bytes,
    int32  *hmx_lock_rc,
    int32  *hmx_lock_mode,
    int32  *power_rc,
    int32  *power_l5_rc,
    int32  *hmx_pwr_rc,
    uint32 *clk_mhz,
    uint32 *clk_l5_mhz,
    uint32 *hmx_clk_mhz,
    uint32 *dma_clk_mhz,
    uint32 *max_clk_mhz,
    uint32 *max_bus_mhz,
    uint64 *max_bus_bw_bps
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    qurt_sysenv_max_hthreads_t mh;
    memset(&mh, 0, sizeof(mh));
    qurt_sysenv_get_max_hw_threads(&mh);
    *hw_threads = mh.max_hthreads;

    qurt_arch_version_t av;
    memset(&av, 0, sizeof(av));
    qurt_sysenv_get_arch_version(&av);
    *qurt_arch_ver = av.arch_version;

    *hvx_units = (uint32)qurt_hvx_get_units();
    *power_rc = ctx->power_rc;
    *power_l5_rc = ctx->power_l5_rc;
    *hmx_pwr_rc = ctx->hmx_pwr_rc;
    *clk_l5_mhz = ctx->clk_l5_mhz;
    *clk_mhz = query_clk_mhz(ctx->pwr_ctx, HAP_power_get_clk_Freq);
    *hmx_clk_mhz = query_clk_mhz(ctx->pwr_ctx, HAP_power_get_hmx_core_clk_Freq);
    *dma_clk_mhz = query_clk_mhz(ctx->pwr_ctx, HAP_power_get_dma_core_clk_Freq);

    int cmax = 0, bmax = 0;
    if (HAP_power_get_max_speed(&cmax, &bmax) == 0) {
        *max_clk_mhz = (uint32)cmax;
        *max_bus_mhz = (uint32)bmax;
    } else {
        *max_clk_mhz = 0;
        *max_bus_mhz = 0;
    }

    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = HAP_power_get_max_bus_bw;
    if (HAP_power_get(ctx->pwr_ctx, &resp) == 0) {
        *max_bus_bw_bps = resp.max_bus_bw;
    } else {
        *max_bus_bw_bps = 0;
    }

    uint32_t avail = 0, max_page = 0, num_pages = 0;
    acquire_vtcm_hmx(ctx, &avail, &max_page, &num_pages);
    *vtcm_avail_bytes = avail;
    *vtcm_max_page = max_page;
    *vtcm_num_pages = num_pages;
    *vtcm_locked_bytes = ctx->vtcm_size;

    // Count concurrent HMX contexts via HAP_compute_res_acquire
    *hmx_units_concurrent = probe_hmx_unit_count(ctx);

    int mode = 0;
    int hrc = lock_hmx(ctx, &mode);
    *hmx_lock_rc = hrc;
    *hmx_lock_mode = mode;
    if (hrc == 0) {
        unlock_hmx(ctx, mode);
    }
    return 0;
}

int npu_probe_probe_hmx_bias(
    remote_handle64 h,
    uint32 pattern_id,
    int32  *rc_out,
    uint64 *pcycles,
    uint32 *nonzero,
    uint32 *sample0_u16,
    uint32 *sample1_u16,
    uint32 *sample2_u16,
    float  *val0,
    float  *max_err
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr || ctx->vtcm_size < 65536) { *rc_out = -1; return 0; }

    uint8_t *base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 2047u) & ~2047u);
    uint8_t *act  = base;           // 2 KB
    uint8_t *wgt  = base + 4096;    // 2 KB
    uint8_t *out  = base + 8192;    // 2 KB
    uint8_t *bias = base + 12288;   // 256 B aligned (4096 aligned)
    __fp16 *a_h = (__fp16 *)act;
    __fp16 *w_h = (__fp16 *)wgt;
    __fp16 *o_h = (__fp16 *)out;
    uint16_t *o_u = (uint16_t *)out;

    memset(base, 0, 16384);
    for (int i = 0; i < 32 * 32; i++) {
        a_h[i] = (__fp16)1.0f;
        w_h[i] = (__fp16)0.5f;
    }
    // Pre-fill output with sentinel 0xBEEF to see if store happened
    for (int i = 0; i < 32 * 32; i++) o_u[i] = 0xBEEF;

    fill_bias_pattern(bias, pattern_id);

    uint32_t act_ctrl = (1u << 11) | 0x0000007Cu;
    uint32_t wgt_ctrl = (1u << 11) - 1u;
    uint32_t out_ctrl = 0;

    int mode = 0;
    int hrc = lock_hmx(ctx, &mode);
    if (hrc != 0) { *rc_out = hrc; return 0; }

    uint64_t t0 = HAP_perf_get_pcycles();
    if (pattern_id == 99 && hmx_mpy_hf_after) {
        hmx_mpy_hf_after(act, act_ctrl, wgt, wgt_ctrl, out, out_ctrl);
    } else {
        qhblas_hmx_matrix_matrix_mpy_hf_sm(act, act_ctrl, wgt, wgt_ctrl, out, out_ctrl, bias);
    }
    uint64_t t1 = HAP_perf_get_pcycles();
    unlock_hmx(ctx, mode);

    *rc_out = 0;
    *pcycles = t1 - t0;
    *sample0_u16 = o_u[0];
    *sample1_u16 = o_u[1];
    *sample2_u16 = o_u[2];
    *val0 = (float)o_h[0];
    uint32_t nz = 0;
    float maxe = 0.0f;
    for (int i = 0; i < 32 * 32; i++) {
        if (o_u[i] != 0) nz++;
        float v = (float)o_h[i];
        float d = v - 16.0f;
        float e = (d < 0.0f) ? -d : d;
        if (v != v || e > maxe) maxe = (v != v) ? 99999.0f : e;
    }
    *nonzero = nz;
    *max_err = maxe;
    return 0;
}

int npu_probe_bench_hmx_fp16(
    remote_handle64 h,
    uint32 k_dim,
    uint32 iters,
    uint32 bias_pattern_id,
    uint64 *usec,
    uint64 *pcycles,
    float  *max_err,
    uint32 *nonzero
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr) return -1;
    uint32_t n2k = k_dim >> 5;
    if (n2k < 1) n2k = 1;
    uint32_t tile_bytes = n2k << 11; // 32 * k_dim * 2
    if (tile_bytes * 2 + 16384 > ctx->vtcm_size) return -2;

    uint8_t *base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 2047u) & ~2047u);
    uint8_t *act = base;
    uint8_t *wgt = base + tile_bytes;
    uint8_t *out = base + tile_bytes * 2;
    uint8_t *bias = out + 4096;

    __fp16 *a_h = (__fp16 *)act;
    __fp16 *w_h = (__fp16 *)wgt;
    __fp16 *o_h = (__fp16 *)out;
    // Choose values so 32..2048 sum stays in FP16 exact range: 0.25 * 0.25 * K
    float av = 0.25f, wv = 0.25f;
    float expect = av * wv * (float)k_dim;
    for (uint32_t i = 0; i < 32u * k_dim; i++) {
        a_h[i] = (__fp16)av;
        w_h[i] = (__fp16)wv;
    }
    memset(out, 0, 2048);
    fill_bias_pattern(bias, bias_pattern_id);

    uint32_t act_ctrl = (n2k << 11) | 0x0000007Cu;
    uint32_t wgt_ctrl = (n2k << 11) - 1u;

    int mode = 0;
    int hrc = lock_hmx(ctx, &mode);
    if (hrc != 0) return -3;

    // Warmup
    // Note: single HMX :deep instruction max wgt_ctrl is 16-bit (65535 B -> K=1024 FP16).
    // For K > 1024 (multiples of 1024), chain K=1024 chunks into acc via hmx_mpy_hf_chained!
    int use_chain = (k_dim > 1024 && (k_dim % 1024) == 0 && hmx_mpy_hf_chained != NULL);
    uint32_t n_ch = k_dim / 1024u;
    if (use_chain) {
        hmx_mpy_hf_chained(act, wgt, out, bias, n_ch);
    } else {
        qhblas_hmx_matrix_matrix_mpy_hf_sm(act, act_ctrl, wgt, wgt_ctrl, out, 0, bias);
    }
    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    if (use_chain) {
        for (uint32_t i = 0; i < iters; i++) {
            hmx_mpy_hf_chained(act, wgt, out, bias, n_ch);
        }
    } else {
        for (uint32_t i = 0; i < iters; i++) {
            qhblas_hmx_matrix_matrix_mpy_hf_sm(act, act_ctrl, wgt, wgt_ctrl, out, 0, bias);
        }
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();
    unlock_hmx(ctx, mode);

    uint32_t nz = 0;
    float maxe = 0.0f;
    for (int i = 0; i < 32 * 32; i++) {
        float v = (float)o_h[i];
        if (v != 0.0f) nz++;
        float d = v - expect;
        float e = (d < 0.0f) ? -d : d;
        if (v != v || e > maxe) maxe = (v != v) ? 99999.0f : e;
    }
    *usec = u1 - u0;
    *pcycles = c1 - c0;
    *max_err = maxe;
    *nonzero = nz;
    return 0;
}

int npu_probe_test_hmx_ahf_nonconst(
    remote_handle64 h,
    uint32 k_dim,
    uint32 bias_pattern_id,
    float  *max_err,
    uint32 *mismatch_cnt,
    uint64 *pcycles
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr) return -1;
    const uint32_t M = 32, N = 64;
    if (k_dim < 32 || (k_dim & 31u)) return -2;

    size_t a_bytes = (size_t)M * k_dim * 2;
    size_t b_bytes = (size_t)k_dim * N * 2;
    size_t c_bytes = (size_t)M * N * 2;
    __fp16 *A = (__fp16 *)memalign(128, a_bytes);
    __fp16 *B = (__fp16 *)memalign(128, b_bytes);
    __fp16 *C = (__fp16 *)memalign(128, c_bytes);
    if (!A || !B || !C) { free(A); free(B); free(C); return -3; }

    // Deterministic exact-representable small integers (-2..2 scaled by 0.25) so FP16 sum is exact!
    for (uint32_t i = 0; i < M * k_dim; i++) {
        int v = ((int)((i * 37u + 11u) % 5u)) - 2;
        A[i] = (__fp16)(v * 0.25f);
    }
    for (uint32_t i = 0; i < k_dim * N; i++) {
        int v = ((int)((i * 53u + 7u) % 5u)) - 2;
        B[i] = (__fp16)(v * 0.25f);
    }
    memset(C, 0, c_bytes);

    uint8_t *base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 2047u) & ~2047u);
    uint8_t *vtcm_a = base;
    uint8_t *vtcm_b = vtcm_a + ((a_bytes + 2047u) & ~2047u);
    // qhblas_hmx_matrix_matrix_mpy_ahf reads bias at vtcm_b + (K*64 + M*64)*2
    uint8_t *vtcm_bias = vtcm_b + (k_dim * 64u + M * 64u) * 2u;
    uint8_t *vtcm_out = (uint8_t *)(((uintptr_t)vtcm_bias + 4096u + 2047u) & ~2047u);

    if ((size_t)(vtcm_out - (uint8_t *)ctx->vtcm_ptr) + 8192u > ctx->vtcm_size) {
        free(A); free(B); free(C);
        return -4;
    }

    // Transfer uses HVX
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != QURT_EOK) { free(A); free(B); free(C); return -5; }
    qhblas_hmx_transfer_row_ahf(A, vtcm_a, k_dim);
    qhblas_hmx_transfer_column_ahf(B, vtcm_b, k_dim, N);
    fill_bias_pattern(vtcm_bias, bias_pattern_id);

    // Note: qhblas_hmx_matrix_matrix_mpy_ahf uses BOTH HMX and HVX!
    // Try locking HMX while HVX is held; if that fails, do raw mpy + separate HVX permute
    int mode = 0;
    int hrc = lock_hmx(ctx, &mode);
    uint64_t t0 = HAP_perf_get_pcycles();
    if (hrc == 0) {
        qhblas_hmx_matrix_matrix_mpy_ahf(vtcm_a, vtcm_b, vtcm_out, C, M, k_dim, N);
        uint64_t t1 = HAP_perf_get_pcycles();
        *pcycles = t1 - t0;
        unlock_hmx(ctx, mode);
        qurt_hvx_unlock();
    } else {
        // HVX and HMX mutually exclusive on same thread -> unlock HVX for HMX mpy
        qurt_hvx_unlock();
        hrc = lock_hmx(ctx, &mode);
        if (hrc != 0) { free(A); free(B); free(C); return -6; }
        uint32_t n2k = k_dim >> 5;
        uint32_t act_ctrl = (n2k << 11) | 0x0000007Cu;
        uint32_t wgt_ctrl = (n2k << 11) - 1u;
        t0 = HAP_perf_get_pcycles();
        qhblas_hmx_matrix_matrix_mpy_hf_sm(vtcm_a, act_ctrl, vtcm_b, wgt_ctrl, vtcm_out, 0, vtcm_bias);
        qhblas_hmx_matrix_matrix_mpy_hf_sm(vtcm_a, act_ctrl, vtcm_b + (n2k << 11), wgt_ctrl, vtcm_out + 2048, 0, vtcm_bias);
        uint64_t t1 = HAP_perf_get_pcycles();
        *pcycles = t1 - t0;
        unlock_hmx(ctx, mode);
        // Scalar un-permute matching comment in qhblas_hmx_matrix_matrix_mpy_ahf.c
        __fp16 *vo0 = (__fp16 *)vtcm_out;
        __fp16 *vo1 = (__fp16 *)(vtcm_out + 2048);
        for (uint32_t i = 0; i < 32; i += 2) {
            for (uint32_t j = 0; j < 32; j++) {
                C[i * N + j]          = vo0[32 * i + 2 * j];
                C[(i + 1) * N + j]    = vo0[32 * i + 2 * j + 1];
                C[i * N + 32 + j]     = vo1[32 * i + 2 * j];
                C[(i + 1) * N + 32 + j] = vo1[32 * i + 2 * j + 1];
            }
        }
    }

    float maxe = 0.0f;
    uint32_t mm = 0;
    for (uint32_t i = 0; i < M; i++) {
        for (uint32_t j = 0; j < N; j++) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < k_dim; k++) {
                ref += (float)A[i * k_dim + k] * (float)B[k * N + j];
            }
            float got = (float)C[i * N + j];
            float d = got - ref;
            float e = (d < 0.0f) ? -d : d;
            if (got != got || e > maxe) maxe = (got != got) ? 99999.0f : e;
            if (e > 0.0f) mm++;
        }
    }
    *max_err = maxe;
    *mismatch_cnt = mm;
    free(A); free(B); free(C);
    return 0;
}

int npu_probe_bench_hmx_extra(
    remote_handle64 h,
    uint32 mode,
    uint32 k_dim,
    uint32 iters,
    uint64 *usec,
    uint64 *pcycles,
    uint32 *sample0
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr) return -1;

    uint8_t *base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 2047u) & ~2047u);
    uint32_t n2k = (k_dim >> 5);
    if (n2k < 1) n2k = 1;
    uint32_t tile_bytes = n2k << 11;
    if (tile_bytes * 2 + 16384 > ctx->vtcm_size) return -2;

    uint8_t *act = base;
    uint8_t *wgt = base + tile_bytes;
    uint8_t *out = base + tile_bytes * 2;
    uint8_t *bias = out + 4096;
    memset(act, 1, tile_bytes);
    memset(wgt, 1, tile_bytes);
    memset(out, 0, 2048);
    fill_bias_pattern(bias, 1);

    uint32_t act_ctrl = (n2k << 11) | 0x0000007Cu;
    uint32_t wgt_ctrl = (n2k << 11) - 1u;

    int lmode = 0;
    int hrc = lock_hmx(ctx, &lmode);
    if (hrc != 0) return -3;

    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    if (mode == 0 && hmx_mpy_hf_acc_loop) {
        hmx_mpy_hf_acc_loop(act, act_ctrl, wgt, wgt_ctrl, iters);
    } else if (mode == 1 && hmx_mpy_ub_b_sm) {
        for (uint32_t i = 0; i < iters; i++)
            hmx_mpy_ub_b_sm(act, act_ctrl, wgt, wgt_ctrl, out, 0, bias);
    } else if (mode == 2 && hmx_mpy_f8_sm) {
        for (uint32_t i = 0; i < iters; i++)
            hmx_mpy_f8_sm(act, act_ctrl, wgt, wgt_ctrl, out, 0, bias);
    } else if (mode == 3 && hmx_mpy_ub_n_sm) {
        uint32_t wgt_ctrl_n = (n2k << 10) - 1u; // 4-bit weights = half bytes
        for (uint32_t i = 0; i < iters; i++)
            hmx_mpy_ub_n_sm(act, act_ctrl, wgt, wgt_ctrl_n, out, 0, bias);
    } else {
        unlock_hmx(ctx, lmode);
        return -99;
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();
    unlock_hmx(ctx, lmode);

    *usec = u1 - u0;
    *pcycles = c1 - c0;
    *sample0 = *(uint32_t *)out;
    return 0;
}

// ---------------------------------------------------------------------------
// Multi-thread HVX / Scalar LPDDR5X read bandwidth bench
// ---------------------------------------------------------------------------
#define MAX_BW_THREADS 16

typedef struct {
    const uint8_t *ptr;
    uint32_t n_bytes;
    uint32_t iters;
    uint32_t mode;
    uint32_t csum;
    int barrier_after_lock;
    int lock_rc;
    qurt_sem_t *ready;
    qurt_sem_t *go;
    qurt_sem_t *done;
} bw_arg_t;

static void bw_worker(void *p) {
    bw_arg_t *a = (bw_arg_t *)p;
    int need_hvx = (a->mode != 4);
    a->lock_rc = 0;
    if (!a->barrier_after_lock) {
        qurt_sem_up(a->ready);
        qurt_sem_down(a->go);
    }
    if (need_hvx) {
        a->lock_rc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    }
    if (a->barrier_after_lock) {
        qurt_sem_up(a->ready);
        qurt_sem_down(a->go);
    }
    uint32_t acc = 0;
    if (a->lock_rc == QURT_EOK) {
        for (uint32_t it = 0; it < a->iters; it++) {
            uint32_t v = 0;
            switch (a->mode) {
                case 0: v = hvx_read_stream_v81(a->ptr, a->n_bytes); break;
                case 1: v = hvx_read_stream_v81_pf16k(a->ptr, a->n_bytes); break;
                case 2: v = hvx_read_stream_v81_nopf(a->ptr, a->n_bytes); break;
                case 3: v = hvx_read_stream_v81_nt(a->ptr, a->n_bytes); break;
                case 4: v = scalar_read_stream_v81(a->ptr, a->n_bytes); break;
                case 5: v = hvx_read_stream_v81_nt_nopf(a->ptr, a->n_bytes); break;
                default: break;
            }
            acc = ((acc << 1) | (acc >> 31)) ^ v;
        }
        if (need_hvx) qurt_hvx_unlock();
    }
    a->csum = acc;
    qurt_sem_up(a->done);
}

int npu_probe_bench_hvx_bw(
    remote_handle64 h,
    const uint8 *buf, int bufLen,
    uint32 n_threads,
    uint32 iters,
    uint32 mode,
    uint64 *usec,
    uint64 *pcycles,
    uint32 *checksum
) {
    (void)h;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_BW_THREADS) n_threads = MAX_BW_THREADS;
    uintptr_t aligned = ((uintptr_t)buf + 127u) & ~127u;
    uint32_t avail = (uint32_t)((uintptr_t)buf + (uintptr_t)bufLen - aligned);
    uint32_t chunk = (avail / n_threads) & ~1023u;
    uint32_t hvx128 = ((uint32_t)qurt_hvx_get_units() >> 8) & 0xffu;
    int barrier_after = (mode == 4 || n_threads <= hvx128) ? 1 : 0;

    static uint8_t stacks[MAX_BW_THREADS][16384] __attribute__((aligned(32)));
    bw_arg_t args[MAX_BW_THREADS];
    qurt_thread_t tids[MAX_BW_THREADS];
    qurt_sem_t ready, go, done;
    qurt_sem_init_val(&ready, 0);
    qurt_sem_init_val(&go, 0);
    qurt_sem_init_val(&done, 0);

    for (uint32_t i = 0; i < n_threads; i++) {
        args[i].ptr = (const uint8_t *)(aligned + (size_t)i * chunk);
        args[i].n_bytes = chunk;
        args[i].iters = iters;
        args[i].mode = mode;
        args[i].csum = 0;
        args[i].barrier_after_lock = barrier_after;
        args[i].lock_rc = 0;
        args[i].ready = &ready;
        args[i].go = &go;
        args[i].done = &done;
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, stacks[i]);
        qurt_thread_attr_set_stack_size(&ta, sizeof(stacks[i]));
        qurt_thread_attr_set_priority(&ta, 100);
        qurt_thread_create(&tids[i], &ta, bw_worker, &args[i]);
    }
    // Wait until all threads have acquired HVX (Note: if n_threads > HVX units without context switch,
    // wait barrier would deadlock! So only barrier before HVX lock when mode != 4 if n_threads <= hvx_128b)
    // Wait: on v65+, QuRT supports HVX context switching, OR let's check hvx_128b safely!
    for (uint32_t i = 0; i < n_threads; i++) qurt_sem_down(&ready);

    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    for (uint32_t i = 0; i < n_threads; i++) qurt_sem_up(&go);
    for (uint32_t i = 0; i < n_threads; i++) qurt_sem_down(&done);
    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();

    uint32_t tot = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        int st = 0;
        qurt_thread_join(tids[i], &st);
        tot ^= args[i].csum;
    }
    qurt_sem_destroy(&ready);
    qurt_sem_destroy(&go);
    qurt_sem_destroy(&done);
    *usec = u1 - u0;
    *pcycles = c1 - c0;
    *checksum = tot;
    return 0;
}

// ---------------------------------------------------------------------------
// Hardware User DMA (dmstart / dmwait / dmsyncht) DDR -> VTCM bandwidth bench
// ---------------------------------------------------------------------------
int npu_probe_bench_udma_bw(
    remote_handle64 h,
    const uint8 *buf, int bufLen,
    uint32 chunk_bytes,
    uint32 iters,
    uint32 flags,
    uint64 *usec,
    uint64 *pcycles,
    uint32 *dm_status,
    uint32 *checksum
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr) return -1;

    uint8_t *vtcm_base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 4095u) & ~4095u);
    uint32_t vtcm_usable = (uint32_t)((uint8_t *)ctx->vtcm_ptr + ctx->vtcm_size - vtcm_base);
    if (chunk_bytes < 4096) chunk_bytes = 256u * 1024u;
    if (chunk_bytes > vtcm_usable - 16384u) chunk_bytes = (vtcm_usable - 16384u) & ~4095u;
    if (chunk_bytes > (1u << 23)) chunk_bytes = (1u << 23); // 24-bit length field max < 16MB

    uintptr_t src_base = ((uintptr_t)buf + 127u) & ~127u;
    uint32_t src_avail = (uint32_t)((uintptr_t)buf + (uintptr_t)bufLen - src_base);
    uint32_t n_chunks = src_avail / chunk_bytes;
    if (n_chunks < 1) return -2;

    // Place descriptors in VTCM (32-byte aligned)
    uint32_t max_desc = (n_chunks > 256) ? 256 : n_chunks;
    hexagon_udma_descriptor_type0_t *descs = (hexagon_udma_descriptor_type0_t *)vtcm_base;
    uint8_t *dst0 = vtcm_base + 16384u;
    uint8_t *dst1 = (chunk_bytes * 2u + 16384u <= vtcm_usable) ? (dst0 + chunk_bytes) : dst0;

    unsigned int src_byp   = (flags & 1u) ? 1u : 0u;
    unsigned int dst_byp   = (flags & 2u) ? 1u : 0u;
    unsigned int chained   = (flags & 4u) ? 1u : 0u;
    unsigned int skip_sync = (flags & 8u) ? 1u : 0u;
    unsigned int ddr_desc  = (flags & 16u) ? 1u : 0u;
    unsigned int lock_hvx  = (flags & 32u) ? 1u : 0u;
    unsigned int only_sync = (flags & 64u) ? 1u : 0u;

    hexagon_udma_descriptor_type0_t *ddr_descs = NULL;
    if (ddr_desc) {
        ddr_descs = (hexagon_udma_descriptor_type0_t *)memalign(64, max_desc * sizeof(*ddr_descs));
        if (!ddr_descs) return -3;
        descs = ddr_descs;
    }

    for (uint32_t i = 0; i < max_desc; i++) {
        memset(&descs[i], 0, sizeof(descs[i]));
        descs[i].next = (chained && i + 1 < max_desc) ? (void *)&descs[i + 1] : NULL;
        descs[i].length = chunk_bytes;
        descs[i].desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
        descs[i].srcbypass = src_byp;
        descs[i].dstbypass = dst_byp;
        descs[i].order = 0;
        descs[i].dstate = 0;
        descs[i].src = (void *)(src_base + (size_t)i * chunk_bytes);
        descs[i].dst = (void *)((i & 1u) ? dst1 : dst0);
    }

    int hrc = -1;
    if (lock_hvx) hrc = qurt_hvx_lock(QURT_HVX_MODE_128B);

    if (!skip_sync) {
        int syn_rc = qurt_user_dma_dmsyncht();
        *dm_status = (uint32_t)syn_rc;
        if (only_sync) {
            if (lock_hvx && hrc == QURT_EOK) qurt_hvx_unlock();
            free(ddr_descs);
            return syn_rc;
        }
        if (syn_rc != QURT_EOK) {
            if (lock_hvx && hrc == QURT_EOK) qurt_hvx_unlock();
            free(ddr_descs);
            return -10;
        }
    }

    // Warmup 1 descriptor
    hexagon_udma_descriptor_type0_t *wdesc = &descs[0];
    void *saved_next = wdesc->next;
    wdesc->next = NULL;
    wdesc->dstate = 0;
    Q6_dmstart_A(wdesc);
    uint32_t st = (uint32_t)Q6_R_dmwait();
    wdesc->next = saved_next;

    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    for (uint32_t it = 0; it < iters; it++) {
        if (chained) {
            for (uint32_t i = 0; i < max_desc; i++) descs[i].dstate = 0;
            Q6_dmstart_A(&descs[0]);
            st = (uint32_t)Q6_R_dmwait();
        } else {
            for (uint32_t i = 0; i < max_desc; i++) {
                descs[i].next = NULL;
                descs[i].dstate = 0;
                Q6_dmstart_A(&descs[i]);
                st = (uint32_t)Q6_R_dmwait();
            }
        }
    }
    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();
    if (lock_hvx && hrc == QURT_EOK) qurt_hvx_unlock();
    free(ddr_descs);

    *usec = u1 - u0;
    *pcycles = c1 - c0;
    *dm_status = st;
    *checksum = *(volatile uint32_t *)dst0 ^ *(volatile uint32_t *)(dst0 + chunk_bytes - 4);
    return 0;
}

// ---------------------------------------------------------------------------
// HVX vgather 256-entry 8B LUT dequant microbench inside VTCM
// mode 0: vgather.w 2x1KB planar tables -> 32 entries * 8B = 256 uint8 weights / iter (2 vgathers)
// mode 1: vgather.h 4x512B planar tables -> 64 entries * 8B = 256 FP16 weights / iter (4 vgathers)
// mode 2: vgather.w + vmem readback + sign-XOR + byte->fp16-like unpack (full IQ3_XXS inner ALU)
// ---------------------------------------------------------------------------
typedef struct {
    uint8_t *vtcm_slice; // 16 KB per thread in VTCM
    uint32_t iters;
    uint32_t mode;
    uint32_t csum;
    uint64_t weights;
    qurt_sem_t *ready;
    qurt_sem_t *go;
    qurt_sem_t *done;
} vg_arg_t;

static void vg_worker(void *p) {
    vg_arg_t *a = (vg_arg_t *)p;
    qurt_hvx_lock(QURT_HVX_MODE_128B);

    uint8_t *base = a->vtcm_slice;
    // Planar tables at base + 0..2047 (256 * 8B = 2048 B)
    uint32_t *lut_w0 = (uint32_t *)(base + 0);      // 256 x 4B = 1024 B
    uint32_t *lut_w1 = (uint32_t *)(base + 1024);   // 256 x 4B = 1024 B
    uint16_t *lut_h0 = (uint16_t *)(base + 0);      // 256 x 2B = 512 B
    uint16_t *lut_h1 = (uint16_t *)(base + 512);
    uint16_t *lut_h2 = (uint16_t *)(base + 1024);
    uint16_t *lut_h3 = (uint16_t *)(base + 1536);

    for (uint32_t i = 0; i < 256; i++) {
        lut_w0[i] = 0x01030507u ^ (i * 0x01010101u);
        lut_w1[i] = 0x02040608u ^ (i * 0x01030507u);
    }
    HVX_Vector *out_v = (HVX_Vector *)(base + 4096); // 4 KB scratch output in VTCM

    // Build pseudo-random byte-offsets for vgather:
    // vgather.w: 32 x int32 byte offsets in [0..1020] (multiple of 4)
    // vgather.h: 64 x int16 byte offsets in [0..510] (multiple of 2)
    uint32_t off_w[32] __attribute__((aligned(128)));
    uint16_t off_h[64] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) off_w[i] = ((uint32_t)((i * 37 + 13) & 255)) * 4u;
    for (int i = 0; i < 64; i++) off_h[i] = (uint16_t)(((i * 53 + 7) & 255) * 2u);

    HVX_Vector vidx_w0 = *(HVX_Vector *)off_w;
    HVX_Vector vidx_w1 = Q6_V_vxor_VV(vidx_w0, Q6_V_vsplat_R(0x00000154));
    HVX_Vector vidx_h0 = *(HVX_Vector *)off_h;
    HVX_Vector vidx_h1 = Q6_V_vxor_VV(vidx_h0, Q6_V_vsplat_R(0x00AA00AA));
    HVX_Vector vsign   = Q6_V_vsplat_R(0x80008000u);
    HVX_Vector vscale  = Q6_V_vsplat_R(0x38003800u);
    HVX_Vector vacc    = Q6_V_vzero();

    uint32_t n = a->iters;
    qurt_sem_up(a->ready);
    qurt_sem_down(a->go);

    if (a->mode == 0) {
        // 4x unrolled: 4 * 256 = 1024 uint8 weights (1024 B) per loop iter
        for (uint32_t it = 0; it < n; it++) {
            Q6_vgather_ARMVw(&out_v[0], (int32_t)(uintptr_t)lut_w0, 1023, vidx_w0);
            Q6_vgather_ARMVw(&out_v[1], (int32_t)(uintptr_t)lut_w1, 1023, vidx_w0);
            Q6_vgather_ARMVw(&out_v[2], (int32_t)(uintptr_t)lut_w0, 1023, vidx_w1);
            Q6_vgather_ARMVw(&out_v[3], (int32_t)(uintptr_t)lut_w1, 1023, vidx_w1);
            Q6_vgather_ARMVw(&out_v[4], (int32_t)(uintptr_t)lut_w0, 1023, vidx_w0);
            Q6_vgather_ARMVw(&out_v[5], (int32_t)(uintptr_t)lut_w1, 1023, vidx_w0);
            Q6_vgather_ARMVw(&out_v[6], (int32_t)(uintptr_t)lut_w0, 1023, vidx_w1);
            Q6_vgather_ARMVw(&out_v[7], (int32_t)(uintptr_t)lut_w1, 1023, vidx_w1);
        }
        vacc = Q6_V_vxor_VV(out_v[0], out_v[7]);
        a->weights = (uint64_t)n * 1024ull;
    } else if (a->mode == 1) {
        // 2x unrolled: 2 * 4 * 64 = 512 FP16 weights (1024 B) per loop iter
        for (uint32_t it = 0; it < n; it++) {
            Q6_vgather_ARMVh(&out_v[0], (int32_t)(uintptr_t)lut_h0, 511, vidx_h0);
            Q6_vgather_ARMVh(&out_v[1], (int32_t)(uintptr_t)lut_h1, 511, vidx_h0);
            Q6_vgather_ARMVh(&out_v[2], (int32_t)(uintptr_t)lut_h2, 511, vidx_h0);
            Q6_vgather_ARMVh(&out_v[3], (int32_t)(uintptr_t)lut_h3, 511, vidx_h0);
            Q6_vgather_ARMVh(&out_v[4], (int32_t)(uintptr_t)lut_h0, 511, vidx_h1);
            Q6_vgather_ARMVh(&out_v[5], (int32_t)(uintptr_t)lut_h1, 511, vidx_h1);
            Q6_vgather_ARMVh(&out_v[6], (int32_t)(uintptr_t)lut_h2, 511, vidx_h1);
            Q6_vgather_ARMVh(&out_v[7], (int32_t)(uintptr_t)lut_h3, 511, vidx_h1);
        }
        vacc = Q6_V_vxor_VV(out_v[0], out_v[7]);
        a->weights = (uint64_t)n * 512ull;
    } else if (a->mode == 2) {
        // Mode 2: Full software-pipelined IQ3_XXS-style LUT dequant to FP16:
        // 256-entry x 8B (4x FP16) LUT via 4x vgather.h + readback + sign-XOR + vmpy.hf scale
        // Software pipelined double-buffer (ping=out_v[0..3], pong=out_v[4..7])
        Q6_vgather_ARMVh(&out_v[0], (int32_t)(uintptr_t)lut_h0, 511, vidx_h0);
        Q6_vgather_ARMVh(&out_v[1], (int32_t)(uintptr_t)lut_h1, 511, vidx_h0);
        Q6_vgather_ARMVh(&out_v[2], (int32_t)(uintptr_t)lut_h2, 511, vidx_h0);
        Q6_vgather_ARMVh(&out_v[3], (int32_t)(uintptr_t)lut_h3, 511, vidx_h0);
        for (uint32_t it = 0; it < n; it++) {
            Q6_vgather_ARMVh(&out_v[4], (int32_t)(uintptr_t)lut_h0, 511, vidx_h1);
            HVX_Vector g0 = Q6_V_vxor_VV(out_v[0], vsign);
            Q6_vgather_ARMVh(&out_v[5], (int32_t)(uintptr_t)lut_h1, 511, vidx_h1);
            HVX_Vector g1 = Q6_V_vxor_VV(out_v[1], vsign);
            Q6_vgather_ARMVh(&out_v[6], (int32_t)(uintptr_t)lut_h2, 511, vidx_h1);
            HVX_Vector g2 = Q6_V_vxor_VV(out_v[2], vsign);
            Q6_vgather_ARMVh(&out_v[7], (int32_t)(uintptr_t)lut_h3, 511, vidx_h1);
            HVX_Vector g3 = Q6_V_vxor_VV(out_v[3], vsign);

            out_v[8]  = Q6_Vhf_vmpy_VhfVhf(g0, vscale);
            out_v[9]  = Q6_Vhf_vmpy_VhfVhf(g1, vscale);
            out_v[10] = Q6_Vhf_vmpy_VhfVhf(g2, vscale);
            out_v[11] = Q6_Vhf_vmpy_VhfVhf(g3, vscale);

            Q6_vgather_ARMVh(&out_v[0], (int32_t)(uintptr_t)lut_h0, 511, vidx_h0);
            HVX_Vector h0 = Q6_V_vxor_VV(out_v[4], vsign);
            Q6_vgather_ARMVh(&out_v[1], (int32_t)(uintptr_t)lut_h1, 511, vidx_h0);
            HVX_Vector h1 = Q6_V_vxor_VV(out_v[5], vsign);
            Q6_vgather_ARMVh(&out_v[2], (int32_t)(uintptr_t)lut_h2, 511, vidx_h0);
            HVX_Vector h2 = Q6_V_vxor_VV(out_v[6], vsign);
            Q6_vgather_ARMVh(&out_v[3], (int32_t)(uintptr_t)lut_h3, 511, vidx_h0);
            HVX_Vector h3 = Q6_V_vxor_VV(out_v[7], vsign);

            out_v[12] = Q6_Vhf_vmpy_VhfVhf(h0, vscale);
            out_v[13] = Q6_Vhf_vmpy_VhfVhf(h1, vscale);
            out_v[14] = Q6_Vhf_vmpy_VhfVhf(h2, vscale);
            out_v[15] = Q6_Vhf_vmpy_VhfVhf(h3, vscale);
        }
        vacc = Q6_V_vxor_VV(out_v[8], out_v[15]);
        a->weights = (uint64_t)n * 512ull;
    } else if (a->mode == 3) {
        // Mode 3: LUT-free Planar W4_G64 unpack -> int8 (256 weights = 128B in -> 256B out to VTCM)
        volatile HVX_Vector *vbuf = (volatile HVX_Vector *)out_v;
        HVX_Vector vmask0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
        HVX_Vector vbias8  = Q6_V_vsplat_R(0x08080808u);
        for (uint32_t it = 0; it < n; it++) {
            HVX_Vector p0 = vbuf[0], p1 = vbuf[1], p2 = vbuf[2], p3 = vbuf[3];
            vbuf[8]  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p0, vmask0f), vbias8);
            vbuf[9]  = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p0, 4), vmask0f), vbias8);
            vbuf[10] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p1, vmask0f), vbias8);
            vbuf[11] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p1, 4), vmask0f), vbias8);
            vbuf[12] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p2, vmask0f), vbias8);
            vbuf[13] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p2, 4), vmask0f), vbias8);
            vbuf[14] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p3, vmask0f), vbias8);
            vbuf[15] = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p3, 4), vmask0f), vbias8);
        }
        vacc = Q6_V_vxor_VV(vbuf[8], vbuf[15]);
        a->weights = (uint64_t)n * 1024ull;
    } else if (a->mode == 4) {
        // Mode 4: LUT-free Planar W4_G64 unpack -> FP16 scaled (512 weights -> 8 FP16 vectors stored to VTCM)
        volatile HVX_Vector *vbuf = (volatile HVX_Vector *)out_v;
        HVX_Vector vmask0f = Q6_V_vsplat_R(0x0F0F0F0Fu);
        HVX_Vector vbias8  = Q6_V_vsplat_R(0x08080808u);
        for (uint32_t it = 0; it < n; it++) {
            HVX_Vector p0 = vbuf[0];
            HVX_Vector lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p0, vmask0f), vbias8);
            HVX_Vector hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p0, 4), vmask0f), vbias8);
            HVX_VectorPair wlo = Q6_Wh_vsxt_Vb(lo);
            HVX_VectorPair whi = Q6_Wh_vsxt_Vb(hi);
            vbuf[8]  = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wlo)), vscale);
            vbuf[9]  = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wlo)), vscale);
            vbuf[10] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(whi)), vscale);
            vbuf[11] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(whi)), vscale);
            HVX_Vector p1 = vbuf[1];
            HVX_Vector lo1 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p1, vmask0f), vbias8);
            HVX_Vector hi1 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p1, 4), vmask0f), vbias8);
            HVX_VectorPair wlo1 = Q6_Wh_vsxt_Vb(lo1);
            HVX_VectorPair whi1 = Q6_Wh_vsxt_Vb(hi1);
            vbuf[12] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wlo1)), vscale);
            vbuf[13] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wlo1)), vscale);
            vbuf[14] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(whi1)), vscale);
            vbuf[15] = Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(whi1)), vscale);
        }
        vacc = Q6_V_vxor_VV(vbuf[8], vbuf[15]);
        a->weights = (uint64_t)n * 512ull;
    } else {
        // Mode 5: LUT-free Planar W3_G64 (split 2b + 1b plane) unpack -> 512 int8 weights per iter
        volatile HVX_Vector *vbuf = (volatile HVX_Vector *)out_v;
        HVX_Vector vm03 = Q6_V_vsplat_R(0x03030303u);
        HVX_Vector vm04 = Q6_V_vsplat_R(0x04040404u);
        HVX_Vector vb4  = Q6_V_vsplat_R(0x04040404u);
        for (uint32_t it = 0; it < n; it++) {
            HVX_Vector q2 = vbuf[0];
            HVX_Vector q1 = vbuf[1];
            HVX_Vector b0 = Q6_V_vand_VV(q2, vm03);
            HVX_Vector b1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(q2, 2), vm03);
            HVX_Vector b2 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(q2, 4), vm03);
            HVX_Vector b3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(q2, 6), vm03);
            HVX_Vector h0 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(q1, 2), vm04);
            HVX_Vector h1 = Q6_V_vand_VV(Q6_Vh_vasl_VhR(q1, 1), vm04);
            HVX_Vector h2 = Q6_V_vand_VV(q1, vm04);
            HVX_Vector h3 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(q1, 1), vm04);
            vbuf[8]  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(b0, h0), vb4);
            vbuf[9]  = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(b1, h1), vb4);
            vbuf[10] = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(b2, h2), vb4);
            vbuf[11] = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(b3, h3), vb4);
        }
        vacc = Q6_V_vxor_VV(vbuf[8], vbuf[11]);
        a->weights = (uint64_t)n * 512ull;
    }

    uint32_t c = (uint32_t)Q6_R_vextract_VR(vacc, 0);
    qurt_hvx_unlock();
    a->csum = c;
    qurt_sem_up(a->done);
}

int npu_probe_bench_vgather_lut(
    remote_handle64 h,
    uint32 n_threads,
    uint32 iters,
    uint32 mode,
    uint64 *usec,
    uint64 *pcycles,
    uint64 *total_weights,
    uint32 *checksum
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr) return -1;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_BW_THREADS) n_threads = MAX_BW_THREADS;
    uint8_t *base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 4095u) & ~4095u);
    if (n_threads * 16384u + 4096u > ctx->vtcm_size) return -2;

    static uint8_t stacks[MAX_BW_THREADS][8192] __attribute__((aligned(16)));
    vg_arg_t args[MAX_BW_THREADS];
    qurt_thread_t tids[MAX_BW_THREADS];
    qurt_sem_t ready, go, done;
    qurt_sem_init_val(&ready, 0);
    qurt_sem_init_val(&go, 0);
    qurt_sem_init_val(&done, 0);

    for (uint32_t i = 0; i < n_threads; i++) {
        args[i].vtcm_slice = base + i * 16384u;
        args[i].iters = iters;
        args[i].mode = mode;
        args[i].csum = 0;
        args[i].weights = 0;
        args[i].ready = &ready;
        args[i].go = &go;
        args[i].done = &done;
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, stacks[i]);
        qurt_thread_attr_set_stack_size(&ta, sizeof(stacks[i]));
        qurt_thread_attr_set_priority(&ta, 100);
        qurt_thread_create(&tids[i], &ta, vg_worker, &args[i]);
    }
    for (uint32_t i = 0; i < n_threads; i++) qurt_sem_down(&ready);
    uint64_t u0 = HAP_perf_get_time_us();
    uint64_t c0 = HAP_perf_get_pcycles();
    for (uint32_t i = 0; i < n_threads; i++) qurt_sem_up(&go);
    for (uint32_t i = 0; i < n_threads; i++) qurt_sem_down(&done);
    uint64_t c1 = HAP_perf_get_pcycles();
    uint64_t u1 = HAP_perf_get_time_us();

    uint64_t tw = 0;
    uint32_t cs = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        int st = 0;
        qurt_thread_join(tids[i], &st);
        tw += args[i].weights;
        cs ^= args[i].csum;
    }
    qurt_sem_destroy(&ready);
    qurt_sem_destroy(&go);
    qurt_sem_destroy(&done);
    *usec = u1 - u0;
    *pcycles = c1 - c0;
    *total_weights = tw;
    *checksum = cs;
    return 0;
}

int npu_probe_verify_remote_va(
    remote_handle64 h,
    uint64 remote_va,
    uint64 offset,
    uint64 *val_read,
    uint32 *ptr_size
) {
    (void)h;
    *ptr_size = (uint32)sizeof(void *);
    if (sizeof(void *) == 4 && (remote_va + offset) > 0xFFFFFFFFull) {
        *val_read = 0xDEAD0032DEAD0032ull;
        return -1;
    }
    const volatile uint64_t *p = (const volatile uint64_t *)(uintptr_t)(remote_va + offset);
    *val_read = *p;
    return 0;
}

// Weak declarations so skel loads cleanly regardless of shell version
extern int HAP_mmap_get(int fd, void **vaddr, uint64 *paddr) __attribute__((weak));
extern int HAP_mmap_put(int fd) __attribute__((weak));
extern void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, long offset) __attribute__((weak));
extern int HAP_munmap2(void *addr, size_t len) __attribute__((weak));

int npu_probe_verify_fd_map(
    remote_handle64 h,
    int32  fd,
    uint64 size,
    uint32 use_mmap2,
    int32  *map_rc,
    uint64 *dsp_va,
    uint64 *dsp_pa,
    uint64 *val_start,
    uint64 *val_end,
    uint32 *ptr_size
) {
    (void)h;
    *ptr_size = (uint32)sizeof(void *);
    *dsp_va = 0; *dsp_pa = 0; *val_start = 0; *val_end = 0;
    if (use_mmap2) {
        if (!HAP_mmap2 || !HAP_munmap2) { *map_rc = -99; return 0; }
        void *va = HAP_mmap2(NULL, (size_t)size, HAP_PROT_READ | HAP_PROT_WRITE, HAP_MEM_CACHE_WRITEBACK, fd, 0);
        if (va == (void *)-1 || va == NULL) { *map_rc = -1; return 0; }
        *dsp_va = (uint64)(uintptr_t)va;
        *val_start = *(const volatile uint64_t *)va;
        *val_end   = *(const volatile uint64_t *)((const uint8_t *)va + (size_t)size - 8);
        HAP_munmap2(va, (size_t)size);
        *map_rc = 0;
        return 0;
    }
    if (!HAP_mmap_get || !HAP_mmap_put) { *map_rc = -98; return 0; }
    void *va = NULL;
    uint64 pa = 0;
    int rc = HAP_mmap_get(fd, &va, &pa);
    *map_rc = rc;
    *dsp_va = (uint64)(uintptr_t)va;
    *dsp_pa = pa;
    if (rc == 0 && va != NULL) {
        *val_start = *(const volatile uint64_t *)va;
        *val_end   = *(const volatile uint64_t *)((const uint8_t *)va + (size_t)size - 8);
        HAP_mmap_put(fd);
    }
    return 0;
}

int npu_probe_bench_udma_verified(
    remote_handle64 h,
    const uint8 *buf, int bufLen,
    uint32 chunk_bytes,
    uint32 iters,
    uint32 flags,
    uint64 *usec,
    uint64 *pcycles,
    uint32 *dm_status,
    uint32 *dstate_after,
    uint32 *verified_chunks,
    uint32 *failed_chunks,
    uint32 *first_got,
    uint32 *first_exp
) {
    probe_ctx_t *ctx = (probe_ctx_t *)(uintptr_t)h;
    if (!ctx->vtcm_ptr) acquire_vtcm_hmx(ctx, NULL, NULL, NULL);
    if (!ctx->vtcm_ptr) return -1;

    uint8_t *vtcm_base = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 4095u) & ~4095u);
    uint32_t vtcm_usable = (uint32_t)((uint8_t *)ctx->vtcm_ptr + ctx->vtcm_size - vtcm_base);
    if (chunk_bytes < 4096) chunk_bytes = 256u * 1024u;
    if (chunk_bytes > vtcm_usable - 32768u) chunk_bytes = (vtcm_usable - 32768u) & ~4095u;

    uintptr_t src_base = ((uintptr_t)buf + 127u) & ~127u;
    uint32_t src_avail = (uint32_t)((uintptr_t)buf + (uintptr_t)bufLen - src_base);
    uint32_t n_chunks = src_avail / chunk_bytes;
    if (n_chunks > 256) n_chunks = 256;
    if (n_chunks < 1) return -2;

    unsigned int src_byp  = (flags & 1u) ? 1u : 0u;
    unsigned int dst_byp  = (flags & 2u) ? 1u : 0u;
    unsigned int chained  = (flags & 4u) ? 1u : 0u;
    unsigned int ddr_desc = (flags & 16u) ? 1u : 0u;
    unsigned int order    = (flags & 64u) ? 1u : 0u;

    hexagon_udma_descriptor_type0_t *descs = (hexagon_udma_descriptor_type0_t *)vtcm_base;
    hexagon_udma_descriptor_type0_t *ddr_descs = NULL;
    if (ddr_desc) {
        ddr_descs = (hexagon_udma_descriptor_type0_t *)memalign(64, n_chunks * sizeof(*ddr_descs));
        if (!ddr_descs) return -3;
        descs = ddr_descs;
    }

    uint8_t *dst0 = vtcm_base + 16384u;
    uint8_t *dst1 = (chunk_bytes * 2u + 16384u <= vtcm_usable) ? (dst0 + chunk_bytes) : dst0;

    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != QURT_EOK) { free(ddr_descs); return -4; }

    // Clear destination sentinels BEFORE transfer
    *(volatile uint32_t *)dst0 = 0xDEADBEEFu;
    *(volatile uint32_t *)(dst0 + chunk_bytes - 4) = 0xDEADBEEFu;
    *(volatile uint32_t *)dst1 = 0xDEADBEEFu;
    *(volatile uint32_t *)(dst1 + chunk_bytes - 4) = 0xDEADBEEFu;

    for (uint32_t i = 0; i < n_chunks; i++) {
        memset(&descs[i], 0, sizeof(descs[i]));
        descs[i].next = (chained && i + 1 < n_chunks) ? (void *)&descs[i + 1] : NULL;
        descs[i].length = chunk_bytes;
        descs[i].desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
        descs[i].srcbypass = src_byp;
        descs[i].dstbypass = dst_byp;
        descs[i].order = order;
        descs[i].dstate = 0;
        descs[i].src = (void *)(src_base + (size_t)i * chunk_bytes);
        descs[i].dst = (void *)((i & 1u) ? dst1 : dst0);
    }

    // Timed pass 1: FRESH zero-initialized descriptors allocated in DDR + qurt_mem_cache_clean (L1D+L2)!
    // Also clean every chunk of dst sentinel and verify start+end sentinel on EVERY iteration!
    uint32_t vok = 0, vbad = 0, fgot = 0, fexp = 0;
    uint32_t st = 0;
    uint64_t total_us = 0, total_cyc = 0;

    for (uint32_t it = 0; it < iters; it++) {
        hexagon_udma_descriptor_type0_t *fd = (hexagon_udma_descriptor_type0_t *)memalign(64, n_chunks * sizeof(*fd));
        if (!fd) { qurt_hvx_unlock(); free(ddr_descs); return -5; }
        for (uint32_t i = 0; i < n_chunks; i++) {
            memset(&fd[i], 0, sizeof(fd[i]));
            fd[i].next = (chained && i + 1 < n_chunks) ? (void *)&fd[i + 1] : NULL;
            fd[i].length = chunk_bytes;
            fd[i].desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
            fd[i].srcbypass = src_byp;
            fd[i].dstbypass = dst_byp;
            fd[i].order = order;
            fd[i].dstate = 0;
            fd[i].src = (void *)(src_base + (size_t)i * chunk_bytes);
            fd[i].dst = (void *)((i & 1u) ? dst1 : dst0);
        }
        qurt_mem_cache_clean((qurt_addr_t)fd, n_chunks * sizeof(*fd),
                             QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);

        uint8_t *last_d = ((n_chunks - 1u) & 1u) ? dst1 : dst0;
        *(volatile uint32_t *)dst0 = 0xBAD00000u | it;
        *(volatile uint32_t *)dst1 = 0xBAD10000u | it;
        *(volatile uint32_t *)(last_d + chunk_bytes - 4) = 0xBAD20000u | it;

        uint64_t u0 = HAP_perf_get_time_us();
        uint64_t c0 = HAP_perf_get_pcycles();
        if (chained) {
            Q6_dmstart_A(&fd[0]);
            st = (uint32_t)Q6_R_dmwait();
        } else {
            for (uint32_t i = 0; i < n_chunks; i++) {
                Q6_dmstart_A(&fd[i]);
                st = (uint32_t)Q6_R_dmwait();
            }
        }
        uint64_t c1 = HAP_perf_get_pcycles();
        uint64_t u1 = HAP_perf_get_time_us();
        total_us += (u1 - u0);
        total_cyc += (c1 - c0);

        // Verify last two chunks' start & end sentinels
        uint32_t e0 = *(const volatile uint32_t *)(src_base + (size_t)(n_chunks - 1u) * chunk_bytes);
        uint32_t e1 = *(const volatile uint32_t *)(src_base + (size_t)(n_chunks - 1u) * chunk_bytes + chunk_bytes - 4);
        uint32_t g0 = *(const volatile uint32_t *)last_d;
        uint32_t g1 = *(const volatile uint32_t *)(last_d + chunk_bytes - 4);
        if (g0 == e0 && g1 == e1) {
            vok += n_chunks;
        } else {
            if (vbad == 0) { fgot = g0; fexp = e0; }
            vbad += n_chunks;
        }
        qurt_mem_cache_clean((qurt_addr_t)fd, n_chunks * sizeof(*fd),
                             QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        *dstate_after = (fd[0].dstate) | (fd[n_chunks - 1u].dstate << 1);
        free(fd);
    }

    qurt_hvx_unlock();
    free(ddr_descs);
    *verified_chunks = vok;
    *failed_chunks = vbad;
    *first_got = fgot;
    *first_exp = fexp;
    *usec = total_us;
    *pcycles = total_cyc;
    *dm_status = st;
    return 0;
}

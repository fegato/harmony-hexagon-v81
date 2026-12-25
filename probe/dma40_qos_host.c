/* SPDX-License-Identifier: Apache-2.0 */
/*
 * dma40_qos_host.c — Android aarch64 standalone probe for SM8850 Hexagon v81:
 *   1. FastRPC low-latency QoS RTT (DSPRPC_CONTROL_LATENCY: DISABLE / PM_QOS / ADAPTIVE_QOS / RPC_POLL_QOS)
 *   2. 40-bit User-DMA (dma_descriptor_2d, desc_type=10) + HAP_mem_request(HAP_MEM_FLAGS_EXTENDED_MAP)
 *      testing > 3.50 GiB simultaneous mapping (up to 7.5 GiB safely) + sustained DDR->VTCM GB/s.
 *   3. Optional 2x Unsigned PD session check (FASTRPC_RESERVE_NEW_SESSION / &_session=1).
 *
 * Run on device (when holding ADB lock):
 *   ADSP_LIBRARY_PATH=/data/local/tmp/npu_probe LD_LIBRARY_PATH=/vendor/lib64:/system/lib64 \
 *     /data/local/tmp/npu_probe/dma40_qos_probe [--qos-only] [--dma-only] [--max-gb 7.5] [--no-dual-pd]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <dlfcn.h>
#include <sched.h>
#include "remote.h"
#include "rpcmem.h"
#include "dma40_qos_probe.h"

typedef int (*fastrpc_mmap_fn)(int domain, int fd, void *addr, int offset, size_t length, int flags);
typedef int (*fastrpc_munmap_fn)(int domain, int fd, void *addr, size_t length);
typedef int (*fastrpc_mem_req_fn)(fastrpc_mem_req_payload *payload);

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static long read_meminfo_kb(const char *key) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    size_t klen = strlen(key);
    long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) == 0 && line[klen] == ':') {
            sscanf(line + klen + 1, "%ld", &val);
            break;
        }
    }
    fclose(f);
    return val;
}

static double read_batt_temp_c(void) {
    FILE *f = fopen("/sys/class/power_supply/battery/temp", "r");
    if (!f) return -999.0;
    long v = -9990;
    if (fscanf(f, "%ld", &v) != 1) v = -9990;
    fclose(f);
    return (double)v / 10.0;
}

static inline void arm64_clean_poc(const void *ptr, size_t len) {
    uintptr_t p = (uintptr_t)ptr & ~63ull;
    uintptr_t end = (uintptr_t)ptr + len;
    for (; p < end; p += 64u) {
        __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void print_rtt(const char *tag, double *v, int n) {
    if (n <= 0) return;
    double *t = (double *)malloc((size_t)n * sizeof(double));
    memcpy(t, v, (size_t)n * sizeof(double));
    qsort(t, (size_t)n, sizeof(double), cmp_dbl);
    double s = 0.0;
    for (int i = 0; i < n; i++) s += t[i];
    double p50 = (n & 1) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
    double p95 = t[(int)((n - 1) * 0.95)];
    double p99 = t[(int)((n - 1) * 0.99)];
    printf("  %-34s | min=%6.1f p50=%6.1f mean=%6.1f p95=%6.1f p99=%6.1f max=%7.1f us (n=%d)\n",
           tag, t[0], p50, s / n, p95, p99, t[n - 1], n);
    free(t);
}

static void query_cap(const char *name, uint32_t attr_id) {
    struct remote_dsp_capability cap;
    memset(&cap, 0, sizeof(cap));
    cap.domain = CDSP_DOMAIN_ID;
    cap.attribute_ID = attr_id;
    int rc = remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
    if (rc == 0) {
        printf("  %-30s = %u (0x%x)\n", name, cap.capability, cap.capability);
    } else {
        printf("  %-30s = ERR 0x%x (%d)\n", name, (unsigned)rc, rc);
    }
}

static uint64_t make_sentinel(uint32_t slab_idx, uint64_t off, uint32_t tag) {
    return ((uint64_t)tag << 48) | ((uint64_t)(slab_idx & 0xFFFFu) << 32) | ((off >> 3) & 0xFFFFFFFFull);
}

static int host_map_buf(fastrpc_mmap_fn p_mmap, fastrpc_mem_req_fn p_mreq,
                        int use_mreq, int fd, void *ptr, size_t sz, int flag) {
    if (use_mreq) {
        if (!p_mreq) return -99;
        fastrpc_mem_req_payload req;
        memset(&req, 0, sizeof(req));
        req.request_id = FASTRPC_MEM_MAP;
        req.mmap.effec_domain_id = CDSP_DOMAIN_ID;
        req.mmap.fd = fd;
        req.mmap.length = sz;
        req.mmap.flags = (enum fastrpc_map_flags)flag;
        req.mmap.attrs = FASTRPC_MAP_ATTR_DEFAULT;
        return p_mreq(&req);
    }
    if (!p_mmap) return -98;
    return p_mmap(CDSP_DOMAIN_ID, fd, ptr, 0, sz, flag);
}

static int host_unmap_buf(fastrpc_munmap_fn p_munmap, fastrpc_mem_req_fn p_mreq,
                          int use_mreq, int fd, void *ptr, size_t sz) {
    if (use_mreq) {
        if (!p_mreq) return -99;
        fastrpc_mem_req_payload req;
        memset(&req, 0, sizeof(req));
        req.request_id = FASTRPC_MEM_UNMAP;
        req.munmap.effec_domain_id = CDSP_DOMAIN_ID;
        req.munmap.fd = fd;
        req.munmap.attrs = FASTRPC_MAP_ATTR_DEFAULT;
        return p_mreq(&req);
    }
    if (!p_munmap) return -98;
    return p_munmap(CDSP_DOMAIN_ID, fd, ptr, sz);
}

/* =========================================================================
 * Section 1: FastRPC Low-Latency QoS RTT Probe
 * ========================================================================= */
static void run_qos_suite(remote_handle64 h) {
    printf("\n=== [1] FASTRPC LOW-LATENCY QoS RTT PROBE (DSPRPC_CONTROL_LATENCY) ===\n");
    printf("  Note: Hexagon SDK 6.7 remote.h defines RPC_POLL_QOS (enum=%d) inside\n", RPC_POLL_QOS);
    printf("        DSPRPC_CONTROL_LATENCY (there is no FASTRPC_POLL_MODE session req ID).\n");

    struct { uint32_t enable; uint32_t lat_us; const char *name; } cfgs[] = {
        { RPC_DISABLE_QOS,  0,     "RPC_DISABLE_QOS (default)" },
        { RPC_PM_QOS,       100,   "RPC_PM_QOS (lat=100 us)" },
        { RPC_ADAPTIVE_QOS, 100,   "RPC_ADAPTIVE_QOS (lat=100 us)" },
        { RPC_POLL_QOS,     200,   "RPC_POLL_QOS (poll=200 us)" },
        { RPC_POLL_QOS,     1000,  "RPC_POLL_QOS (poll=1000 us)" },
        { RPC_POLL_QOS,     5000,  "RPC_POLL_QOS (poll=5000 us)" },
        { RPC_POLL_QOS,     10000, "RPC_POLL_QOS (poll=10000 us)" },
    };

    double samples[200];
    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ci++) {
        struct remote_rpc_control_latency lc;
        lc.enable  = cfgs[ci].enable;
        lc.latency = cfgs[ci].lat_us;
        int rc64 = remote_handle64_control(h, DSPRPC_CONTROL_LATENCY, &lc, sizeof(lc));
        int rc32 = 0;
        if (rc64 != 0) {
            rc32 = remote_handle_control(DSPRPC_CONTROL_LATENCY, &lc, sizeof(lc));
        }
        printf("  -- %s [h64_rc=0x%x%s] --\n", cfgs[ci].name, (unsigned)rc64,
               (rc64 != 0) ? (rc32 == 0 ? ", h32_rc=0x0" : ", h32_rc=ERR") : "");
        if (rc64 != 0 && rc32 != 0) {
            printf("     (skipped: both remote_handle64_control & remote_handle_control failed, h32=0x%x)\n",
                   (unsigned)rc32);
            continue;
        }

        uint32_t echo = 0; uint64_t dus = 0;
        for (int i = 0; i < 20; i++) dma40_qos_probe_ping_noop(h, (uint32_t)i, &echo, &dus);

        /* a) Back-to-back null RPC (N=200) */
        for (int i = 0; i < 200; i++) {
            double t0 = now_us();
            dma40_qos_probe_ping_noop(h, (uint32_t)i, &echo, &dus);
            samples[i] = now_us() - t0;
        }
        print_rtt("noop back-to-back", samples, 200);

        /* b) 1 ms idle gap between RPCs (exposes C-state wakeup latency, N=60) */
        for (int i = 0; i < 60; i++) {
            usleep(1000);
            double t0 = now_us();
            dma40_qos_probe_ping_noop(h, (uint32_t)i, &echo, &dus);
            samples[i] = now_us() - t0;
        }
        print_rtt("noop after 1 ms idle gap", samples, 60);

        /* c) 50 us busy DSP spin kernel (reports overhead = RTT - actual_dsp_us, N=80) */
        uint32_t act = 0;
        for (int i = 0; i < 10; i++) dma40_qos_probe_spin_work(h, 50, &act);
        for (int i = 0; i < 80; i++) {
            double t0 = now_us();
            dma40_qos_probe_spin_work(h, 50, &act);
            double rtt = now_us() - t0;
            samples[i] = rtt - (double)act;
        }
        print_rtt("spin(50us) overhead (RTT-dsp)", samples, 80);
    }

    /* Reset back to PM_QOS 100 us for the DMA probe (safe & snappy) */
    struct remote_rpc_control_latency rst = { RPC_DISABLE_QOS, 0 };
    remote_handle64_control(h, DSPRPC_CONTROL_LATENCY, &rst, sizeof(rst));
    fflush(stdout);
}

/* =========================================================================
 * Section 2..4: 40-bit User-DMA (desc_type=10) + Extended VA Mapping Suite
 * ========================================================================= */
static void run_dma40_suite(remote_handle64 h, fastrpc_mmap_fn p_mmap,
                            fastrpc_munmap_fn p_munmap, fastrpc_mem_req_fn p_mreq,
                            double max_gb) {
    /* Pin caller to a perf/prime core for clean timing */
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(6, &set);
    sched_setaffinity(0, sizeof(set), &set);

    /* --- Section 2: 32-bit VA descriptor control check (desc_mode 0, 9, 10, 11) --- */
    printf("\n=== [2] 2D DESCRIPTOR CONTROL CHECK ON 32-BIT VA (64 MiB, src_upper=0) ===\n");
    const size_t CTRL_SZ = 64ull * 1024 * 1024;
    uint8_t *ctrl = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, CTRL_SZ);
    if (!ctrl) { printf("  FATAL: ctrl 64 MiB alloc failed\n"); return; }
    int cfd = rpcmem_to_fd(ctrl);
    uint64_t c_e0 = make_sentinel(0xCC, 0, 0x40B1);
    uint64_t c_e1 = make_sentinel(0xCC, (1024u * 1024u) - 8u, 0xE4D0);
    *(uint64_t *)(ctrl + 0) = c_e0;
    *(uint64_t *)(ctrl + 1024u * 1024u - 8u) = c_e1;
    /* Also populate last 1 MiB chunk for BW check */
    uint64_t c_last0 = make_sentinel(0xCC, CTRL_SZ - 1024u * 1024u, 0x40B1);
    uint64_t c_last1 = make_sentinel(0xCC, CTRL_SZ - 8u, 0xE4D0);
    *(uint64_t *)(ctrl + CTRL_SZ - 1024u * 1024u) = c_last0;
    *(uint64_t *)(ctrl + CTRL_SZ - 8u) = c_last1;
    arm64_clean_poc(ctrl, 64);
    arm64_clean_poc(ctrl + 1024u * 1024u - 64u, 64);
    arm64_clean_poc(ctrl + CTRL_SZ - 1024u * 1024u, 64);
    arm64_clean_poc(ctrl + CTRL_SZ - 64u, 64);

    int hrc = host_map_buf(p_mmap, p_mreq, 0, cfd, ctrl, CTRL_SZ, FASTRPC_MAP_FD);
    int32_t drc = -1, ofl = 0; uint64_t c_va = 0, c_pa = 0, olen = 0; uint32_t sid = 0;
    if (hrc == 0) {
        dma40_qos_probe_ext_map_fd(h, cfd, CTRL_SZ, 5u, &drc, &c_va, &c_pa, &sid, &ofl, &olen);
    }
    printf("  ctrl 64MiB MAP_FD hrc=0x%x drc=0x%x dsp_va=0x%010llx dsp_pa=0x%llx\n",
           (unsigned)hrc, (unsigned)drc, (unsigned long long)c_va, (unsigned long long)c_pa);

    int desc10_ctrl_ok = 0;
    if (hrc == 0 && drc == 0 && c_va != 0) {
        uint32_t dmodes[4] = { 0u, 9u, 10u, 11u };
        const char *dnames[4] = {
            "mode=0  (1D Type-0, dmwait)",
            "mode=9  (2D Type-9 32b, dmwait)",
            "mode=10 (2D Type-10 40b, dmwait)",
            "mode=11 (2D Type-10 40b, dmpoll)",
        };
        for (int i = 0; i < 4; i++) {
            int32_t urc = -1; uint32_t st = 0, ds = 0; uint64_t w0 = 0, w1 = 0, us = 0;
            int rpc = dma40_qos_probe_udma_read_verify(h, c_va, 0, 1024u * 1024u, dmodes[i], 1u,
                                                       &urc, &st, &ds, &w0, &w1, &us);
            int ok = (rpc == 0 && urc == 0 && w0 == c_e0 && w1 == c_e1 && ds == 1u);
            printf("  %-34s: rpc=0x%x rc=%d st=0x%x done=%u %4llu us | %s (w0=0x%016llx w1=0x%016llx)\n",
                   dnames[i], (unsigned)rpc, urc, st, ds, (unsigned long long)us,
                   ok ? "PASS" : "FAIL", (unsigned long long)w0, (unsigned long long)w1);
            if (rpc == (int)0x8000040d || rpc == 0x27) {
                printf("  FATAL: DSP PD crashed during descriptor control check!\n");
                return;
            }
            if (dmodes[i] == 10u && ok) desc10_ctrl_ok = 1;
        }

        /* Quick 32-bit BW baseline (64 MiB x 8 = 512 MiB, 1 MiB chunks) */
        struct { uint32_t dm; uint32_t link; const char *lbl; } bctrl[] = {
            { 0u,  0u, "32b 1D Type-0  dmstart-chain" },
            { 9u,  0u, "32b 2D Type-9  dmstart-chain" },
            { 10u, 0u, "32b 2D Type-10 dmstart-chain" },
            { 10u, 1u, "32b 2D Type-10 dmlink-chain " },
        };
        for (int i = 0; i < 4; i++) {
            int32_t brc = -1; uint64_t us = 0, cyc = 0, lw0 = 0, lw1 = 0;
            uint32_t st = 0, ds = 0, nc = 0;
            int rpc = dma40_qos_probe_udma_bench_40(h, c_va, CTRL_SZ, 1024u * 1024u, 8u,
                                                    bctrl[i].dm, 1u, bctrl[i].link,
                                                    &brc, &us, &cyc, &st, &ds, &nc, &lw0, &lw1);
            double gb = (rpc == 0 && brc == 0 && us > 0) ? ((double)nc * 1048576.0 * 8.0) / (us * 1e3) : 0.0;
            int ok = (rpc == 0 && brc == 0 && lw0 == c_last0 && lw1 == c_last1);
            printf("  BW %-30s: %6llu us => %6.2f GB/s | ds=0x%x st=0x%x | %s\n",
                   bctrl[i].lbl, (unsigned long long)us, gb, ds, st, ok ? "EXACT" : "MISMATCH");
        }
        int32_t urc = 0;
        dma40_qos_probe_ext_unmap_va(h, cfd, c_va, CTRL_SZ, 5u, &urc);
    }
    if (hrc == 0) host_unmap_buf(p_munmap, p_mreq, 0, cfd, ctrl, CTRL_SZ);
    rpcmem_free(ctrl);
    fflush(stdout);

    /* --- Section 3: Single-slab 16 MiB Extended Map Matrix --- */
    printf("\n=== [3] SINGLE-SLAB (16 MiB) EXTENDED MAP HOST x DSP MATRIX ===\n");
    const size_t TEST_SZ = 16ull * 1024 * 1024;
    uint8_t *tbuf = (uint8_t *)rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, TEST_SZ);
    if (!tbuf) { printf("  FATAL: 16 MiB alloc failed\n"); return; }
    int tfd = rpcmem_to_fd(tbuf);
    uint64_t t_e0 = make_sentinel(0x16, 0, 0x40B1);
    uint64_t t_e1 = make_sentinel(0x16, 4096u - 8u, 0xE4D0);
    uint64_t t_end0 = make_sentinel(0x16, TEST_SZ - 4096u, 0x40B1);
    uint64_t t_end1 = make_sentinel(0x16, TEST_SZ - 8u, 0xE4D0);
    *(uint64_t *)(tbuf + 0) = t_e0;
    *(uint64_t *)(tbuf + 4096u - 8u) = t_e1;
    *(uint64_t *)(tbuf + TEST_SZ - 4096u) = t_end0;
    *(uint64_t *)(tbuf + TEST_SZ - 8u) = t_end1;
    arm64_clean_poc(tbuf, 4096);
    arm64_clean_poc(tbuf + TEST_SZ - 4096u, 4096);

    typedef struct {
        int use_mreq;
        int host_flag;
        uint32_t dsp_mode;
        const char *label;
        int ok;
        int is_hi40;
    } map_combo_t;

    map_combo_t mcs[] = {
        { 0, FASTRPC_MAP_FD_DELAYED_EXTENDED, 0u, "mmap(DELAYED_EXT=18) + MEM_MAP(EXT,NS|R)",   0, 0 },
        { 0, FASTRPC_MAP_FD_DELAYED_EXTENDED, 1u, "mmap(DELAYED_EXT=18) + MEM_MAP(EXT,WB|R)",   0, 0 },
        { 0, FASTRPC_MAP_FD_DELAYED_EXTENDED, 2u, "mmap(DELAYED_EXT=18) + MEM_MAP(EXT,NS|RW)",  0, 0 },
        { 0, FASTRPC_MAP_FD_DELAYED_EXTENDED, 4u, "mmap(DELAYED_EXT=18) + RESERVE+MAP(EXT)",    0, 0 },
        { 0, FASTRPC_MAP_FD_EXTENDED,         3u, "mmap(EXTENDED=17)    + GET_FD_INFO",         0, 0 },
        { 0, FASTRPC_MAP_FD_EXTENDED,         0u, "mmap(EXTENDED=17)    + MEM_MAP(EXT,NS|R)",   0, 0 },
        { 1, FASTRPC_MAP_FD_DELAYED_EXTENDED, 0u, "mem_req(DELAYED_EXT) + MEM_MAP(EXT,NS|R)",   0, 0 },
        { 1, FASTRPC_MAP_FD_EXTENDED,         3u, "mem_req(EXTENDED)    + GET_FD_INFO",         0, 0 },
        { 0, FASTRPC_MAP_FD_DELAYED,          0u, "mmap(DELAYED=3)      + MEM_MAP(EXT,NS|R)",   0, 0 },
        { 0, FASTRPC_MAP_FD_NOMAP,            0u, "mmap(NOMAP=16)       + MEM_MAP(EXT,NS|R)",   0, 0 },
        { 0, FASTRPC_MAP_FD_DELAYED,          6u, "mmap(DELAYED=3)      + MEM_MAP(32b,WB|R)",   0, 0 },
    };
    const int n_mcs = (int)(sizeof(mcs) / sizeof(mcs[0]));
    int best_idx = -1;

    for (int i = 0; i < n_mcs; i++) {
        int mrc = host_map_buf(p_mmap, p_mreq, mcs[i].use_mreq, tfd, tbuf, TEST_SZ, mcs[i].host_flag);
        if (mrc != 0) {
            printf("  %-44s | host_rc=0x%08x (FAIL)\n", mcs[i].label, (unsigned)mrc);
            continue;
        }
        int32_t gdrc = -1, gofl = 0; uint64_t gva = 0, gpa = 0, golen = 0; uint32_t gsid = 0;
        dma40_qos_probe_ext_map_fd(h, tfd, TEST_SZ, mcs[i].dsp_mode, &gdrc, &gva, &gpa, &gsid, &gofl, &golen);
        if (gdrc != 0 || gva == 0) {
            printf("  %-44s | host=OK dsp_rc=0x%08x va=0x%llx\n",
                   mcs[i].label, (unsigned)gdrc, (unsigned long long)gva);
            host_unmap_buf(p_munmap, p_mreq, mcs[i].use_mreq, tfd, tbuf, TEST_SZ);
            continue;
        }
        uint32_t hi8 = (uint32_t)(gva >> 32);
        const char *dma_str = "SKIP";
        int dma_ok = 0;
        if (desc10_ctrl_ok || hi8 == 0) {
            int32_t urc0 = -1, urc1 = -1; uint32_t st0 = 0, st1 = 0, ds0 = 0, ds1 = 0;
            uint64_t w0 = 0, w1 = 0, e0 = 0, e1 = 0, us0 = 0, us1 = 0;
            int r0 = dma40_qos_probe_udma_read_verify(h, gva, 0, 4096u, 10u, 1u,
                                                      &urc0, &st0, &ds0, &w0, &w1, &us0);
            int r1 = (r0 == 0 && urc0 == 0)
                ? dma40_qos_probe_udma_read_verify(h, gva, TEST_SZ - 4096u, 4096u, 10u, 1u,
                                                   &urc1, &st1, &ds1, &e0, &e1, &us1)
                : -1;
            if (r0 == (int)0x8000040d || r1 == (int)0x8000040d) {
                printf("  %-44s | va=0x%010llx (hi=0x%02x) -> uDMA CRASH 0x8000040d!\n",
                       mcs[i].label, (unsigned long long)gva, hi8);
                rpcmem_free(tbuf);
                return;
            }
            dma_ok = (r0 == 0 && r1 == 0 && urc0 == 0 && urc1 == 0 &&
                      w0 == t_e0 && w1 == t_e1 && e0 == t_end0 && e1 == t_end1);
            dma_str = dma_ok ? "uDMA40=MATCH!" : "uDMA40=MISMATCH";
        }
        printf("  %-44s | va=0x%010llx (hi=0x%02x) pa=0x%llx sid=%u fl=0x%x | %s\n",
               mcs[i].label, (unsigned long long)gva, hi8,
               (unsigned long long)gpa, gsid, (unsigned)gofl, dma_str);
        if (dma_ok && mcs[i].dsp_mode != 6u) {
            mcs[i].ok = 1;
            mcs[i].is_hi40 = (hi8 != 0);
            if (best_idx < 0 || (hi8 != 0 && !mcs[best_idx].is_hi40)) best_idx = i;
        }
        int32_t unrc = 0;
        dma40_qos_probe_ext_unmap_va(h, tfd, gva, TEST_SZ, mcs[i].dsp_mode, &unrc);
        host_unmap_buf(p_munmap, p_mreq, mcs[i].use_mreq, tfd, tbuf, TEST_SZ);
    }
    rpcmem_free(tbuf);
    fflush(stdout);

    /* --- Section 4: Multi-GB Simultaneous 40-bit Mapping Ceiling (> 3.50 GiB!) --- */
    printf("\n=== [4] MULTI-GB SIMULTANEOUS 40-BIT MAPPING CEILING (target <= %.1f GiB, guard MemAvail >= 1.5 GiB) ===\n",
           max_gb);
    const size_t SLAB = 512ull * 1024 * 1024;
    int max_slabs = (int)(max_gb * 2.0 + 0.01);
    if (max_slabs > 16) max_slabs = 16;
    if (max_slabs < 2) max_slabs = 2;

    void *slabs[16] = {0};
    int   sfds[16];
    int   n_alloc = 0;
    printf("  MemAvailable before alloc: %.2f GiB | SwapFree: %.2f GiB\n",
           read_meminfo_kb("MemAvailable") / 1048576.0,
           read_meminfo_kb("SwapFree") / 1048576.0);
    for (int i = 0; i < max_slabs; i++) {
        sfds[i] = -1;
        long av_kb = read_meminfo_kb("MemAvailable");
        if (av_kb > 0 && av_kb < 1536 * 1024) {
            printf("  [guard] Stopping alloc at %d x 512 MiB = %.1f GiB (MemAvail=%.2f GiB)\n",
                   n_alloc, n_alloc * 0.5, av_kb / 1048576.0);
            break;
        }
        void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, SLAB);
        if (!p) { printf("  rpcmem_alloc2 failed at slab %d\n", i); break; }
        uint8_t *b = (uint8_t *)p;
        /* Touch first, middle (256 MiB), and last page + clean cache so bypass-DMA sees DDR */
        *(uint64_t *)(b + 0)                   = make_sentinel((uint32_t)i, 0, 0x40B1);
        *(uint64_t *)(b + 4096u - 8u)          = make_sentinel((uint32_t)i, 4096u - 8u, 0xE4D0);
        *(uint64_t *)(b + SLAB/2u)             = make_sentinel((uint32_t)i, SLAB/2u, 0x40B1);
        *(uint64_t *)(b + SLAB/2u + 4096u - 8) = make_sentinel((uint32_t)i, SLAB/2u + 4096u - 8, 0xE4D0);
        *(uint64_t *)(b + SLAB - 4096u)        = make_sentinel((uint32_t)i, SLAB - 4096u, 0x40B1);
        *(uint64_t *)(b + SLAB - 8u)           = make_sentinel((uint32_t)i, SLAB - 8u, 0xE4D0);
        /* Also populate last 1 MiB of first 128 MiB region for BW benchmark */
        const size_t BW_SZ = 128ull * 1024 * 1024;
        *(uint64_t *)(b + BW_SZ - 1024u * 1024u) = make_sentinel((uint32_t)i, BW_SZ - 1024u * 1024u, 0xB41D);
        *(uint64_t *)(b + BW_SZ - 8u)            = make_sentinel((uint32_t)i, BW_SZ - 8u, 0xB4E4);
        arm64_clean_poc(b, 4096);
        arm64_clean_poc(b + SLAB/2u, 4096);
        arm64_clean_poc(b + SLAB - 4096u, 4096);
        arm64_clean_poc(b + BW_SZ - 1024u * 1024u, 64);
        arm64_clean_poc(b + BW_SZ - 64u, 64);
        slabs[i] = p;
        sfds[i] = rpcmem_to_fd(p);
        n_alloc++;
    }
    printf("  Allocated %d x 512 MiB = %.1f GiB (MemAvail=%.2f GiB | SwapFree=%.2f GiB)\n",
           n_alloc, n_alloc * 0.5,
           read_meminfo_kb("MemAvailable") / 1048576.0,
           read_meminfo_kb("SwapFree") / 1048576.0);

    if (best_idx < 0) {
        printf("  WARNING: No extended map combo succeeded on 16 MiB! Retrying raw DELAYED_EXT + EXTENDED sweep for diagnostics...\n");
    }

    int tested_combos = 0;
    for (int ci = 0; ci < n_mcs; ci++) {
        if (mcs[ci].dsp_mode == 6u) continue;
        if (best_idx >= 0 && !mcs[ci].ok) continue;
        /* Avoid redundant slow sweeps: test best + up to 2 distinct working host flags */
        if (best_idx >= 0 && ci != best_idx && tested_combos >= 3) continue;
        if (best_idx < 0 && !(ci == 0 || ci == 4)) continue;
        tested_combos++;

        printf("\n  -- Sweep: %s --\n", mcs[ci].label);
        uint64_t mapped_va[16] = {0};
        int host_mapped = 0, dsp_mapped = 0, verified_ok = 0;
        for (int i = 0; i < n_alloc; i++) {
            int mrc = host_map_buf(p_mmap, p_mreq, mcs[ci].use_mreq, sfds[i], slabs[i], SLAB, mcs[ci].host_flag);
            if (mrc != 0) {
                printf("    slab[%2d] (%.1f GiB mapped) HOST map FAILED rc=0x%08x\n",
                       i, dsp_mapped * 0.5, (unsigned)mrc);
                break;
            }
            host_mapped++;
            int32_t gdrc = -1, gofl = 0; uint64_t gva = 0, gpa = 0, golen = 0; uint32_t gsid = 0;
            dma40_qos_probe_ext_map_fd(h, sfds[i], SLAB, mcs[ci].dsp_mode, &gdrc, &gva, &gpa, &gsid, &gofl, &golen);
            if (gdrc != 0 || gva == 0) {
                printf("    slab[%2d] (%.1f GiB mapped) DSP map FAILED rc=0x%08x va=0x%llx\n",
                       i, dsp_mapped * 0.5, (unsigned)gdrc, (unsigned long long)gva);
                break;
            }
            mapped_va[i] = gva;
            dsp_mapped++;

            int32_t u0=-1, u1=-1, u2=-1; uint32_t s0=0,s1=0,s2=0, d0=0,d1=0,d2=0;
            uint64_t a0=0,a1=0, b0=0,b1=0, c0=0,c1=0, t0=0,t1=0,t2=0;
            dma40_qos_probe_udma_read_verify(h, gva, 0, 4096u, 10u, 1u, &u0, &s0, &d0, &a0, &a1, &t0);
            dma40_qos_probe_udma_read_verify(h, gva, SLAB/2u, 4096u, 10u, 1u, &u1, &s1, &d1, &b0, &b1, &t1);
            dma40_qos_probe_udma_read_verify(h, gva, SLAB - 4096u, 4096u, 10u, 1u, &u2, &s2, &d2, &c0, &c1, &t2);
            int ok = (u0==0 && u1==0 && u2==0 &&
                      a0 == make_sentinel((uint32_t)i, 0, 0x40B1) &&
                      a1 == make_sentinel((uint32_t)i, 4096u - 8u, 0xE4D0) &&
                      b0 == make_sentinel((uint32_t)i, SLAB/2u, 0x40B1) &&
                      b1 == make_sentinel((uint32_t)i, SLAB/2u + 4096u - 8, 0xE4D0) &&
                      c0 == make_sentinel((uint32_t)i, SLAB - 4096u, 0x40B1) &&
                      c1 == make_sentinel((uint32_t)i, SLAB - 8u, 0xE4D0));
            if (ok) verified_ok++;
            printf("    slab[%2d] (%.1f GiB): fd=%2d va=0x%010llx (hi=0x%02x) pa=0x%llx | start/mid/end=%s\n",
                   i, dsp_mapped * 0.5, sfds[i], (unsigned long long)gva, (unsigned)(gva >> 32),
                   (unsigned long long)gpa, ok ? "3/3 MATCH" : "MISMATCH!");
        }
        printf("    ==> RESULT: %d/%d slabs mapped (%.1f GiB), %d/%d 40-bit uDMA verified! %s\n",
               dsp_mapped, n_alloc, dsp_mapped * 0.5, verified_ok, dsp_mapped,
               (verified_ok >= 8) ? "[BROKE 3.50 GiB WALL!!]" : "[<= 3.50 GiB]");

        /* Sustained bandwidth on highest verified extended slab (especially if >= slab[7] / >3.5 GiB!) */
        if (ci == best_idx && dsp_mapped > 0 && verified_ok == dsp_mapped) {
            int hi_i = dsp_mapped - 1;
            const size_t BW_SZ = 128ull * 1024 * 1024;
            uint64_t ex0 = make_sentinel((uint32_t)hi_i, BW_SZ - 1024u * 1024u, 0xB41D);
            uint64_t ex1 = make_sentinel((uint32_t)hi_i, BW_SZ - 8u, 0xB4E4);
            printf("    -- Sustained 40-bit uDMA BW on slab[%d] va=0x%010llx (128 MiB x 8 = 1.0 GiB) --\n",
                   hi_i, (unsigned long long)mapped_va[hi_i]);
            struct { uint32_t byp; uint32_t link; const char *lbl; } bcs[] = {
                { 1u, 0u, "Type-10 srcbypass=1 dmstart-chain" },
                { 1u, 1u, "Type-10 srcbypass=1 dmlink-chain " },
                { 0u, 0u, "Type-10 cached      dmstart-chain" },
            };
            for (int bi = 0; bi < 3; bi++) {
                int32_t brc=-1; uint64_t us=0, cyc=0, lw0=0, lw1=0; uint32_t st=0, ds=0, nc=0;
                dma40_qos_probe_udma_bench_40(h, mapped_va[hi_i], BW_SZ, 1024u * 1024u, 8u,
                                              10u, bcs[bi].byp, bcs[bi].link,
                                              &brc, &us, &cyc, &st, &ds, &nc, &lw0, &lw1);
                double gb = (brc == 0 && us > 0) ? ((double)nc * 1048576.0 * 8.0) / (us * 1e3) : 0.0;
                printf("      %-35s: %6llu us => %6.2f GB/s | ds=0x%x st=0x%x | %s\n",
                       bcs[bi].lbl, (unsigned long long)us, gb, ds, st,
                       (brc == 0 && lw0 == ex0 && lw1 == ex1) ? "EXACT" : "MISMATCH");
            }

            /* Re-verify slab[0] is still intact while slab[hi_i] is mapped (no aliasing!) */
            int32_t u0=-1; uint32_t s0=0, d0=0; uint64_t a0=0, a1=0, t0=0;
            dma40_qos_probe_udma_read_verify(h, mapped_va[0], 0, 4096u, 10u, 1u, &u0, &s0, &d0, &a0, &a1, &t0);
            printf("    Cross-check slab[0] while slab[%d] active: %s (got=0x%016llx)\n",
                   hi_i, (u0 == 0 && a0 == make_sentinel(0, 0, 0x40B1)) ? "MATCH (zero aliasing)" : "FAIL",
                   (unsigned long long)a0);
        }

        /* Unmap all DSP & host mappings cleanly */
        for (int i = 0; i < dsp_mapped; i++) {
            int32_t unrc = 0;
            dma40_qos_probe_ext_unmap_va(h, sfds[i], mapped_va[i], SLAB, mcs[ci].dsp_mode, &unrc);
        }
        for (int i = 0; i < host_mapped; i++) {
            host_unmap_buf(p_munmap, p_mreq, mcs[ci].use_mreq, sfds[i], slabs[i], SLAB);
        }
        fflush(stdout);
    }

    /* Mixed test: 2.0 GiB pinned 32-bit (FASTRPC_MAP_FD) + remaining slabs as 40-bit extended */
    if (best_idx >= 0 && n_alloc >= 8) {
        printf("\n  -- MIXED TIER-1 (4x512MiB = 2.0 GiB 32-bit MAP_FD) + EXTENDED 40-bit (%s) --\n",
               mcs[best_idx].label);
        uint64_t mva[16] = {0};
        int n32 = 0, next_h = 0, next_d = 0;
        for (int i = 0; i < 4; i++) {
            if (host_map_buf(p_mmap, p_mreq, 0, sfds[i], slabs[i], SLAB, FASTRPC_MAP_FD) != 0) break;
            int32_t gdrc=-1, gofl=0; uint64_t gva=0, gpa=0, golen=0; uint32_t gsid=0;
            dma40_qos_probe_ext_map_fd(h, sfds[i], SLAB, 5u, &gdrc, &gva, &gpa, &gsid, &gofl, &golen);
            if (gdrc != 0) { host_unmap_buf(p_munmap, p_mreq, 0, sfds[i], slabs[i], SLAB); break; }
            mva[i] = gva; n32++;
        }
        for (int i = 4; i < n_alloc; i++) {
            int mrc = host_map_buf(p_mmap, p_mreq, mcs[best_idx].use_mreq, sfds[i], slabs[i], SLAB, mcs[best_idx].host_flag);
            if (mrc != 0) {
                printf("    ext slab[%2d] (total %.1f GiB) HOST map FAILED rc=0x%08x\n",
                       i, (n32 + next_d) * 0.5, (unsigned)mrc);
                break;
            }
            next_h++;
            int32_t gdrc=-1, gofl=0; uint64_t gva=0, gpa=0, golen=0; uint32_t gsid=0;
            dma40_qos_probe_ext_map_fd(h, sfds[i], SLAB, mcs[best_idx].dsp_mode, &gdrc, &gva, &gpa, &gsid, &gofl, &golen);
            if (gdrc != 0 || gva == 0) {
                printf("    ext slab[%2d] (total %.1f GiB) DSP map FAILED rc=0x%08x\n",
                       i, (n32 + next_d) * 0.5, (unsigned)gdrc);
                break;
            }
            mva[i] = gva; next_d++;
        }
        printf("    ==> MIXED PEAK: %.1f GiB (32b) + %.1f GiB (40b ext) = %.1f GiB SIMULTANEOUS!\n",
               n32 * 0.5, next_d * 0.5, (n32 + next_d) * 0.5);
        for (int i = 0; i < next_d; i++) {
            int32_t urc = 0;
            dma40_qos_probe_ext_unmap_va(h, sfds[4 + i], mva[4 + i], SLAB, mcs[best_idx].dsp_mode, &urc);
        }
        for (int i = 0; i < next_h; i++) {
            host_unmap_buf(p_munmap, p_mreq, mcs[best_idx].use_mreq, sfds[4 + i], slabs[4 + i], SLAB);
        }
        for (int i = 0; i < n32; i++) {
            int32_t urc = 0;
            dma40_qos_probe_ext_unmap_va(h, sfds[i], mva[i], SLAB, 5u, &urc);
            host_unmap_buf(p_munmap, p_mreq, 0, sfds[i], slabs[i], SLAB);
        }
    }

    /* Quick dynamic HAP_MEM_MAP + HAP_MEM_UNMAP latency (keeping host fastrpc_mmap held) */
    if (best_idx >= 0 && n_alloc >= 1 && mcs[best_idx].dsp_mode != 3u) {
        int mrc = host_map_buf(p_mmap, p_mreq, mcs[best_idx].use_mreq, sfds[0], slabs[0], SLAB, mcs[best_idx].host_flag);
        if (mrc == 0) {
            double lat[12];
            int ok_n = 0;
            for (int it = -2; it < 12; it++) {
                int32_t gdrc=-1, gofl=0, urc=0; uint64_t gva=0, gpa=0, golen=0; uint32_t gsid=0;
                double t0 = now_us();
                dma40_qos_probe_ext_map_fd(h, sfds[0], SLAB, mcs[best_idx].dsp_mode, &gdrc, &gva, &gpa, &gsid, &gofl, &golen);
                if (gdrc != 0) break;
                dma40_qos_probe_ext_unmap_va(h, sfds[0], gva, SLAB, mcs[best_idx].dsp_mode, &urc);
                double dt = now_us() - t0;
                if (it >= 0) lat[ok_n++] = dt;
            }
            if (ok_n > 0) {
                printf("\n  -- DSP-only 512 MiB HAP_MEM_MAP + HAP_MEM_UNMAP (2 RPCs, host fd kept mapped) --\n");
                print_rtt("512MiB HAP_MEM_MAP+UNMAP", lat, ok_n);
            }
            host_unmap_buf(p_munmap, p_mreq, mcs[best_idx].use_mreq, sfds[0], slabs[0], SLAB);
        }
    }

    for (int i = 0; i < n_alloc; i++) rpcmem_free(slabs[i]);
    printf("  Post-free MemAvailable: %.2f GiB\n", read_meminfo_kb("MemAvailable") / 1048576.0);
    fflush(stdout);
}

/* =========================================================================
 * Section 5: Optional 2x Unsigned PD Session Probe (fallback check if <=3.5G)
 * ========================================================================= */
static void run_dual_pd_check(void) {
    printf("\n=== [5] 2x CONCURRENT UNSIGNED PD CHECK (&_session=1) ===\n");
    struct remote_rpc_reserve_new_session rns;
    memset(&rns, 0, sizeof(rns));
    rns.domain_name = (char *)"cdsp";
    rns.domain_name_len = 5;
    rns.session_name = (char *)"q4_pd1";
    rns.session_name_len = 7;
    int rrc = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, &rns, sizeof(rns));
    printf("  FASTRPC_RESERVE_NEW_SESSION rc=0x%x effective_domain_id=%d session_id=%d\n",
           (unsigned)rrc, rns.effective_domain_id, rns.session_id);

    int eff_dom = (rrc == 0) ? rns.effective_domain_id : CDSP_DOMAIN_ID;
    struct remote_rpc_control_unsigned_module um2 = { eff_dom, 1 };
    int urc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um2, sizeof(um2));

    char uri2[256];
    snprintf(uri2, sizeof(uri2), "%s&_dom=cdsp&_session=%d",
             dma40_qos_probe_URI, (rrc == 0) ? rns.session_id : 1);
    remote_handle64 h2 = 0;
    int orc = dma40_qos_probe_open(uri2, &h2);
    printf("  open(\"%s\") um_rc=0x%x open_rc=0x%x handle=0x%llx\n",
           uri2, (unsigned)urc, (unsigned)orc, (unsigned long long)h2);
    if (orc == 0 && h2 != 0) {
        uint32_t echo = 0; uint64_t dus = 0;
        int prc = dma40_qos_probe_ping_noop(h2, 0x1234u, &echo, &dus);
        printf("  PD-1 ping_noop rc=0x%x echo=0x%x (expect 0xa55a1234) -> 2x UNSIGNED PD %s!\n",
               (unsigned)prc, echo, (prc == 0 && echo == 0xA55A1234u) ? "SUPPORTED" : "FAIL");
        dma40_qos_probe_close(h2);
    }
    fflush(stdout);
}

int main(int argc, char **argv) {
    int do_qos = 1, do_dma = 1, do_dual = 1;
    double max_gb = 7.5;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--qos-only") == 0) { do_dma = 0; do_dual = 0; }
        else if (strcmp(argv[i], "--dma-only") == 0) { do_qos = 0; }
        else if (strcmp(argv[i], "--no-dual-pd") == 0) { do_dual = 0; }
        else if (strcmp(argv[i], "--max-gb") == 0 && i + 1 < argc) { max_gb = atof(argv[++i]); }
    }

    printf("===========================================================================\n");
    printf("  HEXAGON v81 40-BIT uDMA (desc_type=10) & FASTRPC QoS PROBE (SM8850)\n");
    printf("===========================================================================\n");
    printf("  Pre-flight: MemAvailable = %.2f GiB | SwapFree = %.2f GiB | Batt = %.1f C\n",
           read_meminfo_kb("MemAvailable") / 1048576.0,
           read_meminfo_kb("SwapFree") / 1048576.0,
           read_batt_temp_c());

    printf("\n=== [0] CDSP CAPABILITIES & HOST libcdsprpc.so SYMBOLS ===\n");
    query_cap("DOMAIN_SUPPORT",          DOMAIN_SUPPORT);
    query_cap("UNSIGNED_PD_SUPPORT",     UNSIGNED_PD_SUPPORT);
    query_cap("ARCH_VER",                ARCH_VER);
    query_cap("EXTENDED_MAP_SUPPORT",    EXTENDED_MAP_SUPPORT);
    query_cap("ASYNC_FASTRPC_SUPPORT",   ASYNC_FASTRPC_SUPPORT);
    query_cap("HANDLE_PRIORITY_SUPPORT", HANDLE_PRIORITY_SUPPORT);
    query_cap("DSPQUEUE_SUPPORT",        DSPQUEUE_SUPPORT);

    void *dl = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_NOLOAD);
    if (!dl) dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_LAZY);
    fastrpc_mmap_fn    p_mmap   = dl ? (fastrpc_mmap_fn)dlsym(dl, "fastrpc_mmap") : NULL;
    fastrpc_munmap_fn  p_munmap = dl ? (fastrpc_munmap_fn)dlsym(dl, "fastrpc_munmap") : NULL;
    fastrpc_mem_req_fn p_mreq   = dl ? (fastrpc_mem_req_fn)dlsym(dl, "fastrpc_mem_request") : NULL;
    printf("  dlsym: fastrpc_mmap=%s | fastrpc_munmap=%s | fastrpc_mem_request=%s\n",
           p_mmap ? "OK" : "NULL", p_munmap ? "OK" : "NULL", p_mreq ? "OK" : "NULL");

    /* Optional thread params query before open */
    struct remote_rpc_thread_params tp = { CDSP_DOMAIN_ID, -1, -1 };
    int tprc = remote_session_control(FASTRPC_THREAD_PARAMS, &tp, sizeof(tp));

    struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
    int um_rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    remote_handle64 h = 0;
    int orc = dma40_qos_probe_open(dma40_qos_probe_URI CDSP_DOMAIN, &h);
    printf("  UNSIGNED_MODULE rc=0x%x | THREAD_PARAMS(noop) rc=0x%x | open rc=0x%x\n",
           (unsigned)um_rc, (unsigned)tprc, (unsigned)orc);
    if (orc != 0) {
        printf("FATAL: dma40_qos_probe_open failed (rc=0x%x). Check ADSP_LIBRARY_PATH!\n", (unsigned)orc);
        return 1;
    }

    uint32_t av=0, hvx_m=0, psz=0, vt_av=0, vt_lk=0, clk=0, hclk=0;
    uint32_t has_mr=0, has_mg=0, has_m2=0; int32_t prc=0;
    int irc = dma40_qos_probe_init_dsp(h, &av, &hvx_m, &psz, &vt_av, &vt_lk, &clk, &hclk,
                                       &has_mr, &has_mg, &has_m2, &prc);
    printf("  DSP init rc=0x%x | arch=0x%x __HVX_ARCH__=%u sizeof(void*)=%u | vtcm=%u/%u KiB | clk=%u hmx=%u MHz (pwr=0x%x)\n",
           (unsigned)irc, av, hvx_m, psz, vt_lk >> 10, vt_av >> 10, clk, hclk, (unsigned)prc);
    printf("  DSP weak symbols: HAP_mem_request=%s | HAP_mmap_get=%s | HAP_mmap2=%s\n",
           has_mr ? "FOUND" : "NULL", has_mg ? "FOUND" : "NULL", has_m2 ? "FOUND" : "NULL");
    fflush(stdout);

    if (do_qos) run_qos_suite(h);
    if (do_dma) run_dma40_suite(h, p_mmap, p_munmap, p_mreq, max_gb);
    if (do_dual) run_dual_pd_check();

    dma40_qos_probe_close(h);
    printf("\n  Done. Final Batt = %.1f C | MemAvailable = %.2f GiB\n",
           read_batt_temp_c(), read_meminfo_kb("MemAvailable") / 1048576.0);
    return 0;
}

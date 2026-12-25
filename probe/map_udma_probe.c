/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include <unistd.h>
#include "remote.h"
#include "rpcmem.h"
#include "npu_probe.h"

typedef int (*fastrpc_mmap_fn)(int domain, int fd, void *addr, int offset, size_t length, int flags);
typedef int (*fastrpc_munmap_fn)(int domain, int fd, void *addr, size_t length);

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

int main(void) {
    struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    remote_handle64 h = 0;
    rc = npu_probe_open(npu_probe_URI CDSP_DOMAIN, &h);
    if (rc != 0) { printf("open failed: 0x%x\n", rc); return 1; }

    // 1. Check clock with CENG_bus ONLY (no mips_bw override!) + HMX + HVX peak BW
    uint32_t hw_thr=0, arch_v=0, hvx_u=0, hmx_cnt=0, vtcm_av=0, vtcm_pg=0, vtcm_npg=0, vtcm_lk=0;
    int32_t hmx_rc=0, hmx_lmode=0, pwr_rc=0, pwr_l5_rc=0, hmx_pwr_rc=0;
    uint32_t clk=0, clk_l5=0, hmx_clk=0, dma_clk=0, max_clk=0, max_bus=0;
    uint64_t max_bw=0;
    npu_probe_get_info(h, &hw_thr, &arch_v, &hvx_u, &hmx_cnt, &vtcm_av, &vtcm_pg, &vtcm_npg, &vtcm_lk,
                       &hmx_rc, &hmx_lmode, &pwr_rc, &pwr_l5_rc, &hmx_pwr_rc,
                       &clk, &clk_l5, &hmx_clk, &dma_clk, &max_clk, &max_bus, &max_bw);
    printf("=== CLOCK + HMX + HVX WITH CENG_BUS (NO mips_bw) ===\n");
    printf("  clk_l5=%u MHz | clk_max=%u MHz | hmx_clk=%u MHz\n", clk_l5, clk, hmx_clk);
    {
        uint64_t us=0, cyc=0; float me=0; uint32_t nz=0;
        npu_probe_bench_hmx_fp16(h, 1024, 4000, 8, &us, &cyc, &me, &nz);
        printf("  HMX K=1024: %llu us (%llu cyc) => %.2f TFLOPS (max_err=%.4g)\n",
               (unsigned long long)us, (unsigned long long)cyc, (2.0*32*32*1024*4000)/(us*1e6), me);
        npu_probe_bench_hmx_fp16(h, 2048, 4000, 8, &us, &cyc, &me, &nz);
        printf("  HMX K=2048: %llu us (%llu cyc) => %.2f TFLOPS (max_err=%.4g)\n",
               (unsigned long long)us, (unsigned long long)cyc, (2.0*32*32*2048*4000)/(us*1e6), me);
    }

    // 2. Verified HVX_nt_nopf + Verified UDMA (dmstart/dmwait) DDR -> VTCM!
    const size_t BW_SZ = 128ull * 1024 * 1024;
    uint8_t *buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)BW_SZ);
    for (size_t off = 0; off < BW_SZ; off += 4096) {
        *(uint32_t *)(buf + off) = 0x5A000000u | (uint32_t)(off >> 12);
        *(uint32_t *)(buf + off + 4092) = 0xA5000000u | (uint32_t)(off >> 12);
    }
    {
        uint64_t us=0, cyc=0; uint32_t cs=0;
        for (int nt = 4; nt <= 8; nt += 2) {
            npu_probe_bench_hvx_bw(h, buf, (int)BW_SZ, nt, 5, 5, &us, &cyc, &cs);
            double bytes = (double)((BW_SZ / nt) & ~1023ull) * nt * 5;
            printf("  HVX_nt_nopf %uT: %6llu us => %6.2f GB/s (csum=0x%08x)\n",
                   nt, (unsigned long long)us, bytes / (us * 1e3), cs);
        }
    }

    printf("\n=== VERIFIED UDMA (dmstart/dmwait) DDR -> VTCM (128 MB, byte-verified!) ===\n");
    struct { uint32_t chunk; uint32_t flags; const char *label; } ucases[] = {
        { 256*1024,  16, "256KB single DDR-desc (cached)" },
        { 256*1024,  17, "256KB single DDR-desc (srcbypass)" },
        { 256*1024,  21, "256KB chained DDR-desc (srcbypass)" },
        { 1024*1024, 16, "1MB single DDR-desc (cached)" },
        { 1024*1024, 17, "1MB single DDR-desc (srcbypass)" },
        { 1024*1024, 19, "1MB single DDR-desc (src+dstbyp)" },
        { 1024*1024, 20, "1MB chained DDR-desc (cached)" },
        { 1024*1024, 21, "1MB chained DDR-desc (srcbypass)" },
        { 1024*1024, 23, "1MB chained DDR-desc (src+dstbyp)" },
        { 2048*1024, 20, "2MB chained DDR-desc (cached)" },
        { 2048*1024, 21, "2MB chained DDR-desc (srcbypass)" },
        { 2048*1024, 23, "2MB chained DDR-desc (src+dstbyp)" },
    };
    for (size_t i = 0; i < sizeof(ucases)/sizeof(ucases[0]); i++) {
        uint64_t us=0, cyc=0;
        uint32_t st=0, ds=0, vok=0, vbad=0, fgot=0, fexp=0;
        uint32_t iters = 4;
        rc = npu_probe_bench_udma_verified(h, buf, (int)BW_SZ, ucases[i].chunk, iters, ucases[i].flags,
                                           &us, &cyc, &st, &ds, &vok, &vbad, &fgot, &fexp);
        if (rc == 0 && us > 0) {
            uint32_t nchk = (uint32_t)(BW_SZ / ucases[i].chunk);
            if (nchk > 256) nchk = 256;
            double bytes = (double)nchk * ucases[i].chunk * iters;
            printf("  %-36s: %6llu us => %6.2f GB/s | ok=%u/%u dstate=0x%x st=0x%x (got=0x%x exp=0x%x)\n",
                   ucases[i].label, (unsigned long long)us, bytes / (us * 1e3),
                   vok, vok+vbad, ds, st, fgot, fexp);
        } else {
            printf("  %-36s: rc=0x%x st=0x%x\n", ucases[i].label, rc, st);
            if (rc == (int)0x8000040d || rc == 0x27) break;
        }
    }
    rpcmem_free(buf);

    // 3. fastrpc_mmap multi-GB (>2GB / >4GB / >8GB) simultaneous DSP mapping test!
    printf("\n=== FASTRPC_MMAP MULTI-GB SIMULTANEOUS DSP MAPPING CEILING ===\n");
    void *dl = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_NOLOAD);
    if (!dl) dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_LAZY);
    fastrpc_mmap_fn p_fmmap = dl ? (fastrpc_mmap_fn)dlsym(dl, "fastrpc_mmap") : NULL;
    fastrpc_munmap_fn p_fmunmap = dl ? (fastrpc_munmap_fn)dlsym(dl, "fastrpc_munmap") : NULL;
    printf("  dlsym(fastrpc_mmap)=%s, fastrpc_munmap=%s\n", p_fmmap?"FOUND":"NULL", p_fmunmap?"FOUND":"NULL");

    if (p_fmmap && p_fmunmap) {
        const size_t CHUNK = 512ull * 1024 * 1024; // 512 MiB
        void *chunks[18] = {0};
        int fds[18];
        int got = 0;
        printf("  MemAvailable before alloc: %.2f GiB\n", read_meminfo_kb("MemAvailable") / 1048576.0);
        for (int i = 0; i < 16; i++) { // up to 8.0 GiB safely
            fds[i] = -1;
            long av = read_meminfo_kb("MemAvailable");
            if (av > 0 && av < 1500 * 1024) break;
            void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, CHUNK);
            if (!p) break;
            uint8_t *b = (uint8_t *)p;
            *(uint64_t *)(b + 0) = 0xCAFE000011223300ull | (uint64_t)i;
            *(uint64_t *)(b + CHUNK - 8) = 0xBEEF000055667700ull | (uint64_t)i;
            chunks[i] = p;
            fds[i] = rpcmem_to_fd(p);
            got++;
        }
        printf("  Allocated %d x 512 MiB = %.1f GiB (MemAvail=%.2f GiB)\n",
               got, got * 0.5, read_meminfo_kb("MemAvailable") / 1048576.0);

        struct { int flag; uint32_t use_mmap2; const char *name; } mmodes[] = {
            { FASTRPC_MAP_FD,                  0, "FASTRPC_MAP_FD (standard 32b VA)" },
            { FASTRPC_MAP_FD_EXTENDED,         0, "FASTRPC_MAP_FD_EXTENDED (extended VA)" },
            { FASTRPC_MAP_FD_DELAYED,          1, "FASTRPC_MAP_FD_DELAYED + HAP_mmap2" },
            { FASTRPC_MAP_FD_DELAYED_EXTENDED, 1, "FASTRPC_MAP_FD_DELAYED_EXTENDED + HAP_mmap2" },
        };
        for (size_t mm = 0; mm < 4; mm++) {
            printf("  -- %s --\n", mmodes[mm].name);
            int mapped = 0;
            for (int i = 0; i < got; i++) {
                int mrc = p_fmmap(CDSP_DOMAIN_ID, fds[i], chunks[i], 0, CHUNK, mmodes[mm].flag);
                if (mrc != 0) {
                    printf("    chunk[%2d] (%.1f GiB mapped so far) fastrpc_mmap FAILED rc=0x%x\n",
                           i, mapped * 0.5, mrc);
                    break;
                }
                mapped++;
                int32_t drc = -1; uint64_t dva = 0, dpa = 0, vs = 0, ve = 0; uint32_t psz = 0;
                npu_probe_verify_fd_map(h, fds[i], CHUNK, mmodes[mm].use_mmap2,
                                        &drc, &dva, &dpa, &vs, &ve, &psz);
                uint64_t es = 0xCAFE000011223300ull | (uint64_t)i;
                uint64_t ee = 0xBEEF000055667700ull | (uint64_t)i;
                int match = (drc == 0 && vs == es && ve == ee);
                printf("    chunk[%2d] OK (%.1f GiB): fd=%d drc=0x%x dsp_va=0x%08llx pa=0x%010llx ptr=%uB sentinel=%s\n",
                       i, mapped * 0.5, fds[i], drc, (unsigned long long)dva,
                       (unsigned long long)dpa, psz, match ? "MATCH!" : "MISMATCH");
            }
            printf("    => PEAK SIMULTANEOUSLY MAPPED: %.1f GiB (%d chunks)\n", mapped * 0.5, mapped);
            for (int i = 0; i < mapped; i++) {
                p_fmunmap(CDSP_DOMAIN_ID, fds[i], chunks[i], CHUNK);
            }
        }
        for (int i = 0; i < got; i++) rpcmem_free(chunks[i]);
        printf("  MemAvailable after free: %.2f GiB\n", read_meminfo_kb("MemAvailable") / 1048576.0);
    }

    npu_probe_close(h);
    return 0;
}

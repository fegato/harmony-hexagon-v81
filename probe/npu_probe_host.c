/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <errno.h>
#include <dlfcn.h>
#include <pthread.h>
#include "remote.h"
#include "rpcmem.h"
#include "npu_probe.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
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

static void print_meminfo(const char *tag) {
    long tot = read_meminfo_kb("MemTotal");
    long avail = read_meminfo_kb("MemAvailable");
    long mfree = read_meminfo_kb("MemFree");
    long swfree = read_meminfo_kb("SwapFree");
    printf("  [meminfo %s] Total=%.2f GiB | Avail=%.2f GiB | Free=%.2f GiB | SwapFree=%.2f GiB\n",
           tag, tot/1048576.0, avail/1048576.0, mfree/1048576.0, swfree/1048576.0);
}

static uint32_t query_cap(int domain, int attr, const char *name) {
    struct remote_dsp_capability cap;
    memset(&cap, 0, sizeof(cap));
    cap.domain = domain;
    cap.attribute_ID = attr;
    int rc = remote_handle_control(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
    if (rc == 0) {
        printf("  %-32s = %u (0x%x)\n", name, cap.capability, cap.capability);
        return cap.capability;
    } else {
        printf("  %-32s = ERR 0x%x (%d)\n", name, rc, rc);
        return 0;
    }
}

typedef struct {
    int fd;
    size_t file_sz;
    size_t blk_sz;
    int n_ops;
    uint32_t seed;
    uint64_t bytes_read;
    int is_seq;
    off_t seq_start;
} ufs_arg_t;

static void *ufs_worker(void *p) {
    ufs_arg_t *a = (ufs_arg_t *)p;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, a->blk_sz) != 0) return NULL;
    uint64_t n_blocks = a->file_sz / a->blk_sz;
    uint64_t s = (uint64_t)a->seed * 6364136223846793005ull + 1442695040888963407ull;
    uint64_t tot = 0;
    for (int i = 0; i < a->n_ops; i++) {
        off_t off;
        if (a->is_seq) {
            off = a->seq_start + (off_t)((uint64_t)i * a->blk_sz);
            if ((size_t)off + a->blk_sz > a->file_sz) off %= (off_t)(n_blocks * a->blk_sz);
        } else {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            uint64_t blk = (s >> 20) % n_blocks;
            off = (off_t)(blk * a->blk_sz);
        }
        ssize_t r = pread(a->fd, buf, a->blk_sz, off);
        if (r > 0) tot += (uint64_t)r;
    }
    free(buf);
    a->bytes_read = tot;
    return NULL;
}

static void bench_ufs(const char *path) {
    const size_t FILE_SZ = 512ull * 1024 * 1024; // 512 MB non-repeating PRNG file
    printf("\n=== UFS O_DIRECT REAL-HARDWARE BENCH (512 MB PRNG file) ===\n");
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) { printf("  open create failed: %s\n", strerror(errno)); return; }
    const size_t WBLK = 4 * 1024 * 1024;
    uint32_t *wbuf = NULL;
    if (posix_memalign((void **)&wbuf, 4096, WBLK) != 0) { close(fd); unlink(path); return; }
    uint32_t s = 0x12345678u;
    double tw0 = now_s();
    for (size_t off = 0; off < FILE_SZ; off += WBLK) {
        // Vary pattern each 4MB block so flash controller cannot dedup/compress zero pages
        for (size_t i = 0; i < WBLK / 4; i += 16) {
            s = s * 1664525u + 1013904223u;
            wbuf[i] = s ^ (uint32_t)off;
        }
        if (write(fd, wbuf, WBLK) != (ssize_t)WBLK) {
            printf("  write short: %s\n", strerror(errno)); break;
        }
    }
    fsync(fd);
    double tw1 = now_s();
    free(wbuf);
    posix_fadvise(fd, 0, (off_t)FILE_SZ, POSIX_FADV_DONTNEED);
    close(fd);
    printf("  write+fsync 512 MB: %.1f MB/s (%.2fs)\n", (FILE_SZ / 1e6) / (tw1 - tw0), tw1 - tw0);

    fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        printf("  O_DIRECT open failed (%s), falling back to O_RDONLY\n", strerror(errno));
        fd = open(path, O_RDONLY);
    } else {
        printf("  O_DIRECT open: OK!\n");
    }
    if (fd < 0) { unlink(path); return; }

    struct { size_t blk; int thr; int ops; int is_seq; const char *label; } cases[] = {
        { 4096,       1, 2000, 0, "4KB rand QD1  (Engram row sync)" },
        { 4096,       4, 2000, 0, "4KB rand QD4  (Engram rows)" },
        { 4096,       8, 2000, 0, "4KB rand QD8  (Engram rows)" },
        { 4096,      16, 2000, 0, "4KB rand QD16 (Engram rows)" },
        { 131072,     4,  400, 0, "128KB rand QD4" },
        { 1212416,    1,  100, 0, "1.18MB rand QD1 (IQ3_XXS exp)" },
        { 1212416,    4,   80, 0, "1.18MB rand QD4 (IQ3_XXS exp)" },
        { 1212416,    8,   50, 0, "1.18MB rand QD8 (IQ3_XXS exp)" },
        { 1703936,    4,   60, 0, "1.66MB rand QD4 (Q4_0 exp)" },
        { 4194304,    1,  128, 1, "4MB seq QD1  (512 MB full)" },
        { 4194304,    4,   32, 1, "4MB seq QD4  (512 MB full)" },
    };
    for (size_t c = 0; c < sizeof(cases)/sizeof(cases[0]); c++) {
        pthread_t th[16];
        ufs_arg_t ag[16];
        double t0 = now_s();
        for (int t = 0; t < cases[c].thr; t++) {
            ag[t].fd = fd;
            ag[t].file_sz = FILE_SZ;
            ag[t].blk_sz = cases[c].blk;
            ag[t].n_ops = cases[c].ops;
            ag[t].seed = 12345u + (uint32_t)t * 997u + (uint32_t)c * 31u;
            ag[t].bytes_read = 0;
            ag[t].is_seq = cases[c].is_seq;
            ag[t].seq_start = (off_t)((size_t)t * (size_t)cases[c].ops * cases[c].blk);
            pthread_create(&th[t], NULL, ufs_worker, &ag[t]);
        }
        uint64_t tot = 0;
        for (int t = 0; t < cases[c].thr; t++) {
            pthread_join(th[t], NULL);
            tot += ag[t].bytes_read;
        }
        double dt = now_s() - t0;
        double mbs = (tot / 1e6) / dt;
        double iops = (cases[c].thr * cases[c].ops) / dt;
        double us_op = (dt * 1e6) / (cases[c].thr * cases[c].ops);
        printf("  %-32s: %7.1f MB/s | %8.0f IOPS | %7.1f us/op (eff)\n",
               cases[c].label, mbs, iops, us_op);
    }
    close(fd);
    if (unlink(path) == 0) {
        printf("  Cleaned up %s OK\n", path);
    } else {
        printf("  WARNING: unlink(%s) failed: %s\n", path, strerror(errno));
    }
}

typedef int (*remote_mmap64_fn)(int fd, uint32_t flags, uint64_t vaddrin, int64_t size, uint64_t *vaddrout);
typedef int (*remote_munmap64_fn)(uint64_t vaddrout, int64_t size);
typedef void (*rpcmem_void_fn)(void);

static void bench_rpcmem_and_map(remote_handle64 h) {
    printf("\n=== RPCMEM MULTI-GB ALLOCATION & DSP MAPPING CEILING ===\n");
    print_meminfo("before");

    // Check optional symbols in loaded libcdsprpc.so
    void *dl = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_LAZY | RTLD_NOLOAD);
    if (!dl) dl = dlopen("libcdsprpc.so", RTLD_LAZY);
    remote_mmap64_fn p_mmap64 = dl ? (remote_mmap64_fn)dlsym(dl, "remote_mmap64") : NULL;
    remote_munmap64_fn p_munmap64 = dl ? (remote_munmap64_fn)dlsym(dl, "remote_munmap64") : NULL;
    printf("  dlsym(remote_mmap64) = %s, remote_mem_map = linked\n", p_mmap64 ? "FOUND" : "NULL");

    // Allocate 512 MiB chunks gently, stopping safely when MemAvailable < 1.25 GiB or alloc fails
    const size_t CHUNK = 512ull * 1024 * 1024;
    const int MAX_CHUNKS = 20; // up to 10 GiB
    void *chunks[20] = {0};
    int fds[20];
    uint64_t rvas[20] = {0};
    int mapped[20] = {0};
    int got = 0;

    for (int i = 0; i < MAX_CHUNKS; i++) {
        fds[i] = -1;
        long avail_kb = read_meminfo_kb("MemAvailable");
        if (avail_kb > 0 && avail_kb < 1400 * 1024) {
            printf("  Stopping alloc at %.2f GiB safely (MemAvailable=%.2f GiB < 1.37 GiB lmkd guard)\n",
                   (got * (double)CHUNK) / (1024.0*1024*1024), avail_kb / 1048576.0);
            break;
        }
        void *p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, CHUNK);
        if (!p) {
            printf("  rpcmem_alloc2(512 MiB) #%d failed at total %.2f GiB\n",
                   i, (got * (double)CHUNK) / (1024.0*1024*1024));
            break;
        }
        // Touch 1 page every 4 MiB gently + write unique sentinel at offset 0 and CHUNK-8
        uint8_t *b = (uint8_t *)p;
        for (size_t off = 0; off < CHUNK; off += 4 * 1024 * 1024) {
            b[off] = (uint8_t)(i ^ (off >> 22));
        }
        uint64_t sent0 = 0xCAFE000000000000ull | ((uint64_t)i << 32) | 0x11223344ull;
        uint64_t sent1 = 0xBEEF000000000000ull | ((uint64_t)i << 32) | 0x55667788ull;
        *(uint64_t *)(b + 0) = sent0;
        *(uint64_t *)(b + CHUNK - 8) = sent1;

        chunks[i] = p;
        fds[i] = rpcmem_to_fd(p);
        got++;
        long after_kb = read_meminfo_kb("MemAvailable");
        printf("  chunk[%2d] +512 MiB => total %4.1f GiB | fd=%d | MemAvail=%.2f GiB\n",
               i, got * 0.5, fds[i], after_kb / 1048576.0);
    }
    print_meminfo("peak_alloc");

    // Now test simultaneous DSP mapping via remote_mem_map (REMOTE_MAP_MEM_STATIC)
    printf("  --- Testing simultaneous DSP remote_mem_map(REMOTE_MAP_MEM_STATIC) ---\n");
    int map_ok = 0;
    for (int i = 0; i < got; i++) {
        uint64_t rva = 0;
        int mrc = remote_mem_map(CDSP_DOMAIN_ID, fds[i], REMOTE_MAP_MEM_STATIC,
                                 (uint64_t)(uintptr_t)chunks[i], CHUNK, &rva);
        if (mrc == 0) {
            rvas[i] = rva;
            mapped[i] = 1;
            map_ok++;
            uint64_t v0 = 0, v1 = 0;
            uint32_t psz = 0;
            int vrc0 = npu_probe_verify_remote_va(h, rva, 0, &v0, &psz);
            int vrc1 = npu_probe_verify_remote_va(h, rva, CHUNK - 8, &v1, &psz);
            printf("    map[%2d] OK: rva=0x%012llx (total %.1f GiB) | dsp_ptr=%uB | v0=0x%llx(rc=%d) v1=0x%llx(rc=%d)\n",
                   i, (unsigned long long)rva, map_ok * 0.5, psz,
                   (unsigned long long)v0, vrc0, (unsigned long long)v1, vrc1);
        } else {
            printf("    map[%2d] FAILED at %.1f GiB already mapped: rc=0x%x (%d)\n",
                   i, map_ok * 0.5, mrc, mrc);
            break;
        }
    }
    for (int i = 0; i < got; i++) {
        if (mapped[i]) {
            remote_mem_unmap(CDSP_DOMAIN_ID, rvas[i], CHUNK);
            mapped[i] = 0;
            rvas[i] = 0;
        }
    }

    // Test FASTRPC_MAP_FD_EXTENDED via remote_mmap64 if available, or remote_mem_map with FASTRPC_MAP_FD_EXTENDED
    if (p_mmap64 && got > 0) {
        printf("  --- Testing remote_mmap64(FASTRPC_MAP_FD_EXTENDED) ---\n");
        int ext_ok = 0;
        for (int i = 0; i < got; i++) {
            uint64_t rva = 0;
            int mrc = p_mmap64(fds[i], FASTRPC_MAP_FD_EXTENDED,
                               (uint64_t)(uintptr_t)chunks[i], (int64_t)CHUNK, &rva);
            if (mrc == 0) {
                rvas[i] = rva;
                mapped[i] = 1;
                ext_ok++;
                printf("    ext_map[%2d] OK: rva=0x%012llx (total %.1f GiB)\n",
                       i, (unsigned long long)rva, ext_ok * 0.5);
            } else {
                printf("    ext_map[%2d] FAILED at %.1f GiB: rc=0x%x\n", i, ext_ok * 0.5, mrc);
                break;
            }
        }
        for (int i = 0; i < got; i++) {
            if (mapped[i] && p_munmap64) p_munmap64(rvas[i], (int64_t)CHUNK);
            mapped[i] = 0;
        }
    }

    // Test FASTRPC_MAP_FD via remote_mmap64 (standard)
    if (p_mmap64 && got > 0) {
        printf("  --- Testing remote_mmap64(FASTRPC_MAP_FD) ---\n");
        int std_ok = 0;
        for (int i = 0; i < got; i++) {
            uint64_t rva = 0;
            int mrc = p_mmap64(fds[i], FASTRPC_MAP_FD,
                               (uint64_t)(uintptr_t)chunks[i], (int64_t)CHUNK, &rva);
            if (mrc == 0) {
                rvas[i] = rva;
                mapped[i] = 1;
                std_ok++;
                printf("    std_map[%2d] OK: rva=0x%012llx (total %.1f GiB)\n",
                       i, (unsigned long long)rva, std_ok * 0.5);
            } else {
                printf("    std_map[%2d] FAILED at %.1f GiB: rc=0x%x\n", i, std_ok * 0.5, mrc);
                break;
            }
        }
        for (int i = 0; i < got; i++) {
            if (mapped[i] && p_munmap64) p_munmap64(rvas[i], (int64_t)CHUNK);
            mapped[i] = 0;
        }
    }

    // Also test single 3 GiB rpcmem_alloc2 after freeing chunks
    for (int i = 0; i < got; i++) rpcmem_free(chunks[i]);
    print_meminfo("after_free");

    void *big = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, 3ull * 1024 * 1024 * 1024);
    if (big) {
        int bfd = rpcmem_to_fd(big);
        uint64_t brva = 0;
        int brc = remote_mem_map(CDSP_DOMAIN_ID, bfd, REMOTE_MAP_MEM_STATIC,
                                 (uint64_t)(uintptr_t)big, 3ull * 1024 * 1024 * 1024, &brva);
        printf("  Single 3 GiB rpcmem_alloc2: OK (fd=%d), remote_mem_map rc=0x%x rva=0x%llx\n",
               bfd, brc, (unsigned long long)brva);
        if (brc == 0) remote_mem_unmap(CDSP_DOMAIN_ID, brva, 3ull * 1024 * 1024 * 1024);
        rpcmem_free(big);
    } else {
        printf("  Single 3 GiB rpcmem_alloc2: FAILED\n");
    }
    print_meminfo("final");
    if (dl) dlclose(dl);
}

int main(int argc, char **argv) {
    int run_extra = 0;
    int run_udma = 0;
    int udma_flags_override = -1;
    int skip_ufs = 0;
    int skip_mem = 0;
    int extra_mode = -1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--extra-hmx") == 0) run_extra = 1;
        else if (strncmp(argv[i], "--extra-mode=", 13) == 0) { run_extra = 1; extra_mode = atoi(argv[i] + 13); }
        else if (strcmp(argv[i], "--test-udma") == 0) run_udma = 1;
        else if (strncmp(argv[i], "--udma-flags=", 13) == 0) { run_udma = 1; udma_flags_override = atoi(argv[i] + 13); }
        else if (strcmp(argv[i], "--skip-ufs") == 0) skip_ufs = 1;
        else if (strcmp(argv[i], "--skip-mem") == 0) skip_mem = 1;
    }

    // Optional rpcmem_init via dlsym (deprecated/absent in newer libcdsprpc.so)
    void *dl0 = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_NOLOAD);
    rpcmem_void_fn p_init = dl0 ? (rpcmem_void_fn)dlsym(dl0, "rpcmem_init") : NULL;
    rpcmem_void_fn p_deinit = dl0 ? (rpcmem_void_fn)dlsym(dl0, "rpcmem_deinit") : NULL;
    if (p_init) p_init();

    printf("=== REDMAGIC 11 PRO (SM8850) CDSP CAPABILITIES ===\n");
    query_cap(CDSP_DOMAIN_ID, DOMAIN_SUPPORT, "DOMAIN_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, UNSIGNED_PD_SUPPORT, "UNSIGNED_PD_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, ARCH_VER, "ARCH_VER");
    query_cap(CDSP_DOMAIN_ID, HVX_SUPPORT_64B, "HVX_SUPPORT_64B");
    uint32_t cap_hvx128 = query_cap(CDSP_DOMAIN_ID, HVX_SUPPORT_128B, "HVX_SUPPORT_128B");
    query_cap(CDSP_DOMAIN_ID, VTCM_PAGE, "VTCM_PAGE");
    query_cap(CDSP_DOMAIN_ID, VTCM_COUNT, "VTCM_COUNT");
    query_cap(CDSP_DOMAIN_ID, HMX_SUPPORT_DEPTH, "HMX_SUPPORT_DEPTH");
    query_cap(CDSP_DOMAIN_ID, HMX_SUPPORT_SPATIAL, "HMX_SUPPORT_SPATIAL");
    query_cap(CDSP_DOMAIN_ID, ASYNC_FASTRPC_SUPPORT, "ASYNC_FASTRPC_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, STATUS_NOTIFICATION_SUPPORT, "STATUS_NOTIFICATION_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, EXTENDED_MAP_SUPPORT, "EXTENDED_MAP_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, HANDLE_PRIORITY_SUPPORT, "HANDLE_PRIORITY_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, DSPQUEUE_SUPPORT, "DSPQUEUE_SUPPORT");
    query_cap(CDSP_DOMAIN_ID, READONLY_IMPORT_BUFFER_SUPPORT, "READONLY_IMPORT_BUFFER_SUPPORT");

    printf("\n=== ENABLING UNSIGNED PD ON CDSP ===\n");
    struct remote_rpc_control_unsigned_module um;
    memset(&um, 0, sizeof(um));
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    printf("  remote_session_control(UNSIGNED_MODULE) rc = 0x%x (%d)\n", rc, rc);

    remote_handle64 h = 0;
    const char *uri = npu_probe_URI CDSP_DOMAIN;
    rc = npu_probe_open(uri, &h);
    printf("  npu_probe_open(\"%s\") rc = 0x%x (%d)\n", uri, rc, rc);
    if (rc != 0) {
        printf("FAILED TO OPEN UNSIGNED PD! rc=0x%x\n", rc);
        if (p_deinit) p_deinit();
        return 1;
    }

    if (run_extra) {
        printf("\n=== HMX EXTRA V81 ISA PROBE ===\n");
        const char *mnames[] = {
            "0: FP16 acc-only loop (mxclracc.hf + activation.hf/weight.hf:deep)",
            "1: INT8/UINT8 (activation.ub + weight.b + cvt.ub)",
            "2: FP8 (activation.f8 + weight.f8 + cvt.hf)",
            "3: INT4/UINT8 (activation.ub + weight.n + cvt.ub)"
        };
        int start = (extra_mode >= 0) ? extra_mode : 0;
        int end   = (extra_mode >= 0) ? extra_mode : 3;
        for (int m = start; m <= end; m++) {
            uint64_t us = 0, cyc = 0;
            uint32_t s0 = 0;
            uint32_t k = 1024, iters = 1000;
            printf("  Running mode %s ...\n", mnames[m]);
            fflush(stdout);
            rc = npu_probe_bench_hmx_extra(h, (uint32_t)m, k, iters, &us, &cyc, &s0);
            if (rc == 0 && us > 0) {
                double ops = 2.0 * 32.0 * 32.0 * k * iters;
                if (m == 1 || m == 2 || m == 3) ops *= 2.0; // note: 2KB croton holds 2x elements for 8-bit!
                printf("    OK: %llu us (%llu cyc, %.1f cyc/call) | sample0=0x%08x | %.2f T(FL)OPS (nominal 32xK*Kx32)\n",
                       (unsigned long long)us, (unsigned long long)cyc, (double)cyc/iters, s0, ops / (us * 1e6));
            } else {
                printf("    rc=0x%x (%d)\n", rc, rc);
            }
        }
        npu_probe_close(h);
        if (p_deinit) p_deinit();
        return 0;
    }

    if (run_udma) {
        printf("\n=== HARDWARE USER DMA (dmstart/dmwait) DDR -> VTCM PROBE ===\n");
        const size_t BW_SZ = 128ull * 1024 * 1024;
        uint8_t *buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)BW_SZ);
        if (!buf) { printf("  rpcmem_alloc failed\n"); npu_probe_close(h); return 1; }
        for (size_t i = 0; i < BW_SZ; i += 4096) buf[i] = (uint8_t)(0xA5 ^ (i >> 12));
        if (udma_flags_override >= 0) {
            uint64_t us = 0, cyc = 0; uint32_t dst = 0, csum = 0;
            uint32_t chunk = 1024 * 1024;
            rc = npu_probe_bench_udma_bw(h, buf, (int)BW_SZ, chunk, 4, (uint32_t)udma_flags_override,
                                         &us, &cyc, &dst, &csum);
            double gbs = (rc == 0 && us > 0) ? ((double)BW_SZ * 4.0) / (us * 1e3) : 0.0;
            printf("  flags=%d (0x%x) 1MB x 128 x 4: rc=0x%x status=0x%x us=%llu => %.2f GB/s (csum=0x%08x)\n",
                   udma_flags_override, udma_flags_override, rc, dst, (unsigned long long)us, gbs, csum);
        } else {
            struct { uint32_t chunk; uint32_t flags; const char *label; } dcases[] = {
                { 256*1024,  8, "256KB single VTCM-desc (cached,nosync)" },
                { 1024*1024, 8, "1MB   single VTCM-desc (cached,nosync)" },
                { 2048*1024, 8, "2MB   single VTCM-desc (cached,nosync)" },
                { 1024*1024, 9, "1MB   single VTCM-desc (srcbyp,nosync)" },
                { 2048*1024, 9, "2MB   single VTCM-desc (srcbyp,nosync)" },
                { 1024*1024, 12, "1MB  chained-2buf (cached,nosync)" },
                { 1024*1024, 13, "1MB  chained-2buf (srcbyp,nosync)" },
                { 2048*1024, 13, "2MB  chained-2buf (srcbyp,nosync)" },
                { 2048*1024, 15, "2MB  chained-2buf (src+dstbyp,nosync)" },
                { 1024*1024, 24, "1MB  single DDR-desc (cached,nosync)" },
                { 1024*1024, 29, "1MB  chained DDR-desc (srcbyp,nosync)" },
            };
            for (size_t i = 0; i < sizeof(dcases)/sizeof(dcases[0]); i++) {
                uint64_t us = 0, cyc = 0; uint32_t dst = 0, csum = 0;
                uint32_t iters = 4;
                fflush(stdout);
                rc = npu_probe_bench_udma_bw(h, buf, (int)BW_SZ, dcases[i].chunk, iters, dcases[i].flags,
                                             &us, &cyc, &dst, &csum);
                if (rc == 0 && us > 0) {
                    uint32_t nchk = (uint32_t)(BW_SZ / dcases[i].chunk);
                    if (nchk > 256) nchk = 256;
                    double bytes = (double)nchk * dcases[i].chunk * iters;
                    printf("  %-40s: %6llu us => %6.2f GB/s (st=0x%x csum=0x%08x)\n",
                           dcases[i].label, (unsigned long long)us, bytes / (us * 1e3), dst, csum);
                } else {
                    printf("  %-40s: rc=0x%x st=0x%x\n", dcases[i].label, rc, dst);
                    if (rc == (int)0x8000040d || rc == 0x27) break;
                }
            }
        }
        rpcmem_free(buf);
        npu_probe_close(h);
        if (p_deinit) p_deinit();
        return 0;
    }

    uint32_t hw_thr=0, arch_v=0, hvx_u=0, hmx_cnt=0;
    uint32_t vtcm_av=0, vtcm_pg=0, vtcm_npg=0, vtcm_lk=0;
    int32_t hmx_rc=-1, hmx_lmode=0, pwr_rc=-1, pwr_l5_rc=-1, hmx_pwr_rc=-1;
    uint32_t clk=0, clk_l5=0, hmx_clk=0, dma_clk=0, max_clk=0, max_bus=0;
    uint64_t max_bw=0;
    rc = npu_probe_get_info(h, &hw_thr, &arch_v, &hvx_u, &hmx_cnt,
                            &vtcm_av, &vtcm_pg, &vtcm_npg, &vtcm_lk,
                            &hmx_rc, &hmx_lmode, &pwr_rc, &pwr_l5_rc, &hmx_pwr_rc,
                            &clk, &clk_l5, &hmx_clk, &dma_clk, &max_clk, &max_bus, &max_bw);
    uint32_t hvx_128 = (hvx_u >> 8) & 0xff;
    uint32_t hvx_64  = hvx_u & 0xff;
    printf("\n=== DSP HARDWARE INFO (REAL SILICON) ===\n");
    printf("  get_info rc            = 0x%x\n", rc);
    printf("  hw_threads             = %u\n", hw_thr);
    printf("  qurt_arch_version      = 0x%x (v%u)\n", arch_v, arch_v & 0xff);
    printf("  hvx_units (raw)        = 0x%x (128B=%u, 64B=%u)\n", hvx_u, hvx_128, hvx_64);
    printf("  hmx_units_concurrent   = %u\n", hmx_cnt);
    printf("  vtcm_avail_bytes       = %u (%.2f MB), max_page=%u (%.2f MB), num_pages=%u\n",
           vtcm_av, vtcm_av/1048576.0, vtcm_pg, vtcm_pg/1048576.0, vtcm_npg);
    printf("  vtcm_locked_bytes      = %u (%.2f MB)\n", vtcm_lk, vtcm_lk/1048576.0);
    printf("  power_l5_rc            = 0x%x, clk_l5_mhz = %u MHz\n", pwr_l5_rc, clk_l5);
    printf("  power_max_rc           = 0x%x, clk_max_mhz = %u MHz\n", pwr_rc, clk);
    printf("  hmx_pwr_rc             = 0x%x, hmx_clk_mhz = %u MHz, dma_clk_mhz = %u MHz\n",
           hmx_pwr_rc, hmx_clk, dma_clk);
    printf("  HAP_power_get_max_speed: core=%u MHz, bus=%u MHz | max_bus_bw=%.2f GB/s\n",
           max_clk, max_bus, max_bw / 1e9);
    printf("  hmx_lock_rc            = 0x%x (mode=%d: 1=qurt_hmx_lock2, 2=HAP_compute_res_hmx_lock)\n",
           hmx_rc, hmx_lmode);

    printf("\n=== HMX FP16 256B BIAS/SCALE LAYOUT PROBE (32x32*32x32, expect 16.0 = 0x4C00) ===\n");
    int best_pat = 1;
    float best_err = 1e9f;
    for (uint32_t pat = 0; pat <= 19; pat++) {
        int32_t prc = -1;
        uint64_t pcyc = 0;
        uint32_t nz = 0, s0 = 0, s1 = 0, s2 = 0;
        float v0 = 0.0f, me = 99999.0f;
        rc = npu_probe_probe_hmx_bias(h, pat, &prc, &pcyc, &nz, &s0, &s1, &s2, &v0, &me);
        if (rc == 0 && prc == 0) {
            if (nz > 0 || pat == 0) {
                printf("  pat=%2u: cyc=%4llu nz=%4u s=[0x%04x,0x%04x,0x%04x] val0=%.5g max_err=%.5g\n",
                       pat, (unsigned long long)pcyc, nz, s0, s1, s2, v0, me);
            }
            if (me < best_err) { best_err = me; best_pat = (int)pat; }
            if (me == 0.0f && nz == 1024) {
                printf("  >>> EXACT MATCH FOUND at pattern_id=%u (max_err == 0, all 1024 outputs == 16.0)!\n", pat);
                break;
            }
        } else {
            printf("  pat=%2u: rc=0x%x prc=0x%x\n", pat, rc, prc);
            break;
        }
    }
    printf("  Selected bias pattern_id = %d (best_err=%.5g)\n", best_pat, best_err);

    printf("\n=== HMX FP16 NON-CONSTANT FULL AHF CORRECTNESS TEST (32xK * Kx64) ===\n");
    for (uint32_t k = 32; k <= 512; k *= 4) {
        float me = -1.0f;
        uint32_t mm = 0;
        uint64_t cyc = 0;
        rc = npu_probe_test_hmx_ahf_nonconst(h, k, (uint32_t)best_pat, &me, &mm, &cyc);
        printf("  AHF [32x%3u]*[%3ux64]: rc=0x%x | max_err=%.6g | mismatches=%u/2048 | pcycles=%llu\n",
               k, k, rc, me, mm, (unsigned long long)cyc);
    }

    printf("\n=== HMX FP16 RAW V81 ASSEMBLY THROUGHPUT (32xK * Kx32 :deep) ===\n");
    for (uint32_t k = 512; k <= 2048; k *= 2) {
        uint64_t us = 0, cyc = 0;
        float me = -1.0f;
        uint32_t nz = 0;
        uint32_t iters = 4000;
        rc = npu_probe_bench_hmx_fp16(h, k, iters, (uint32_t)best_pat, &us, &cyc, &me, &nz);
        if (rc == 0 && us > 0) {
            double flops = 2.0 * 32.0 * 32.0 * k * iters;
            double tflops = flops / (us * 1e6);
            double macs_per_cyc = (32.0 * 32.0 * k * iters) / (double)cyc;
            printf("  HMX [32x%4u]*[%4ux32] x%u: %6llu us (%9llu cyc, %6.1f cyc/call) => %6.2f TFLOPS | %6.0f MAC/pcyc | max_err=%.4g nz=%u\n",
                   k, k, iters, (unsigned long long)us, (unsigned long long)cyc,
                   (double)cyc / iters, tflops, macs_per_cyc, me, nz);
        } else {
            printf("  HMX k=%u rc=0x%x\n", k, rc);
        }
    }

    // Pure accumulation loop (mode 0) at K=1024 (max single-instruction 64KB tile) to isolate peak HMX MAC rate
    {
        uint64_t us = 0, cyc = 0;
        uint32_t s0 = 0;
        uint32_t k = 1024, iters = 4000;
        rc = npu_probe_bench_hmx_extra(h, 0, k, iters, &us, &cyc, &s0);
        if (rc == 0 && us > 0) {
            double flops = 2.0 * 32.0 * 32.0 * k * iters;
            printf("  HMX [32x1024] ACC-ONLY x%u: %6llu us (%9llu cyc, %6.1f cyc/call) => %6.2f TFLOPS | %6.0f MAC/pcyc\n",
                   iters, (unsigned long long)us, (unsigned long long)cyc, (double)cyc/iters,
                   flops / (us * 1e6), (32.0 * 32.0 * k * iters) / (double)cyc);
        }
    }

    printf("\n=== HVX V81 VLIW ASSEMBLY LPDDR5X READ BANDWIDTH (128 MB buffer) ===\n");
    const size_t BW_SZ = 128ull * 1024 * 1024;
    uint8_t *buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)BW_SZ);
    if (buf) {
        // Fill non-zero non-repeating bytes every 128B (so csum is guaranteed non-zero!)
        for (size_t i = 0; i < BW_SZ; i += 128) {
            *(uint32_t *)(buf + i) = (uint32_t)(0xA53C0001u ^ (i * 2654435761u));
        }
        uint32_t max_hvx_t = hvx_128 ? hvx_128 : (cap_hvx128 ? cap_hvx128 : 4);
        uint32_t thr_list[] = {1, 2, 4, 6, 8, 12};
        int n_thr = 6;
        const char *mode_names[] = {
            "HVX_pf4k_512B",
            "HVX_pf16k_1KB",
            "HVX_nopf",
            "HVX_nt_pf16k",
            "SCALAR_memd",
            "HVX_nt_nopf"
        };
        for (uint32_t m = 0; m < 6; m++) {
            printf("  -- Mode %u: %s --\n", m, mode_names[m]);
            for (int i = 0; i < n_thr; i++) {
                uint32_t nt = thr_list[i];
                if (nt > hw_thr) continue;
                if ((m == 1 || m == 3) && nt != 4 && nt != max_hvx_t && nt != hw_thr) continue;
                uint64_t us = 0, cyc = 0;
                uint32_t csum = 0;
                uint32_t iters = 5;
                fflush(stdout);
                rc = npu_probe_bench_hvx_bw(h, buf, (int)BW_SZ, nt, iters, m, &us, &cyc, &csum);
                if (rc == 0 && us > 0) {
                    double bytes = (double)((BW_SZ / nt) & ~1023ull) * nt * iters;
                    double gbs = bytes / (us * 1e3);
                    double b_per_pcyc = bytes / (double)cyc;
                    printf("    %2uT (128MB x %u): %6llu us => %6.2f GB/s (%5.2f B/pcyc, csum=0x%08x)\n",
                           nt, iters, (unsigned long long)us, gbs, b_per_pcyc, csum);
                } else {
                    printf("    %2uT rc=0x%x\n", nt, rc);
                }
            }
        }
        rpcmem_free(buf);
    } else {
        printf("  rpcmem_alloc(128MB) FAILED!\n");
    }

    printf("\n=== HVX VGATHER 256x8B LUT vs PLANAR W4_G64 / W3_G64 UNPACK INSIDE VTCM ===\n");
    const char *vnames[] = {
        "vgather.w 2x1KB (256 u8 wgt / 2 gathers)",
        "vgather.h 4x512B (256 fp16 wgt / 4 gathers)",
        "vgather.h + XOR + vmpy.hf (IQ3_XXS->FP16)",
        "planar W4_G64 unpack -> int8 (zero LUT)",
        "planar W4_G64 unpack -> FP16 scaled (zero LUT)",
        "planar W3_G64 (2b+1b) unpack -> int8 (zero LUT)"
    };
    uint32_t vthr[] = {1, 2, 4, 6, 8};
    for (uint32_t m = 0; m < 6; m++) {
        printf("  -- Mode %u: %s --\n", m, vnames[m]);
        uint32_t wgt_bytes = (m == 0 || m == 3 || m == 5) ? 1 : 2;
        double in_bpw = (m == 3 || m == 4) ? 4.25 : (m == 5 ? 3.25 : 3.0625);
        for (int i = 0; i < 5; i++) {
            uint32_t nt = vthr[i];
            if (nt > hw_thr) continue;
            uint64_t us = 0, cyc = 0, tw = 0;
            uint32_t cs = 0;
            uint32_t iters = 20000;
            rc = npu_probe_bench_vgather_lut(h, nt, iters, m, &us, &cyc, &tw, &cs);
            if (rc == 0 && us > 0) {
                double out_gbs = ((double)tw * wgt_bytes) / (us * 1e3);
                double eq_in_gbs = ((double)tw * (in_bpw / 8.0)) / (us * 1e3);
                double pcyc_per_256 = (double)cyc / ((double)tw / 256.0);
                printf("    %uT: %6llu us | %6.1f GWgt/s | out %6.1f GB/s | equiv in(%4.2fbpw) %6.1f GB/s | %5.2f pcyc/256w\n",
                       nt, (unsigned long long)us, (double)tw / (us * 1e3), out_gbs, in_bpw, eq_in_gbs, pcyc_per_256);
            } else {
                printf("    %uT: rc=0x%x\n", nt, rc);
            }
        }
    }

    if (!skip_mem) {
        bench_rpcmem_and_map(h);
    }

    npu_probe_close(h);
    if (p_deinit) p_deinit();

    if (!skip_ufs) {
        bench_ufs("/data/local/tmp/npu_probe/ufs_test.bin");
    }
    if (dl0) dlclose(dl0);
    return 0;
}

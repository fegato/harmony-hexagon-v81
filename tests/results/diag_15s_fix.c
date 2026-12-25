/* SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>
#include <remote.h>
#include <rpcmem.h>
#include "q4_ipc.h"
#include "q4_dsp.h"

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static remote_handle64 g_h;
static volatile int g_stop = 0, g_exited = 0, g_rc = 0;
static volatile int g_mode = 0; /* 0=reenter max_cmds=1, 1=idle 12s single RPC */
static void *ring_thr(void *arg) {
    (void)arg;
    int loops = 0;
    while (!__atomic_load_n(&g_stop, __ATOMIC_ACQUIRE)) {
        uint64 d=0, p=0;
        int rc = q4_dsp_run_ring_loop(g_h, 0, g_mode == 0 ? 1u : 0u, &d, &p);
        loops++;
        if (rc != 0) {
            g_rc = rc;
            __atomic_store_n(&g_exited, 1, __ATOMIC_RELEASE);
            printf("[ring_thr mode=%d] ERR rc=0x%x after loops=%d\n", g_mode, rc, loops);
            fflush(stdout);
            return NULL;
        }
        if (g_mode == 1) break;
    }
    printf("[ring_thr mode=%d] CLEAN loops=%d\n", g_mode, loops);
    return NULL;
}
static int run_case(int mode, int door_mode, int steps, int iters, int sleep_ms) {
    g_stop = 0; g_exited = 0; g_rc = 0; g_mode = mode;
    struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    int rc = q4_dsp_open(q4_dsp_URI "&_dom=cdsp", &g_h);
    if (rc) { printf("mode=%d open fail 0x%x\n", mode, rc); return 1; }
    void *rp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 65536);
    int rfd = rpcmem_to_fd(rp);
    fastrpc_mmap(CDSP_DOMAIN_ID, rfd, rp, 0, 65536, FASTRPC_MAP_FD);
    int32_t mrc = 0; uint64 dva = 0, dpa = 0;
    q4_dsp_map_fd_va(g_h, rfd, &mrc, &dva, &dpa);
    q4_ipc_ring_t *r = (q4_ipc_ring_t *)rp;
    memset(r, 0, 65536);
    r->magic = Q4_IPC_MAGIC; r->abi_version = Q4_IPC_ABI_VERSION;
    r->ring_bytes = sizeof(q4_ipc_ring_t);
    r->requested_threads = 8; r->doorbell_mode = (uint32_t)door_mode;
    uint32_t aw = 0;
    q4_dsp_init_session(g_h, dva, 65536, 8, 0, &aw);
    pthread_t th; pthread_create(&th, NULL, ring_thr, NULL);
    double t0 = now_s();
    int passed = 0;
    for (int s = 1; s <= steps; s++) {
        uint64_t h = r->cmd_head;
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.seq = h + 1;
        cmd.opcode = iters > 0 ? Q4_OP_BENCH_KERNEL : Q4_OP_PING;
        cmd.debug_point = 1; cmd.arg[3] = 2048; cmd.arg[4] = (uint32_t)iters;
        cmd.flags = Q4_STEP_FLAG_REF_C_KERNELS;
        r->cmds[h & Q4_IPC_RING_MASK] = cmd;
        __asm__ volatile("dsb osh" ::: "memory");
        __atomic_store_n(&r->cmd_head, h + 1, __ATOMIC_RELEASE);
        __asm__ volatile("dsb osh" ::: "memory");
        double w0 = now_s();
        int ok = 0;
        while (now_s() - w0 < 3.0) {
            if (__atomic_load_n(&g_exited, __ATOMIC_ACQUIRE)) break;
            uint64_t ct = r->cpl_tail;
            uint64_t ch = __atomic_load_n(&r->cpl_head, __ATOMIC_ACQUIRE);
            if (ch > ct) {
                q4_cpl_t c = r->cpls[ct & Q4_IPC_RING_MASK];
                __atomic_store_n(&r->cpl_tail, ct + 1, __ATOMIC_RELEASE);
                if (c.seq == cmd.seq) { ok = 1; passed = s; break; }
            }
            usleep(1000);
        }
        if (!ok) {
            printf("CASE(mode=%d db=%d it=%d): FAIL at step=%d/%d t=%.2fs exited=%d rc=0x%x\n",
                   mode, door_mode, iters, s, steps, now_s()-t0, g_exited, g_rc);
            fflush(stdout);
            break;
        }
        if (sleep_ms > 0) usleep((useconds_t)sleep_ms * 1000u);
    }
    if (passed == steps) {
        printf("CASE(mode=%d db=%d it=%d): PASS all %d steps in %.2fs!\n",
               mode, door_mode, iters, steps, now_s()-t0);
        fflush(stdout);
    }
    __atomic_store_n(&g_stop, 1, __ATOMIC_RELEASE);
    q4_dsp_stop_ring(g_h);
    __atomic_store_n(&r->shutdown_req, 1, __ATOMIC_RELEASE);
    __asm__ volatile("dsb osh" ::: "memory");
    pthread_join(th, NULL);
    int32_t urc = 0;
    q4_dsp_unmap_fd_va(g_h, rfd, &urc);
    fastrpc_munmap(CDSP_DOMAIN_ID, rfd, rp, 65536);
    rpcmem_free(rp);
    q4_dsp_close(g_h);
    return passed == steps ? 0 : 1;
}
int main(void) {
    /* A: max_cmds=1 re-enter RPC every ~0.41s for 14.3s (35 steps) */
    run_case(0, Q4_DOORBELL_SPIN, 35, 8000, 0);
    /* B: single persistent RPC with ADAPTIVE doorbell (unlocks HVX + qurt_sleep(100us)) for 12s */
    run_case(1, Q4_DOORBELL_ADAPTIVE, 25, 0, 500);
    return 0;
}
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
static volatile int g_exited = 0;
static volatile int g_rc = 0;
static uint64_t g_done = 0, g_pcyc = 0;
static void *ring_thr(void *arg) {
    (void)arg;
    uint64 d=0, p=0;
    int rc = q4_dsp_run_ring_loop(g_h, 0, 0, &d, &p);
    g_done = d; g_pcyc = p; g_rc = rc;
    __atomic_store_n(&g_exited, 1, __ATOMIC_RELEASE);
    printf("[ring_thr] EXITED at %.2fs rc=0x%x done=%llu pcyc=%llu\n", now_s(), rc, (unsigned long long)d, (unsigned long long)p);
    fflush(stdout);
    return NULL;
}
int main(void) {
    struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    int rc = q4_dsp_open(q4_dsp_URI "&_dom=cdsp", &g_h);
    printf("open rc=0x%x\n", rc);
    if (rc) return 1;
    void *rp = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 65536);
    int rfd = rpcmem_to_fd(rp);
    rc = fastrpc_mmap(CDSP_DOMAIN_ID, rfd, rp, 0, 65536, FASTRPC_MAP_FD);
    int32_t mrc = 0; uint64 dva = 0, dpa = 0;
    q4_dsp_map_fd_va(g_h, rfd, &mrc, &dva, &dpa);
    printf("ring mmap=0x%x map_fd_va mrc=0x%x dva=0x%llx\n", rc, mrc, (unsigned long long)dva);
    q4_ipc_ring_t *r = (q4_ipc_ring_t *)rp;
    memset(r, 0, 65536);
    r->magic = Q4_IPC_MAGIC; r->abi_version = Q4_IPC_ABI_VERSION;
    r->ring_bytes = sizeof(q4_ipc_ring_t);
    r->requested_threads = 8; r->doorbell_mode = Q4_DOORBELL_SPIN;
    uint32_t aw = 0;
    rc = q4_dsp_init_session(g_h, dva, 65536, 8, 0, &aw);
    printf("init_session rc=0x%x aw=%u\n", rc, aw);
    pthread_t th; pthread_create(&th, NULL, ring_thr, NULL);
    double t0 = now_s();
    for (int step = 1; step <= 30; step++) {
        /* 0.5s busy Q4_OP_BENCH_KERNEL (kernel 1 sum_sq scalar ref: ~50us/it -> 10000 it = 500ms) */
        uint64_t h = r->cmd_head;
        q4_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.seq = h + 1;
        cmd.opcode = Q4_OP_BENCH_KERNEL;
        cmd.debug_point = 1;
        cmd.arg[3] = 2048;
        cmd.arg[4] = 8000; /* ~0.41s busy on DSP worker-0 holding HVX! */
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
                if (c.seq == cmd.seq) {
                    if (step == 1 || step % 5 == 0 || step >= 22)
                        printf("step %2d t=%.2fs st=%d us=%llu clk=%u dstate=%u\n",
                               step, now_s()-t0, c.status, (unsigned long long)c.dsp_time_us,
                               c.prof.dsp_clk_mhz, r->dsp_state);
                    fflush(stdout);
                    ok = 1; break;
                }
            }
            usleep(1000);
        }
        if (!ok) {
            printf("STALL at step=%d t=%.2fs exited=%d ring_rc=0x%x dstate=%u hb=%llu\n",
                   step, now_s()-t0, g_exited, g_rc, r->dsp_state, (unsigned long long)r->heartbeat_pcycles);
            break;
        }
    }
    q4_dsp_stop_ring(g_h);
    __atomic_store_n(&r->shutdown_req, 1, __ATOMIC_RELEASE);
    __asm__ volatile("dsb osh" ::: "memory");
    pthread_join(th, NULL);
    int32_t urc = 0;
    q4_dsp_unmap_fd_va(g_h, rfd, &urc);
    fastrpc_munmap(CDSP_DOMAIN_ID, rfd, rp, 65536);
    rpcmem_free(rp);
    q4_dsp_close(g_h);
    printf("CLEAN_EXIT t=%.2fs\n", now_s()-t0);
    return 0;
}
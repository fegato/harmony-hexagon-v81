/* SPDX-License-Identifier: Apache-2.0 */
// ARMv9 SME (Scalable Matrix Extension) real-silicon probe for Oryon Gen 3 (SM8850)
// Compiled with: aarch64-linux-android35-clang -O3 -march=armv9-a+sme
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <signal.h>
#include <setjmp.h>
#include <time.h>
#include <sys/auxv.h>
#include <pthread.h>
#include <sched.h>

static sigjmp_buf g_jmp;
static volatile int g_sig = 0;

static void sigill_handler(int sig) {
    g_sig = sig;
    siglongjmp(g_jmp, 1);
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t read_svl_bytes(void) {
    uint64_t vl = 0;
    // rdsvl x0, #1
    __asm__ volatile("rdsvl %0, #1" : "=r"(vl));
    return vl;
}

static void run_sme_fmopa_check(uint32_t *out_row0, uint64_t svl_bytes) {
    // Fill z0.h = 1.0 (0x3c00), z1.h = 0.5 (0x3800)
    // fmopa za0.s, p0/m, p0/m, z0.h, z1.h -> each element adds 2 * (1.0 * 0.5) = 1.0f (FP16 2-way widening!)
    uint16_t a_val = 0x3c00u; // 1.0
    uint16_t b_val = 0x3800u; // 0.5
    (void)svl_bytes;
    __asm__ volatile(
        "smstart\n"
        "ptrue p0.h\n"
        "ptrue p1.s\n"
        "dup z0.h, %w[av]\n"
        "dup z1.h, %w[bv]\n"
        "zero {za}\n"
        "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
        "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
        "mov w12, #0\n"
        "mova z2.s, p1/m, za0h.s[w12, #0]\n"
        "st1w {z2.s}, p1, [%[dst]]\n"
        "smstop\n"
        :
        : [av] "r"(a_val), [bv] "r"(b_val), [dst] "r"(out_row0)
        : "x12", "memory",
          "z0", "z1", "z2", "p0", "p1"
    );
}

static void run_sme_smopa_check(int32_t *out_row0) {
    // smopa za0.s, p0/m, p0/m, z0.b, z1.b -> each element adds 4 * (2 * 3) = 24
    uint32_t a_val = 2;
    uint32_t b_val = 3;
    __asm__ volatile(
        "smstart\n"
        "ptrue p0.b\n"
        "ptrue p1.s\n"
        "dup z0.b, %w[av]\n"
        "dup z1.b, %w[bv]\n"
        "zero {za}\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "mov w12, #0\n"
        "mova z2.s, p1/m, za0h.s[w12, #0]\n"
        "st1w {z2.s}, p1, [%[dst]]\n"
        "smstop\n"
        :
        : [av] "r"(a_val), [bv] "r"(b_val), [dst] "r"(out_row0)
        : "x12", "memory",
          "z0", "z1", "z2", "p0", "p1"
    );
}

static void run_sme_fmopa_bench(uint64_t iters) {
    // 4 independent tiles za0..za3 unrolled 4x = 16 fmopa per loop iter
    __asm__ volatile(
        "smstart\n"
        "ptrue p0.h\n"
        "mov w11, #0x3c00\n"
        "dup z0.h, w11\n"
        "dup z1.h, w11\n"
        "dup z2.h, w11\n"
        "dup z3.h, w11\n"
        "zero {za}\n"
        "mov x10, %[n]\n"
        "1:\n"
        "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
        "fmopa za1.s, p0/m, p0/m, z0.h, z2.h\n"
        "fmopa za2.s, p0/m, p0/m, z3.h, z1.h\n"
        "fmopa za3.s, p0/m, p0/m, z3.h, z2.h\n"
        "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
        "fmopa za1.s, p0/m, p0/m, z0.h, z2.h\n"
        "fmopa za2.s, p0/m, p0/m, z3.h, z1.h\n"
        "fmopa za3.s, p0/m, p0/m, z3.h, z2.h\n"
        "subs x10, x10, #1\n"
        "b.ne 1b\n"
        "smstop\n"
        :
        : [n] "r"(iters)
        : "x10", "x11", "z0", "z1", "z2", "z3", "p0", "cc"
    );
}

static void run_sme_smopa_bench(uint64_t iters) {
    // 8 smopa.s per loop iter
    __asm__ volatile(
        "smstart\n"
        "ptrue p0.b\n"
        "mov w11, #2\n"
        "dup z0.b, w11\n"
        "dup z1.b, w11\n"
        "dup z2.b, w11\n"
        "dup z3.b, w11\n"
        "zero {za}\n"
        "mov x10, %[n]\n"
        "1:\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z2.b\n"
        "smopa za2.s, p0/m, p0/m, z3.b, z1.b\n"
        "smopa za3.s, p0/m, p0/m, z3.b, z2.b\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z2.b\n"
        "smopa za2.s, p0/m, p0/m, z3.b, z1.b\n"
        "smopa za3.s, p0/m, p0/m, z3.b, z2.b\n"
        "subs x10, x10, #1\n"
        "b.ne 1b\n"
        "smstop\n"
        :
        : [n] "r"(iters)
        : "x10", "x11", "z0", "z1", "z2", "z3", "p0", "cc"
    );
}

typedef struct {
    int cpu;
    int mode; // 0=fmopa, 1=smopa
    uint64_t iters;
} sme_targ_t;

static void *sme_thread(void *p) {
    sme_targ_t *a = (sme_targ_t *)p;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(a->cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
    if (a->mode == 0) run_sme_fmopa_bench(a->iters);
    else run_sme_smopa_bench(a->iters);
    return NULL;
}

void probe_arm_sme(void) {
    printf("\n=== ORYON GEN 3 ARM SME REAL-SILICON PROBE ===\n");
    unsigned long hc2 = getauxval(AT_HWCAP2);
    // Linux aarch64 hwcap2: bit 23 = SME, bit 26 = SME_I16I64, bit 27 = SME_F64F64,
    // bit 28 = SME_I8I32, bit 29 = SME_F16F32, bit 30 = SME_B16F32, bit 31 = SME_F32F32
    printf("  AT_HWCAP2 = 0x%016lx (SME=%lu, I8I32=%lu, F16F32=%lu, B16F32=%lu, F32F32=%lu)\n",
           hc2, (hc2>>23)&1ul, (hc2>>28)&1ul, (hc2>>29)&1ul, (hc2>>30)&1ul, (hc2>>31)&1ul);

    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sigill_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGILL, &sa, &old_sa);
    sigaction(SIGSYS, &sa, NULL);

    uint64_t svl = 0;
    g_sig = 0;
    if (sigsetjmp(g_jmp, 1) == 0) {
        svl = read_svl_bytes();
        printf("  rdsvl (streaming VL) = %llu bytes (%llu bits, ZA tile = %llux%llu fp32)\n",
               (unsigned long long)svl, (unsigned long long)(svl * 8),
               (unsigned long long)(svl / 4), (unsigned long long)(svl / 4));
    } else {
        printf("  rdsvl TRAPPED with signal %d! SME NOT executable from adb shell.\n", g_sig);
        sigaction(SIGILL, &old_sa, NULL);
        return;
    }

    uint32_t fbuf[64] __attribute__((aligned(64)));
    int32_t  ibuf[64] __attribute__((aligned(64)));
    memset(fbuf, 0, sizeof(fbuf));
    memset(ibuf, 0, sizeof(ibuf));

    int fmopa_ok = 0, smopa_ok = 0;
    g_sig = 0;
    if (sigsetjmp(g_jmp, 1) == 0) {
        run_sme_fmopa_check(fbuf, svl);
        float v0;
        memcpy(&v0, &fbuf[0], 4);
        printf("  smef16f32 (2x fmopa 1.0*0.5): OK! row0[0]=%.3f (expect 2.000)\n", v0);
        fmopa_ok = (v0 == 2.0f);
    } else {
        printf("  smef16f32 TRAPPED with signal %d!\n", g_sig);
    }

    g_sig = 0;
    if (sigsetjmp(g_jmp, 1) == 0) {
        run_sme_smopa_check(ibuf);
        printf("  smei8i32  (2x smopa 2*3):     OK! row0[0]=%d (expect 48)\n", ibuf[0]);
        smopa_ok = (ibuf[0] == 48);
    } else {
        printf("  smei8i32  TRAPPED with signal %d!\n", g_sig);
    }

    uint64_t dim = svl / 4; // number of 32-bit lanes per ZA dimension (16 for 512-bit SVL)
    if (fmopa_ok) {
        // Each fmopa does dim * dim * 2 MACs = dim * dim * 4 FLOPs
        int cfgs[][9] = {
            {1, 7},                      // 1T prime (4.61 GHz)
            {2, 6, 7},                   // 2T prime
            {6, 0, 1, 2, 3, 4, 5},       // 6T perf (3.63 GHz)
            {8, 0, 1, 2, 3, 4, 5, 6, 7}, // 8T all
        };
        const char *labels[] = {"1T prime", "2T prime", "6T perf ", "8T all  "};
        uint64_t iters = 20000000ull; // 160M fmopa per thread
        for (int c = 0; c < 4; c++) {
            int nt = cfgs[c][0];
            pthread_t th[8];
            sme_targ_t ag[8];
            double t0 = now_s();
            for (int t = 0; t < nt; t++) {
                ag[t].cpu = cfgs[c][t + 1];
                ag[t].mode = 0;
                ag[t].iters = iters;
                pthread_create(&th[t], NULL, sme_thread, &ag[t]);
            }
            for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
            double dt = now_s() - t0;
            double flops = (double)nt * (double)iters * 8.0 * (double)(dim * dim * 4);
            printf("  SME FP16->FP32 %s: %.3fs => %6.2f TFLOPS\n", labels[c], dt, flops / (dt * 1e12));
        }
    }
    if (smopa_ok) {
        // Each smopa does dim * dim * 4 MACs = dim * dim * 8 OPs
        int cfgs[][9] = {
            {1, 7},
            {2, 6, 7},
            {8, 0, 1, 2, 3, 4, 5, 6, 7},
        };
        const char *labels[] = {"1T prime", "2T prime", "8T all  "};
        uint64_t iters = 20000000ull;
        for (int c = 0; c < 3; c++) {
            int nt = cfgs[c][0];
            pthread_t th[8];
            sme_targ_t ag[8];
            double t0 = now_s();
            for (int t = 0; t < nt; t++) {
                ag[t].cpu = cfgs[c][t + 1];
                ag[t].mode = 1;
                ag[t].iters = iters;
                pthread_create(&th[t], NULL, sme_thread, &ag[t]);
            }
            for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
            double dt = now_s() - t0;
            double ops = (double)nt * (double)iters * 8.0 * (double)(dim * dim * 8);
            printf("  SME INT8->INT32 %s: %.3fs => %6.2f TOPS\n", labels[c], dt, ops / (dt * 1e12));
        }
    }
    sigaction(SIGILL, &old_sa, NULL);
}

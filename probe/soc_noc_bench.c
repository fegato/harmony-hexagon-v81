/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <arm_neon.h>
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include "remote.h"
#include "rpcmem.h"
#include "npu_probe.h"

extern void probe_arm_sme(void);

// Fallback definitions for Qualcomm DMA-BUF zero-copy OpenCL extension
#ifndef CL_MEM_EXT_HOST_PTR_QCOM
#define CL_MEM_EXT_HOST_PTR_QCOM (1u << 29)
#endif
#ifndef CL_MEM_HOST_WRITEBACK_QCOM
#define CL_MEM_HOST_WRITEBACK_QCOM 0x40A5
#endif
#ifndef CL_MEM_HOST_UNCACHED_QCOM
#define CL_MEM_HOST_UNCACHED_QCOM 0x40A4
#endif
#ifndef CL_MEM_HOST_IOCOHERENT_QCOM
#define CL_MEM_HOST_IOCOHERENT_QCOM 0x40A9
#endif
#ifndef CL_MEM_ION_HOST_PTR_QCOM
#define CL_MEM_ION_HOST_PTR_QCOM 0x40A8
#endif
#ifndef CL_MEM_DMABUF_HOST_PTR_QCOM
#define CL_MEM_DMABUF_HOST_PTR_QCOM 0x4117
#endif

typedef struct {
    cl_uint allocation_type;
    cl_uint host_cache_policy;
} qcom_ext_host_ptr_t;

typedef struct {
    qcom_ext_host_ptr_t ext_host_ptr;
    int filedesc;
    void *hostptr;
} qcom_fd_host_ptr_t;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ---------------------------------------------------------------------------
// Oryon Gen 3 NEON streaming read kernel (128B/iter, 8x vld1q_u64 -> 4x veorq)
// ---------------------------------------------------------------------------
static uint64_t cpu_neon_read_stream(const uint8_t *ptr, size_t n_bytes) {
    size_t n_blk = n_bytes >> 7; // 128 B per iter
    const uint64_t *p = (const uint64_t *)ptr;
    uint64x2_t a0 = vdupq_n_u64(0), a1 = vdupq_n_u64(0);
    uint64x2_t a2 = vdupq_n_u64(0), a3 = vdupq_n_u64(0);
    for (size_t i = 0; i < n_blk; i++) {
        uint64x2_t x0 = vld1q_u64(p + 0);
        uint64x2_t x1 = vld1q_u64(p + 2);
        uint64x2_t x2 = vld1q_u64(p + 4);
        uint64x2_t x3 = vld1q_u64(p + 6);
        uint64x2_t x4 = vld1q_u64(p + 8);
        uint64x2_t x5 = vld1q_u64(p + 10);
        uint64x2_t x6 = vld1q_u64(p + 12);
        uint64x2_t x7 = vld1q_u64(p + 14);
        p += 16;
        a0 = veorq_u64(a0, veorq_u64(x0, x4));
        a1 = veorq_u64(a1, veorq_u64(x1, x5));
        a2 = veorq_u64(a2, veorq_u64(x2, x6));
        a3 = veorq_u64(a3, veorq_u64(x3, x7));
    }
    a0 = veorq_u64(veorq_u64(a0, a1), veorq_u64(a2, a3));
    return vgetq_lane_u64(a0, 0) ^ vgetq_lane_u64(a0, 1);
}

typedef struct {
    const uint8_t *ptr;
    size_t n_bytes;
    int cpu_id;
    int iters;
    atomic_int *stop_flag;
    atomic_int *active_cnt;
    atomic_int *go_flag;
    uint64_t bytes_done;
    uint64_t csum;
} cpu_bw_arg_t;

static void *cpu_bw_worker_fixed(void *arg) {
    cpu_bw_arg_t *a = (cpu_bw_arg_t *)arg;
    if (a->cpu_id >= 0) {
        cpu_set_t set; CPU_ZERO(&set); CPU_SET(a->cpu_id, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
    atomic_fetch_add(a->active_cnt, 1);
    while (!atomic_load(a->go_flag)) {}
    uint64_t cs = 0;
    for (int i = 0; i < a->iters; i++) {
        uint64_t v = cpu_neon_read_stream(a->ptr, a->n_bytes);
        cs = ((cs << 1) | (cs >> 63)) ^ v;
    }
    a->csum = cs;
    a->bytes_done = (uint64_t)a->n_bytes * (uint64_t)a->iters;
    return NULL;
}

static void bench_cpu_solo(const uint8_t *buf, size_t sz) {
    printf("\n=== ORYON GEN 3 CPU SOLO LPDDR5X READ BANDWIDTH (%zu MB NEON) ===\n", sz >> 20);
    struct { int nt; int cpus[8]; const char *label; } cfgs[] = {
        { 1, {7},                   "1T prime (4.61 GHz)" },
        { 1, {0},                   "1T perf  (3.63 GHz)" },
        { 2, {6,7},                 "2T prime" },
        { 4, {4,5,6,7},             "4T (2 prime + 2 perf)" },
        { 6, {0,1,2,3,4,5},         "6T perf" },
        { 6, {2,3,4,5,6,7},         "6T (2 prime + 4 perf)" },
        { 8, {0,1,2,3,4,5,6,7},     "8T all cores" },
    };
    for (size_t c = 0; c < sizeof(cfgs)/sizeof(cfgs[0]); c++) {
        int nt = cfgs[c].nt;
        size_t chunk = (sz / (size_t)nt) & ~127ull;
        pthread_t th[8];
        cpu_bw_arg_t ag[8];
        atomic_int active = 0, go = 0;
        int iters = 5;
        for (int t = 0; t < nt; t++) {
            ag[t].ptr = buf + (size_t)t * chunk;
            ag[t].n_bytes = chunk;
            ag[t].cpu_id = cfgs[c].cpus[t];
            ag[t].iters = iters;
            ag[t].active_cnt = &active;
            ag[t].go_flag = &go;
            ag[t].bytes_done = 0;
            ag[t].csum = 0;
            pthread_create(&th[t], NULL, cpu_bw_worker_fixed, &ag[t]);
        }
        while (atomic_load(&active) < nt) sched_yield();
        double t0 = now_s();
        atomic_store(&go, 1);
        uint64_t tot = 0, cs = 0;
        for (int t = 0; t < nt; t++) {
            pthread_join(th[t], NULL);
            tot += ag[t].bytes_done;
            cs ^= ag[t].csum;
        }
        double dt = now_s() - t0;
        printf("  %-24s: %6.1f ms => %6.2f GB/s (csum=0x%016llx)\n",
               cfgs[c].label, dt * 1e3, (double)tot / (dt * 1e9), (unsigned long long)cs);
    }
}

// ---------------------------------------------------------------------------
// OpenCL dynamic loader for Adreno 840v2
// ---------------------------------------------------------------------------
typedef struct {
    void *lib;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void *, size_t *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
                                void (*)(const char *, const void *, size_t, void *), void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
                           void (*)(cl_program, void *), void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                                   const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *,
                                cl_uint, const cl_event *, cl_event *);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);

    cl_platform_id plat;
    cl_device_id dev;
    cl_context ctx;
    cl_command_queue q;
    cl_program prog;
    cl_kernel kern;
    cl_mem out_buf;
    int has_ext_host_ptr;
    int has_dmabuf;
    int has_ion;
    int has_iocoherent;
    int ok;
} ocl_t;

static const char *OCL_BW_SRC =
"__kernel void read_bw_f4(__global const uint4 * restrict src, __global uint * restrict out, const uint n_vec4) {\n"
"    const uint gid = get_global_id(0);\n"
"    const uint stride = get_global_size(0);\n"
"    uint4 acc0 = (uint4)(0), acc1 = (uint4)(0), acc2 = (uint4)(0), acc3 = (uint4)(0);\n"
"    uint i = gid;\n"
"    const uint s4 = stride * 4u;\n"
"    for (; i + stride * 3u < n_vec4; i += s4) {\n"
"        acc0 ^= src[i];\n"
"        acc1 ^= src[i + stride];\n"
"        acc2 ^= src[i + stride * 2u];\n"
"        acc3 ^= src[i + stride * 3u];\n"
"    }\n"
"    for (; i < n_vec4; i += stride) {\n"
"        acc0 ^= src[i];\n"
"    }\n"
"    uint4 a = (acc0 ^ acc1) ^ (acc2 ^ acc3);\n"
"    if (gid < 1024u) {\n"
"        out[gid] = a.x ^ a.y ^ a.z ^ a.w;\n"
"    }\n"
"}\n";

static int init_ocl(ocl_t *o) {
    memset(o, 0, sizeof(*o));
    const char *paths[] = { "/vendor/lib64/libOpenCL.so", "/vendor/lib64/libOpenCL_adreno.so", "libOpenCL.so" };
    for (int i = 0; i < 3 && !o->lib; i++) {
        o->lib = dlopen(paths[i], RTLD_NOW);
    }
    if (!o->lib) { printf("  OpenCL dlopen failed: %s\n", dlerror()); return -1; }

    #define LOAD(fn) do { o->fn = dlsym(o->lib, "cl" #fn); if (!o->fn) { printf("  missing cl" #fn "\n"); return -2; } } while(0)
    LOAD(GetPlatformIDs); LOAD(GetPlatformInfo); LOAD(GetDeviceIDs); LOAD(GetDeviceInfo);
    LOAD(CreateContext); LOAD(CreateCommandQueue); LOAD(CreateBuffer);
    LOAD(CreateProgramWithSource); LOAD(BuildProgram); LOAD(GetProgramBuildInfo);
    LOAD(CreateKernel); LOAD(SetKernelArg); LOAD(EnqueueNDRangeKernel);
    LOAD(EnqueueReadBuffer); LOAD(Finish);
    LOAD(ReleaseMemObject); LOAD(ReleaseKernel); LOAD(ReleaseProgram);
    LOAD(ReleaseCommandQueue); LOAD(ReleaseContext);
    #undef LOAD

    cl_uint np = 0, nd = 0;
    cl_int err = o->GetPlatformIDs(1, &o->plat, &np);
    if (err != CL_SUCCESS || np == 0) { printf("  clGetPlatformIDs err=%d np=%u\n", err, np); return -3; }
    err = o->GetDeviceIDs(o->plat, CL_DEVICE_TYPE_GPU, 1, &o->dev, &nd);
    if (err != CL_SUCCESS || nd == 0) { printf("  clGetDeviceIDs err=%d nd=%u\n", err, nd); return -4; }

    char pname[256] = {0}, dname[256] = {0}, dver[256] = {0}, exts[8192] = {0};
    cl_uint cu = 0, mhz = 0;
    cl_ulong gmem = 0, gcache = 0, lmem = 0, maxalloc = 0;
    o->GetPlatformInfo(o->plat, CL_PLATFORM_NAME, sizeof(pname), pname, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_VERSION, sizeof(dver), dver, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(maxalloc), &maxalloc, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE, sizeof(gcache), &gcache, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
    o->GetDeviceInfo(o->dev, CL_DEVICE_EXTENSIONS, sizeof(exts), exts, NULL);

    o->has_ext_host_ptr = (strstr(exts, "cl_qcom_ext_host_ptr") != NULL);
    o->has_dmabuf       = (strstr(exts, "cl_qcom_dmabuf_host_ptr") != NULL);
    o->has_ion          = (strstr(exts, "cl_qcom_ion_host_ptr") != NULL);
    o->has_iocoherent   = (strstr(exts, "cl_qcom_ext_host_ptr_iocoherent") != NULL);

    printf("\n=== ADRENO 840v2 OPENCL DEVICE INFO ===\n");
    printf("  Platform          : %s\n", pname);
    printf("  Device            : %s (%s)\n", dname, dver);
    printf("  Compute Units     : %u @ %u MHz\n", cu, mhz);
    printf("  Global Mem        : %.2f GiB (max alloc %.2f GiB)\n",
           gmem / (1024.0*1024*1024), maxalloc / (1024.0*1024*1024));
    printf("  Global Cache / LM : %llu KB / %llu KB\n",
           (unsigned long long)(gcache >> 10), (unsigned long long)(lmem >> 10));
    printf("  QCOM Zero-Copy    : ext_host_ptr=%d | dmabuf_host_ptr=%d | ion_host_ptr=%d | iocoherent=%d\n",
           o->has_ext_host_ptr, o->has_dmabuf, o->has_ion, o->has_iocoherent);
    printf("  Other key exts    : fp16=%d | subgroups=%d | dot_product=%d | reqd_sub_group=%d\n",
           strstr(exts, "cl_khr_fp16") != NULL,
           strstr(exts, "cl_khr_subgroups") != NULL,
           strstr(exts, "cl_khr_integer_dot_product") != NULL,
           strstr(exts, "cl_qcom_reqd_sub_group_size") != NULL);

    cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM, (cl_context_properties)o->plat,
#ifdef CL_CONTEXT_PERF_HINT_QCOM
        CL_CONTEXT_PERF_HINT_QCOM, CL_PERF_HINT_HIGH_QCOM,
#endif
        0
    };
    o->ctx = o->CreateContext(props, 1, &o->dev, NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        o->ctx = o->CreateContext(NULL, 1, &o->dev, NULL, NULL, &err);
    }
    if (err != CL_SUCCESS) { printf("  CreateContext err=%d\n", err); return -5; }
    o->q = o->CreateCommandQueue(o->ctx, o->dev, 0, &err);
    if (err != CL_SUCCESS) { printf("  CreateCommandQueue err=%d\n", err); return -6; }

    size_t slen = strlen(OCL_BW_SRC);
    o->prog = o->CreateProgramWithSource(o->ctx, 1, &OCL_BW_SRC, &slen, &err);
    err = o->BuildProgram(o->prog, 1, &o->dev, "-cl-fast-relaxed-math", NULL, NULL);
    if (err != CL_SUCCESS) {
        char blog[2048] = {0};
        o->GetProgramBuildInfo(o->prog, o->dev, CL_PROGRAM_BUILD_LOG, sizeof(blog), blog, NULL);
        printf("  BuildProgram err=%d: %s\n", err, blog);
        return -7;
    }
    o->kern = o->CreateKernel(o->prog, "read_bw_f4", &err);
    if (err != CL_SUCCESS) { printf("  CreateKernel err=%d\n", err); return -8; }
    o->out_buf = o->CreateBuffer(o->ctx, CL_MEM_WRITE_ONLY, 1024 * sizeof(cl_uint), NULL, &err);
    o->ok = 1;
    return 0;
}

static cl_mem try_import_dmabuf(ocl_t *o, int fd, void *host_ptr, size_t sz, const char **desc_out) {
    struct { cl_uint type; cl_uint policy; const char *name; } tries[] = {
        { CL_MEM_DMABUF_HOST_PTR_QCOM, CL_MEM_HOST_IOCOHERENT_QCOM, "DMABUF_QCOM(0x4117)+IOCOHERENT" },
        { CL_MEM_DMABUF_HOST_PTR_QCOM, CL_MEM_HOST_WRITEBACK_QCOM,  "DMABUF_QCOM(0x4117)+WRITEBACK" },
        { 0x40A0,                      CL_MEM_HOST_IOCOHERENT_QCOM, "DMABUF_QCOM(0x40A0)+IOCOHERENT" },
        { 0x40A0,                      CL_MEM_HOST_WRITEBACK_QCOM,  "DMABUF_QCOM(0x40A0)+WRITEBACK" },
        { CL_MEM_ION_HOST_PTR_QCOM,    CL_MEM_HOST_IOCOHERENT_QCOM, "ION_QCOM(0x40A8)+IOCOHERENT" },
        { CL_MEM_ION_HOST_PTR_QCOM,    CL_MEM_HOST_WRITEBACK_QCOM,  "ION_QCOM(0x40A8)+WRITEBACK" },
        { CL_MEM_ION_HOST_PTR_QCOM,    CL_MEM_HOST_UNCACHED_QCOM,   "ION_QCOM(0x40A8)+UNCACHED" },
    };
    for (size_t i = 0; i < sizeof(tries)/sizeof(tries[0]); i++) {
        qcom_fd_host_ptr_t hp;
        memset(&hp, 0, sizeof(hp));
        hp.ext_host_ptr.allocation_type = tries[i].type;
        hp.ext_host_ptr.host_cache_policy = tries[i].policy;
        hp.filedesc = fd;
        hp.hostptr = host_ptr;
        cl_int err = 0;
        cl_mem m = o->CreateBuffer(o->ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM,
                                   sz, &hp, &err);
        if (err == CL_SUCCESS && m) {
            if (desc_out) *desc_out = tries[i].name;
            return m;
        }
    }
    return NULL;
}

static double run_gpu_bw_once(ocl_t *o, cl_mem mem, size_t sz, int iters, size_t gws, size_t lws, uint32_t *csum_out) {
    cl_uint n_vec4 = (cl_uint)(sz / 16u);
    o->SetKernelArg(o->kern, 0, sizeof(cl_mem), &mem);
    o->SetKernelArg(o->kern, 1, sizeof(cl_mem), &o->out_buf);
    o->SetKernelArg(o->kern, 2, sizeof(cl_uint), &n_vec4);
    // Warmup
    o->EnqueueNDRangeKernel(o->q, o->kern, 1, NULL, &gws, &lws, 0, NULL, NULL);
    o->Finish(o->q);

    double t0 = now_s();
    for (int i = 0; i < iters; i++) {
        o->EnqueueNDRangeKernel(o->q, o->kern, 1, NULL, &gws, &lws, 0, NULL, NULL);
    }
    o->Finish(o->q);
    double dt = now_s() - t0;

    if (csum_out) {
        cl_uint tmp[1024] = {0};
        o->EnqueueReadBuffer(o->q, o->out_buf, CL_TRUE, 0, sizeof(tmp), tmp, 0, NULL, NULL);
        uint32_t c = 0;
        for (int i = 0; i < 1024; i++) c ^= tmp[i];
        *csum_out = c;
    }
    return ((double)sz * iters) / (dt * 1e9);
}

// ---------------------------------------------------------------------------
// Concurrent Full-SoC NoC Contention Test (steady-state overlapped window)
// ---------------------------------------------------------------------------
typedef struct {
    int enabled;
    atomic_int *go;
    atomic_int *stop;
    atomic_int *ready;
    double elapsed_s;
    uint64_t bytes;
    // NPU
    remote_handle64 h_dsp;
    uint8_t *dsp_buf;
    size_t dsp_sz;
    uint32_t dsp_thr;
    uint32_t dsp_mode;
    // GPU
    ocl_t *ocl;
    cl_mem gpu_mem;
    size_t gpu_sz;
    size_t gpu_gws;
    size_t gpu_lws;
    // CPU
    uint8_t *cpu_buf;
    size_t cpu_sz;
} master_ctx_t;

static void *npu_runner(void *p) {
    master_ctx_t *m = (master_ctx_t *)p;
    // Pre-warmup 1 call
    uint64_t us = 0, cyc = 0; uint32_t cs = 0;
    npu_probe_bench_hvx_bw(m->h_dsp, m->dsp_buf, (int)m->dsp_sz, m->dsp_thr, 1, m->dsp_mode, &us, &cyc, &cs);
    atomic_fetch_add(m->ready, 1);
    while (!atomic_load(m->go)) {}
    double t0 = now_s();
    uint64_t tot = 0;
    uint64_t eff_sz = ((m->dsp_sz / m->dsp_thr) & ~1023ull) * m->dsp_thr;
    while (!atomic_load(m->stop)) {
        int rc = npu_probe_bench_hvx_bw(m->h_dsp, m->dsp_buf, (int)m->dsp_sz, m->dsp_thr, 16, m->dsp_mode, &us, &cyc, &cs);
        if (rc != 0) break;
        tot += eff_sz * 16ull;
    }
    m->elapsed_s = now_s() - t0;
    m->bytes = tot;
    return NULL;
}

static void *gpu_runner(void *p) {
    master_ctx_t *m = (master_ctx_t *)p;
    ocl_t *o = m->ocl;
    cl_uint n_vec4 = (cl_uint)(m->gpu_sz / 16u);
    o->SetKernelArg(o->kern, 0, sizeof(cl_mem), &m->gpu_mem);
    o->SetKernelArg(o->kern, 1, sizeof(cl_mem), &o->out_buf);
    o->SetKernelArg(o->kern, 2, sizeof(cl_uint), &n_vec4);
    o->EnqueueNDRangeKernel(o->q, o->kern, 1, NULL, &m->gpu_gws, &m->gpu_lws, 0, NULL, NULL);
    o->Finish(o->q);

    atomic_fetch_add(m->ready, 1);
    while (!atomic_load(m->go)) {}
    double t0 = now_s();
    uint64_t tot = 0;
    while (!atomic_load(m->stop)) {
        for (int k = 0; k < 4; k++) {
            o->EnqueueNDRangeKernel(o->q, o->kern, 1, NULL, &m->gpu_gws, &m->gpu_lws, 0, NULL, NULL);
        }
        o->Finish(o->q);
        tot += (uint64_t)m->gpu_sz * 4ull;
    }
    m->elapsed_s = now_s() - t0;
    m->bytes = tot;
    return NULL;
}

static void *cpu_sub_runner(void *p) {
    cpu_bw_arg_t *a = (cpu_bw_arg_t *)p;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(a->cpu_id, &set);
    sched_setaffinity(0, sizeof(set), &set);
    atomic_fetch_add(a->active_cnt, 1);
    while (!atomic_load(a->go_flag)) {}
    uint64_t tot = 0, cs = 0;
    while (!atomic_load(a->stop_flag)) {
        cs ^= cpu_neon_read_stream(a->ptr, a->n_bytes);
        tot += a->n_bytes;
    }
    a->bytes_done = tot;
    a->csum = cs;
    return NULL;
}

static void *cpu_runner(void *p) {
    master_ctx_t *m = (master_ctx_t *)p;
    const int nt = 6; // leave 2 cores lightly available for NPU/GPU driver dispatch so zero host starvation!
    // Use 2 prime (6,7) + 4 perf (2,3,4,5) -> check if 8T vs 6T differs in solo output
    int cpus[6] = {2, 3, 4, 5, 6, 7};
    size_t chunk = (m->cpu_sz / (size_t)nt) & ~127ull;
    pthread_t th[6];
    cpu_bw_arg_t ag[6];
    atomic_int sub_ready = 0;
    for (int t = 0; t < nt; t++) {
        ag[t].ptr = m->cpu_buf + (size_t)t * chunk;
        ag[t].n_bytes = chunk;
        ag[t].cpu_id = cpus[t];
        ag[t].active_cnt = &sub_ready;
        ag[t].go_flag = m->go;
        ag[t].stop_flag = m->stop;
        ag[t].bytes_done = 0;
        ag[t].csum = 0;
        pthread_create(&th[t], NULL, cpu_sub_runner, &ag[t]);
    }
    while (atomic_load(&sub_ready) < nt) sched_yield();
    atomic_fetch_add(m->ready, 1);
    while (!atomic_load(m->go)) {}
    double t0 = now_s();
    uint64_t tot = 0;
    for (int t = 0; t < nt; t++) {
        pthread_join(th[t], NULL);
        tot += ag[t].bytes_done;
    }
    m->elapsed_s = now_s() - t0;
    m->bytes = tot;
    return NULL;
}

static void run_noc_combo(const char *label, int use_npu, int use_gpu, int use_cpu,
                          remote_handle64 h_dsp, uint8_t *dsp_buf, size_t dsp_sz, uint32_t dsp_thr, uint32_t dsp_mode,
                          ocl_t *ocl, cl_mem gpu_mem, size_t gpu_sz, size_t gpu_gws, size_t gpu_lws,
                          uint8_t *cpu_buf, size_t cpu_sz, double dur_s) {
    atomic_int go = 0, stop = 0, ready = 0;
    master_ctx_t mn = {0}, mg = {0}, mc = {0};
    pthread_t tn, tg, tc;
    int expected = (use_npu ? 1 : 0) + (use_gpu ? 1 : 0) + (use_cpu ? 1 : 0);

    if (use_npu) {
        mn.go = &go; mn.stop = &stop; mn.ready = &ready;
        mn.h_dsp = h_dsp; mn.dsp_buf = dsp_buf; mn.dsp_sz = dsp_sz;
        mn.dsp_thr = dsp_thr; mn.dsp_mode = dsp_mode;
        pthread_create(&tn, NULL, npu_runner, &mn);
    }
    if (use_gpu) {
        mg.go = &go; mg.stop = &stop; mg.ready = &ready;
        mg.ocl = ocl; mg.gpu_mem = gpu_mem; mg.gpu_sz = gpu_sz;
        mg.gpu_gws = gpu_gws; mg.gpu_lws = gpu_lws;
        pthread_create(&tg, NULL, gpu_runner, &mg);
    }
    if (use_cpu) {
        mc.go = &go; mc.stop = &stop; mc.ready = &ready;
        mc.cpu_buf = cpu_buf; mc.cpu_sz = cpu_sz;
        pthread_create(&tc, NULL, cpu_runner, &mc);
    }

    while (atomic_load(&ready) < expected) sched_yield();
    atomic_store(&go, 1);
    struct timespec sl = { (time_t)dur_s, (long)((dur_s - (time_t)dur_s) * 1e9) };
    nanosleep(&sl, NULL);
    atomic_store(&stop, 1);

    if (use_npu) pthread_join(tn, NULL);
    if (use_gpu) pthread_join(tg, NULL);
    if (use_cpu) pthread_join(tc, NULL);

    double npu_gb = (use_npu && mn.elapsed_s > 0) ? ((double)mn.bytes / (mn.elapsed_s * 1e9)) : 0.0;
    double gpu_gb = (use_gpu && mg.elapsed_s > 0) ? ((double)mg.bytes / (mg.elapsed_s * 1e9)) : 0.0;
    double cpu_gb = (use_cpu && mc.elapsed_s > 0) ? ((double)mc.bytes / (mc.elapsed_s * 1e9)) : 0.0;
    double agg = npu_gb + gpu_gb + cpu_gb;
    printf("  %-18s | NPU: %6.2f | GPU: %6.2f | CPU(6T): %6.2f | TOTAL: %6.2f GB/s\n",
           label, npu_gb, gpu_gb, cpu_gb, agg);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--skip-sme") == 0) {
        printf("\n=== ARM SME SKIPPED (--skip-sme) ===\n");
    } else {
        probe_arm_sme();
    }

    // 2. Allocate 3 separate 192 MB buffers (zero shared-page aliasing between masters!)
    const size_t BUF_SZ = 192ull * 1024 * 1024;
    uint8_t *dsp_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)BUF_SZ);
    uint8_t *gpu_buf = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)BUF_SZ);
    uint8_t *cpu_buf = NULL;
    posix_memalign((void **)&cpu_buf, 4096, BUF_SZ);
    if (!dsp_buf || !gpu_buf || !cpu_buf) {
        printf("Buffer alloc failed!\n");
        return 1;
    }
    for (size_t i = 0; i < BUF_SZ; i += 128) {
        *(uint32_t *)(dsp_buf + i) = 0x11000001u ^ (uint32_t)(i * 2654435761u);
        *(uint32_t *)(gpu_buf + i) = 0x22000001u ^ (uint32_t)(i * 2654435761u);
        *(uint32_t *)(cpu_buf + i) = 0x33000001u ^ (uint32_t)(i * 2654435761u);
    }

    // 3. CPU solo BW
    bench_cpu_solo(cpu_buf, BUF_SZ);

    // 4. OpenCL Adreno 840v2 solo BW + DMA-BUF zero-copy test
    ocl_t ocl;
    cl_mem gpu_mem_std = NULL, gpu_mem_dma = NULL;
    const char *dma_desc = "FAILED";
    size_t best_gws = 65536, best_lws = 256;
    if (init_ocl(&ocl) == 0) {
        cl_int err = 0;
        gpu_mem_std = ocl.CreateBuffer(ocl.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, BUF_SZ, gpu_buf, &err);
        printf("\n=== ADRENO 840v2 GPU SOLO LPDDR5X READ BANDWIDTH (%zu MB OpenCL) ===\n", BUF_SZ >> 20);
        if (err == CL_SUCCESS && gpu_mem_std) {
            size_t gws_list[] = { 16384, 32768, 65536, 131072, 262144 };
            double best_gb = 0.0;
            for (int i = 0; i < 5; i++) {
                uint32_t cs = 0;
                double gb = run_gpu_bw_once(&ocl, gpu_mem_std, BUF_SZ, 10, gws_list[i], 256, &cs);
                printf("  std CL_MEM  gws=%6zu lws=256 : %6.2f GB/s (csum=0x%08x)\n", gws_list[i], gb, cs);
                if (gb > best_gb) { best_gb = gb; best_gws = gws_list[i]; }
            }
        } else {
            printf("  std CreateBuffer err=%d\n", err);
        }

        int gfd = rpcmem_to_fd(gpu_buf);
        gpu_mem_dma = try_import_dmabuf(&ocl, gfd, gpu_buf, BUF_SZ, &dma_desc);
        if (gpu_mem_dma) {
            uint32_t cs = 0;
            double gb = run_gpu_bw_once(&ocl, gpu_mem_dma, BUF_SZ, 10, best_gws, 256, &cs);
            printf("  DMA-BUF ZC  [%s] fd=%d : %6.2f GB/s (csum=0x%08x) — ZERO-COPY OK!\n",
                   dma_desc, gfd, gb, cs);
        } else {
            printf("  DMA-BUF zero-copy import via cl_qcom_ext_host_ptr failed (fd=%d)\n", gfd);
        }
    }

    // 5. Open Hexagon v81 Unsigned PD
    struct remote_rpc_control_unsigned_module um = { CDSP_DOMAIN_ID, 1 };
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    remote_handle64 h = 0;
    int rc = npu_probe_open(npu_probe_URI CDSP_DOMAIN, &h);
    printf("\n=== FULL-SOC SHARED LPDDR5X NoC CONTENTION MATRIX (1.2s overlapped window, 3x192 MB) ===\n");
    if (rc != 0) {
        printf("  npu_probe_open failed: rc=0x%x\n", rc);
    } else {
        // Test NPU solo with mode=5 (HVX_nt_nopf) 4T and 8T, plus GPU pre-warmed 0.5s!
        cl_mem active_gpu = gpu_mem_dma ? gpu_mem_dma : gpu_mem_std;
        if (ocl.ok && active_gpu) {
            uint32_t wcs = 0;
            double wgb = run_gpu_bw_once(&ocl, active_gpu, BUF_SZ, 40, best_gws, 256, &wcs);
            printf("  GPU pre-warmed (40x192MB): %.2f GB/s (csum=0x%08x)\n", wgb, wcs);
        }
        double dur = 1.5;
        printf("  (NPU = HVX_nt_nopf 4T, GPU = Adreno 840v2 %s gws=%zu, CPU = 6T NEON [2P+4p])\n",
               gpu_mem_dma ? "DMA-BUF zero-copy" : "std CL_MEM", best_gws);
        printf("  ----------------------------------------------------------------------------\n");
        run_noc_combo("Solo NPU (4T)",     1, 0, 0, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        run_noc_combo("Solo NPU (8T)",     1, 0, 0, h, dsp_buf, BUF_SZ, 8, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        if (ocl.ok && active_gpu)
            run_noc_combo("Solo GPU",      0, 1, 0, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        run_noc_combo("Solo CPU (6T)",     0, 0, 1, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        if (ocl.ok && active_gpu)
            run_noc_combo("NPU(4T) + GPU", 1, 1, 0, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        if (ocl.ok && active_gpu)
            run_noc_combo("NPU(8T) + GPU", 1, 1, 0, h, dsp_buf, BUF_SZ, 8, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        run_noc_combo("NPU(4T) + CPU",     1, 0, 1, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        if (ocl.ok && active_gpu)
            run_noc_combo("GPU + CPU",     0, 1, 1, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        if (ocl.ok && active_gpu)
            run_noc_combo("NPU + GPU + CPU", 1, 1, 1, h, dsp_buf, BUF_SZ, 4, 5, &ocl, active_gpu, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);

        if (ocl.ok && gpu_mem_dma) {
            printf("  -- Shared single DMA-BUF fd concurrent read (same 192MB physical pages) --\n");
            run_noc_combo("SHARED NPU+GPU", 1, 1, 0, h, gpu_buf, BUF_SZ, 4, 5, &ocl, gpu_mem_dma, BUF_SZ, best_gws, best_lws, cpu_buf, BUF_SZ, dur);
        }
        npu_probe_close(h);
    }

    if (ocl.ok) {
        if (gpu_mem_dma) ocl.ReleaseMemObject(gpu_mem_dma);
        if (gpu_mem_std) ocl.ReleaseMemObject(gpu_mem_std);
        if (ocl.out_buf) ocl.ReleaseMemObject(ocl.out_buf);
        ocl.ReleaseKernel(ocl.kern);
        ocl.ReleaseProgram(ocl.prog);
        ocl.ReleaseCommandQueue(ocl.q);
        ocl.ReleaseContext(ocl.ctx);
        dlclose(ocl.lib);
    }
    rpcmem_free(dsp_buf);
    rpcmem_free(gpu_buf);
    free(cpu_buf);
    return 0;
}

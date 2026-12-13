/*
 * tier2_gpu_cl.c - Dynamic Adreno 840v2 OpenCL Tier-2 MoE backend ("Hyper Triple Offload")
 *
 * Implements optional `--tier2-mode trio` (#196):
 *   Hexagon v81 NPU (Tier-1 + dense) || Oryon CPU 6T [2..7] NEON (Tier-2 slice A)
 *                                    || Adreno 840v2 OpenCL     (Tier-2 slice B)
 *
 * Design invariants:
 *   - ZERO new DT_NEEDED: loads /vendor/lib64/libOpenCL.so dynamically via dlopen/dlsym,
 *     with clean automatic fallback to hybrid-cpu if unavailable (Termux / host-ref).
 *   - Uses #25/#62-verified SM8850 zero-copy DMA-BUF import:
 *       CL_MEM_ION_HOST_PTR_QCOM (0x40A8) + CL_MEM_HOST_IOCOHERENT_QCOM (0x40A9)
 *       (fallback WRITEBACK 0x40A5 -> UNCACHED 0x40A4 -> CL_MEM_USE_HOST_PTR).
 *   - NEVER uses convert_half4 (NG-HW 16x BW collapse to 3.69 GB/s on Adreno 840v2!).
 *     Uses exact pure-integer IEEE-754 binary16 -> binary32 decode (non-FTZ: preserves
 *     all 2,046 FP16 subnormals + scale_exp_bias) and exact int32 mid-riser dot products
 *     for all 5 Q4_LAYOUT_HVX_TILE32 formats (Q8_G64, W6_G64, W4_G64, W3_G64, W2_G64).
 *   - Single batched async submission per layer (k_gate_up -> k_fwht_quant_h -> k_down +
 *     clFlush) to amortize ~100.6 us OpenCL RTT while Oryon 6T runs CPU jobs concurrently!
 *   - Outputs per-pair weighted vectors so caller reduces in strict ascending expert_id
 *     order (preserves rollback_exact=true!).
 *   - Real-silicon caveat (#62): shared LPDDR5X peak was 70.19 GB/s (Duo) vs 68.26 GB/s
 *     (Trio) under pure bandwidth stress; default stays hybrid-cpu pending live Sybil CCC.
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <sched.h>
#endif

/* ---- Minimal self-contained OpenCL 1.2 + QCOM ION zero-copy ABI (zero <CL/cl.h> dep) ---- */
typedef int32_t   qcl_int;
typedef uint32_t  qcl_uint;
typedef uint64_t  qcl_ulong;
typedef qcl_ulong qcl_bitfield;
typedef qcl_bitfield qcl_device_type;
typedef qcl_bitfield qcl_mem_flags;
typedef qcl_bitfield qcl_command_queue_properties;
typedef qcl_uint  qcl_bool;
typedef void     *qcl_platform_id;
typedef void     *qcl_device_id;
typedef void     *qcl_context;
typedef void     *qcl_command_queue;
typedef void     *qcl_mem;
typedef void     *qcl_program;
typedef void     *qcl_kernel;
typedef void     *qcl_event;

#define QCL_SUCCESS                     0
#define QCL_FALSE                       0u
#define QCL_TRUE                        1u
#define QCL_DEVICE_TYPE_GPU             (1ULL << 2)
#define QCL_DEVICE_NAME                 0x102Bu
#define QCL_DEVICE_EXTENSIONS           0x1030u
#define QCL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR      0x1073u /* cl_khr_integer_dot_product */
#define QCL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED   (1ULL << 0) /* packed 4x8bit DP4A */
#define QCL_DEVICE_RECORDABLE_MAX_QCOM  0x41DEu /* cl_qcom_recordable_queues */
#define QCL_QUEUE_RECORDABLE_QCOM       (1ULL << 30)
#define Q4_GPU_REC_CACHE_MAX            16u     /* cached 3-kernel graphs for n_pairs=1..16 */
#define QCL_PROGRAM_BUILD_LOG           0x1183u

#define QCL_MEM_READ_WRITE              (1ULL << 0)
#define QCL_MEM_WRITE_ONLY              (1ULL << 1)
#define QCL_MEM_READ_ONLY               (1ULL << 2)
#define QCL_MEM_USE_HOST_PTR            (1ULL << 3)
#define QCL_MEM_ALLOC_HOST_PTR          (1ULL << 4)
#define QCL_MEM_EXT_HOST_PTR_QCOM       (1ULL << 29)

/* Verified SM8850 Adreno 840v2 extensions (hw-gate #25/#62) */
#define QCL_MEM_HOST_UNCACHED_QCOM      0x40A4u
#define QCL_MEM_HOST_WRITEBACK_QCOM     0x40A5u
#define QCL_MEM_ION_HOST_PTR_QCOM       0x40A8u
#define QCL_MEM_HOST_IOCOHERENT_QCOM    0x40A9u

typedef struct qcl_ext_host_ptr {
    qcl_uint allocation_type;
    qcl_uint host_cache_policy;
} qcl_ext_host_ptr_t;

typedef struct qcl_ion_host_ptr {
    qcl_ext_host_ptr_t ext_host_ptr;
    int                filedesc;
    void              *hostptr;
} qcl_ion_host_ptr_t;

typedef qcl_int (*pfn_clGetPlatformIDs)(qcl_uint, qcl_platform_id *, qcl_uint *);
typedef qcl_int (*pfn_clGetDeviceIDs)(qcl_platform_id, qcl_device_type, qcl_uint, qcl_device_id *, qcl_uint *);
typedef qcl_int (*pfn_clGetDeviceInfo)(qcl_device_id, qcl_uint, size_t, void *, size_t *);
typedef qcl_context (*pfn_clCreateContext)(const intptr_t *, qcl_uint, const qcl_device_id *,
                                           void (*)(const char *, const void *, size_t, void *),
                                           void *, qcl_int *);
typedef qcl_int (*pfn_clReleaseContext)(qcl_context);
typedef qcl_command_queue (*pfn_clCreateCommandQueue)(qcl_context, qcl_device_id,
                                                      qcl_command_queue_properties, qcl_int *);
typedef qcl_int (*pfn_clReleaseCommandQueue)(qcl_command_queue);
typedef qcl_mem (*pfn_clCreateBuffer)(qcl_context, qcl_mem_flags, size_t, void *, qcl_int *);
typedef qcl_int (*pfn_clReleaseMemObject)(qcl_mem);
typedef qcl_program (*pfn_clCreateProgramWithSource)(qcl_context, qcl_uint, const char **,
                                                     const size_t *, qcl_int *);
typedef qcl_int (*pfn_clBuildProgram)(qcl_program, qcl_uint, const qcl_device_id *,
                                      const char *, void (*)(qcl_program, void *), void *);
typedef qcl_int (*pfn_clGetProgramBuildInfo)(qcl_program, qcl_device_id, qcl_uint,
                                             size_t, void *, size_t *);
typedef qcl_int (*pfn_clReleaseProgram)(qcl_program);
typedef qcl_kernel (*pfn_clCreateKernel)(qcl_program, const char *, qcl_int *);
typedef qcl_int (*pfn_clReleaseKernel)(qcl_kernel);
typedef qcl_int (*pfn_clSetKernelArg)(qcl_kernel, qcl_uint, size_t, const void *);
typedef qcl_int (*pfn_clEnqueueWriteBuffer)(qcl_command_queue, qcl_mem, qcl_bool, size_t,
                                            size_t, const void *, qcl_uint, const qcl_event *, qcl_event *);
typedef qcl_int (*pfn_clEnqueueReadBuffer)(qcl_command_queue, qcl_mem, qcl_bool, size_t,
                                           size_t, void *, qcl_uint, const qcl_event *, qcl_event *);
typedef qcl_int (*pfn_clEnqueueNDRangeKernel)(qcl_command_queue, qcl_kernel, qcl_uint,
                                              const size_t *, const size_t *, const size_t *,
                                              qcl_uint, const qcl_event *, qcl_event *);
typedef qcl_int (*pfn_clFlush)(qcl_command_queue);
typedef qcl_int (*pfn_clFinish)(qcl_command_queue);
typedef void   *(*pfn_clGetExtensionFunctionAddressForPlatform)(qcl_platform_id, const char *);
typedef void   *qcl_recording_qcom;
typedef qcl_recording_qcom (*pfn_clNewRecordingQCOM)(qcl_command_queue, qcl_int *);
typedef qcl_int (*pfn_clEndRecordingQCOM)(qcl_recording_qcom);
typedef qcl_int (*pfn_clReleaseRecordingQCOM)(qcl_recording_qcom);
typedef qcl_int (*pfn_clEnqueueRecordingQCOM)(qcl_command_queue, qcl_recording_qcom,
                                            size_t, const void *, size_t, const void *,
                                            size_t, const void *, size_t, const void *,
                                            qcl_uint, const qcl_event *, qcl_event *);

#define Q4_GPU_MAX_CHUNKS  12u /* 12 x 512 MiB = 6.0 GiB (> 5.0 GiB verified SM8850 limit) */
#define Q4_GPU_DIM         Q4_HIDDEN_SIZE /* 2048 */
#define Q4_GPU_MAX_INTER   1024u
#define Q4_GPU_MAX_PAIRS   256u /* max (expert, active_token) pairs in one batched enqueue */

/* Packed GPU descriptor per (expert, active_token) pair (64 bytes, OpenCL struct match) */
typedef struct qcl_pair_desc {
    uint32_t chunk_idx;
    uint32_t gate_byte_off;
    uint32_t up_byte_off;
    uint32_t down_byte_off;
    uint32_t gate_qt;
    uint32_t up_qt;
    uint32_t down_qt;
    uint32_t inter_dim;
    uint32_t fwht_dn_bs;
    uint32_t eflags;
    uint32_t fwht_seed;
    uint32_t tok_idx;
    float    inv_sh;
    float    router_w;
    uint32_t x_slot; /* index into quantized x_q/x_d/x_sum scratch table */
    uint32_t pad0;
} qcl_pair_desc_t;

typedef struct qcl_chunk_reg {
    const uint8_t *host_ptr;
    size_t         size_bytes;
    int32_t        dmabuf_fd;
    qcl_mem        mem;
    bool           is_ion_zc;
} qcl_chunk_reg_t;

struct q4_tier2_gpu {
    void *dl_handle;
    pfn_clGetPlatformIDs          GetPlatformIDs;
    pfn_clGetDeviceIDs            GetDeviceIDs;
    pfn_clGetDeviceInfo           GetDeviceInfo;
    pfn_clCreateContext           CreateContext;
    pfn_clReleaseContext          ReleaseContext;
    pfn_clCreateCommandQueue      CreateCommandQueue;
    pfn_clReleaseCommandQueue     ReleaseCommandQueue;
    pfn_clCreateBuffer            CreateBuffer;
    pfn_clReleaseMemObject        ReleaseMemObject;
    pfn_clCreateProgramWithSource CreateProgramWithSource;
    pfn_clBuildProgram            BuildProgram;
    pfn_clGetProgramBuildInfo     GetProgramBuildInfo;
    pfn_clReleaseProgram          ReleaseProgram;
    pfn_clCreateKernel            CreateKernel;
    pfn_clReleaseKernel           ReleaseKernel;
    pfn_clSetKernelArg            SetKernelArg;
    pfn_clEnqueueWriteBuffer      EnqueueWriteBuffer;
    pfn_clEnqueueReadBuffer       EnqueueReadBuffer;
    pfn_clEnqueueNDRangeKernel    EnqueueNDRangeKernel;
    pfn_clFlush                   Flush;
    pfn_clFinish                  Finish;
    /* #245: optional cl_qcom_recordable_queues (0 new DT_NEEDED, clean fallback!) */
    pfn_clNewRecordingQCOM        NewRecordingQCOM;
    pfn_clEndRecordingQCOM        EndRecordingQCOM;
    pfn_clReleaseRecordingQCOM    ReleaseRecordingQCOM;
    pfn_clEnqueueRecordingQCOM    EnqueueRecordingQCOM;
    qcl_command_queue             rec_queue;
    qcl_recording_qcom            rec_cache[Q4_GPU_REC_CACHE_MAX + 1u];
    bool                          rec_enabled;
    _Atomic uint64_t              stat_rec_replays;

    qcl_device_id     dev;
    qcl_context       ctx;
    qcl_command_queue queue;
    qcl_program       prog;
    qcl_kernel        k_gate_up;
    qcl_kernel        k_fwht_quant_h;
    qcl_kernel        k_down;
    char              dev_name[128];
    uint32_t          inter_dim;

    /* Registered Tier-2 weight slabs (zero-copy ION DMA-BUF preferred) */
    qcl_chunk_reg_t   chunks[Q4_GPU_MAX_CHUNKS];
    uint32_t          n_chunks;
    qcl_mem           dummy_chunk;
    bool              zero_copy_active;

    /* Reusable scratch device buffers (tiny: ~6 MiB max total) */
    uint32_t          cap_pairs;
    uint32_t          cap_xslots;
    qcl_mem           d_pdesc;
    qcl_mem           d_xq;
    qcl_mem           d_xd;
    qcl_mem           d_xsum;
    qcl_mem           d_h;
    qcl_mem           d_hq;
    qcl_mem           d_hd;
    qcl_mem           d_hsum;
    qcl_mem           d_ypair;

    /* Host staging for current in-flight async batch */
    qcl_pair_desc_t  *h_pdesc;
    int8_t           *h_xq;
    float            *h_xd;
    int32_t          *h_xsum;
    float            *h_ypair;
    uint32_t          inflight_pairs;
    uint32_t          inflight_experts;
    uint64_t          inflight_bytes;
    uint64_t          inflight_t0_ns;
    bool              has_inflight;

    /* Telemetry */
    _Atomic uint64_t  stat_calls;
    _Atomic uint64_t  stat_experts;
    _Atomic uint64_t  stat_bytes;
    _Atomic uint64_t  stat_ns;
    _Atomic uint64_t  stat_fallbacks;
};

/* ---- OpenCL TILE32 SwiGLU kernels (ZERO convert_half4! Pure integer exact non-FTZ!
 * Supports Adreno 840v2 cl_khr_integer_dot_product DP4A, cl_qcom_reqd_sub_group_size("half"),
 * workgroup LDS activation caching, and division-free FWHT, with 2-stage CL1.2 fallback!) ---- */
static const char k_t2_opencl_src[] =
"#ifdef Q4_CL_DP4A\n"
"#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
"#endif\n"
"#ifdef Q4_CL_QCOM_SG\n"
"#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable\n"
"#define Q4_CL_SG64 __attribute__((qcom_reqd_sub_group_size(\"half\")))\n"
"#else\n"
"#define Q4_CL_SG64\n"
"#endif\n"
"\n"
"typedef struct __attribute__((packed)) {\n"
"    uint  chunk_idx;\n"
"    uint  gate_byte_off;\n"
"    uint  up_byte_off;\n"
"    uint  down_byte_off;\n"
"    uint  gate_qt;\n"
"    uint  up_qt;\n"
"    uint  down_qt;\n"
"    uint  inter_dim;\n"
"    uint  fwht_dn_bs;\n"
"    uint  eflags;\n"
"    uint  fwht_seed;\n"
"    uint  tok_idx;\n"
"    float inv_sh;\n"
"    float router_w;\n"
"    uint  x_slot;\n"
"    uint  pad0;\n"
"} PairDesc;\n"
"\n"
"inline float f16_to_f32_exact(ushort h) {\n"
"    uint sign = ((uint)(h & (ushort)0x8000u)) << 16;\n"
"    uint exp5 = ((uint)h >> 10) & 0x1Fu;\n"
"    uint man  = (uint)(h & (ushort)0x03FFu);\n"
"    if (exp5 == 0u) {\n"
"        if (man == 0u) return as_float(sign);\n"
"        float mag = (float)man * as_float(0x33800000u);\n"
"        return sign ? -mag : mag;\n"
"    }\n"
"    if (exp5 == 31u) return as_float(sign | 0x7F800000u | (man << 13));\n"
"    return as_float(sign | ((exp5 + 112u) << 23) | (man << 13));\n"
"}\n"
"\n"
"inline ushort rd_u16(__global const uchar *p) {\n"
"    return (ushort)((uint)p[0] | ((uint)p[1] << 8));\n"
"}\n"
"\n"
"inline int dot4_s8_acc(uchar4 w, char4 x, int acc) {\n"
"#ifdef Q4_CL_DP4A\n"
"    return dot_acc_sat_4x8packed_us_int(as_uint(w), as_uint(x), acc);\n"
"#else\n"
"    return acc + mad24((int)w.x, (int)x.x, mad24((int)w.y, (int)x.y,\n"
"                 mad24((int)w.z, (int)x.z, mul24((int)w.w, (int)x.w))));\n"
"#endif\n"
"}\n"
"\n"
"inline int dot4_ss_acc(char4 w, char4 x, int acc) {\n"
"#ifdef Q4_CL_DP4A\n"
"    return dot_acc_sat_4x8packed_ss_int(as_uint(w), as_uint(x), acc);\n"
"#else\n"
"    return acc + mad24((int)w.x, (int)x.x, mad24((int)w.y, (int)x.y,\n"
"                 mad24((int)w.z, (int)x.z, mul24((int)w.w, (int)x.w))));\n"
"#endif\n"
"}\n"
"\n"
"inline __global const uchar *pick_chunk(uint ci,\n"
"    __global const uchar *c0, __global const uchar *c1,\n"
"    __global const uchar *c2, __global const uchar *c3,\n"
"    __global const uchar *c4, __global const uchar *c5,\n"
"    __global const uchar *c6, __global const uchar *c7,\n"
"    __global const uchar *c8, __global const uchar *c9,\n"
"    __global const uchar *c10, __global const uchar *c11) {\n"
"    switch (ci) {\n"
"        case 0u: return c0;  case 1u: return c1;  case 2u: return c2;  case 3u: return c3;\n"
"        case 4u: return c4;  case 5u: return c5;  case 6u: return c6;  case 7u: return c7;\n"
"        case 8u: return c8;  case 9u: return c9;  case 10u: return c10; default: return c11;\n"
"    }\n"
"}\n"
"\n"
"inline char4 fnti8_4mpy_pair2(ushort2 w) {\n"
"    ushort2 x0 = w ^ (w >> (ushort2)8u);\n"
"    ushort2 a  = x0 * (ushort2)0x9E37u + (ushort2)0x7F4Au;\n"
"    ushort2 ax = a ^ (a >> (ushort2)8u);\n"
"    ushort2 b  = ax * (ushort2)0xC2B5u + (ushort2)0x517Du;\n"
"    ushort2 bx = b ^ (b >> (ushort2)8u);\n"
"    ushort2 c  = bx * (ushort2)0x85EBu + (ushort2)0x27D5u;\n"
"    ushort2 cx = c ^ (c >> (ushort2)8u);\n"
"    ushort2 d  = cx * (ushort2)0xB4C9u + (ushort2)0x369Bu;\n"
"    return rhadd(rhadd(as_char4(a), as_char4(b)), rhadd(as_char4(c), as_char4(d)));\n"
"}\n"
"\n"
"#define CL_FNT_ADV(KV, P_I, HP, HI, RR, BB, SH0, W) do { \\\n"
"    uchar _lo = (HP)[(P_I) * 32u + (RR)]; \\\n"
"    uint _s0 = (uint)(_lo & 0xFu), _s1 = (uint)(_lo >> 4); \\\n"
"    if ((KV) > 4u) { uint _hb = (uint)(HI)[(P_I) * 8u + (BB)] >> (SH0); _s0 |= (_hb & 1u) << 4; _s1 |= (_hb & 2u) << 3; } \\\n"
"    if ((KV) > 5u) { uint _hb = (uint)(HI)[(64u + (P_I)) * 8u + (BB)] >> (SH0); _s0 |= (_hb & 1u) << 5; _s1 |= (_hb & 2u) << 4; } \\\n"
"    if ((KV) > 6u) { uint _hb = (uint)(HI)[(128u + (P_I)) * 8u + (BB)] >> (SH0); _s0 |= (_hb & 1u) << 6; _s1 |= (_hb & 2u) << 5; } \\\n"
"    if ((KV) > 7u) { uint _hb = (uint)(HI)[(192u + (P_I)) * 8u + (BB)] >> (SH0); _s0 |= (_hb & 1u) << 7; _s1 |= (_hb & 2u) << 6; } \\\n"
"    (W) = ((W) << (ushort2)(KV)) | (ushort2)((ushort)_s0, (ushort)_s1); \\\n"
"} while (0)\n"
"\n"
"#define CL_FNT_HALF_K(KV, HP, XQ_B, XD_B, RR, BB, SH0, OUT_SUM) do { \\\n"
"    __global const uchar *_hi = (HP) + 2048u; \\\n"
"    const uint _pre = (16u + (KV) - 1u) / (KV); \\\n"
"    ushort2 _w = (ushort2)0u; \\\n"
"    for (uint _p = 64u - _pre; _p < 64u; _p++) { CL_FNT_ADV(KV, _p, (HP), _hi, (RR), (BB), (SH0), _w); } \\\n"
"    for (uint _seg = 0u; _seg < 2u; _seg++) { \\\n"
"        int _d0 = 0, _d1 = 0; \\\n"
"        uint _pb = _seg * 32u; \\\n"
"        for (uint _p = _pb; _p < _pb + 32u; _p += 2u) { \\\n"
"            CL_FNT_ADV(KV, _p, (HP), _hi, (RR), (BB), (SH0), _w); \\\n"
"            char4 _qa = fnti8_4mpy_pair2(_w); \\\n"
"            CL_FNT_ADV(KV, _p + 1u, (HP), _hi, (RR), (BB), (SH0), _w); \\\n"
"            char4 _qb = fnti8_4mpy_pair2(_w); \\\n"
"            char4 _x0 = as_char4((XQ_B)[(_p >> 1)]); \\\n"
"            char4 _x1 = as_char4((XQ_B)[32u + (_p >> 1)]); \\\n"
"            _d0 = dot4_ss_acc((char4)(_qa.s01, _qb.s01), _x0, _d0); \\\n"
"            _d1 = dot4_ss_acc((char4)(_qa.s23, _qb.s23), _x1, _d1); \\\n"
"        } \\\n"
"        (OUT_SUM) = fma((float)_d0, (XD_B)[_seg], fma((float)_d1, (XD_B)[2u + _seg], (OUT_SUM))); \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"inline float tile32_dot_row(uint qt, __global const uchar *base, uint K, uint row,\n"
"                            __local const uint *xq_u32, __local const float *xd,\n"
"                            __local const int *xsum) {\n"
"    const uint ng = K >> 6;\n"
"    const uint t_idx = row >> 5;\n"
"    const uint r = row & 31u;\n"
"    float acc = 0.0f;\n"
"    if (qt == QT_W4) {\n"
"        __global const uchar *tile = base + (ulong)t_idx * (ulong)(17u * K);\n"
"        __global const uchar *qr   = tile + (ulong)r * (ulong)(K >> 1);\n"
"        __global const uchar *sr   = tile + (ulong)(16u * K) + (ulong)r * (ulong)(ng * 2u);\n"
"        for (uint c = 0u; c < K; c += 256u) {\n"
"            __global const uchar *blk = qr + (c >> 1);\n"
"            uint g0 = c >> 6;\n"
"            int d0 = 0, d1 = 0, d2 = 0, d3 = 0;\n"
"            __local const uint *xm = xq_u32 + (c >> 2);\n"
"            for (uint i = 0u; i < 16u; i++) {\n"
"                uchar4 u0 = vload4(0, blk + (i << 2));\n"
"                uchar4 u1 = vload4(0, blk + (i << 2) + 64u);\n"
"                d0 = dot4_s8_acc(u0 & (uchar4)0x0Fu, as_char4(xm[i]),       d0);\n"
"                d1 = dot4_s8_acc(u1 & (uchar4)0x0Fu, as_char4(xm[i + 16u]), d1);\n"
"                d2 = dot4_s8_acc(u0 >> (uchar4)4u,   as_char4(xm[i + 32u]), d2);\n"
"                d3 = dot4_s8_acc(u1 >> (uchar4)4u,   as_char4(xm[i + 48u]), d3);\n"
"            }\n"
"            float s0 = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 0u)));\n"
"            float s1 = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 1u)));\n"
"            float s2 = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 2u)));\n"
"            float s3 = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 3u)));\n"
"            acc = fma((float)(2 * d0 - 15 * xsum[g0 + 0u]), s0 * xd[g0 + 0u], acc);\n"
"            acc = fma((float)(2 * d1 - 15 * xsum[g0 + 1u]), s1 * xd[g0 + 1u], acc);\n"
"            acc = fma((float)(2 * d2 - 15 * xsum[g0 + 2u]), s2 * xd[g0 + 2u], acc);\n"
"            acc = fma((float)(2 * d3 - 15 * xsum[g0 + 3u]), s3 * xd[g0 + 3u], acc);\n"
"        }\n"
"    } else if (qt == QT_Q8) {\n"
"        __global const uchar *tile = base + (ulong)t_idx * (ulong)(33u * K);\n"
"        __global const char  *qr   = (__global const char *)(tile + (ulong)r * (ulong)K);\n"
"        __global const uchar *sr   = tile + (ulong)(32u * K) + (ulong)r * (ulong)(ng * 2u);\n"
"        for (uint g = 0u; g < ng; g++) {\n"
"            __global const char *wg = qr + g * 64u;\n"
"            __local const uint  *xm = xq_u32 + g * 16u;\n"
"            int d = 0;\n"
"            for (uint i = 0u; i < 16u; i++) {\n"
"                d = dot4_ss_acc(vload4(0, wg + (i << 2)), as_char4(xm[i]), d);\n"
"            }\n"
"            float sw = f16_to_f32_exact(rd_u16(sr + 2u * g));\n"
"            acc = fma((float)d, sw * xd[g], acc);\n"
"        }\n"
"    } else if (qt == QT_W6) {\n"
"        __global const uchar *tile = base + (ulong)t_idx * (ulong)(25u * K);\n"
"        __global const uchar *l4   = tile + (ulong)r * (ulong)(K >> 1);\n"
"        __global const uchar *h2   = tile + (ulong)(16u * K) + (ulong)r * (ulong)(K >> 2);\n"
"        __global const uchar *sr   = tile + (ulong)(24u * K) + (ulong)r * (ulong)(ng * 2u);\n"
"        for (uint c = 0u; c < K; c += 512u) {\n"
"            __global const uchar *bh = h2 + (c >> 2);\n"
"            for (uint seg = 0u; seg < 4u; seg++) {\n"
"                __global const uchar *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);\n"
"                uchar nsh = (uchar)((seg & 1u) * 4u);\n"
"                uchar hsh = (uchar)(seg * 2u);\n"
"                uint g0 = (c >> 6) + seg * 2u;\n"
"                __local const uint *xm = xq_u32 + ((c + seg * 128u) >> 2);\n"
"                int da = 0, db = 0;\n"
"                for (uint i = 0u; i < 16u; i++) {\n"
"                    uchar4 la = (vload4(0, bl + (i << 2))       >> (uchar4)nsh) & (uchar4)0x0Fu;\n"
"                    uchar4 lb = (vload4(0, bl + (i << 2) + 64u) >> (uchar4)nsh) & (uchar4)0x0Fu;\n"
"                    uchar4 ha = (vload4(0, bh + (i << 2))       >> (uchar4)hsh) & (uchar4)0x03u;\n"
"                    uchar4 hb = (vload4(0, bh + (i << 2) + 64u) >> (uchar4)hsh) & (uchar4)0x03u;\n"
"                    da = dot4_s8_acc(la | (ha << (uchar4)4u), as_char4(xm[i]),       da);\n"
"                    db = dot4_s8_acc(lb | (hb << (uchar4)4u), as_char4(xm[i + 16u]), db);\n"
"                }\n"
"                float sa = f16_to_f32_exact(rd_u16(sr + 2u * g0));\n"
"                float sb = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 1u)));\n"
"                acc = fma((float)(2 * da - 63 * xsum[g0]),      sa * xd[g0],      acc);\n"
"                acc = fma((float)(2 * db - 63 * xsum[g0 + 1u]), sb * xd[g0 + 1u], acc);\n"
"            }\n"
"        }\n"
"    } else if (qt == QT_W3) {\n"
"        __global const uchar *tile = base + (ulong)t_idx * (ulong)(13u * K);\n"
"        __global const uchar *lor  = tile + (ulong)r * (ulong)(K >> 2);\n"
"        __global const uchar *hir  = tile + (ulong)(8u * K) + (ulong)(r >> 1) * (ulong)(K >> 2);\n"
"        uint hbase = (r & 1u) * 4u;\n"
"        __global const uchar *sr   = tile + (ulong)(12u * K) + (ulong)r * (ulong)(ng * 2u);\n"
"        for (uint c = 0u; c < K; c += 512u) {\n"
"            __global const uchar *blo = lor + (c >> 2);\n"
"            __global const uchar *bhi = hir + (c >> 2);\n"
"            for (uint seg = 0u; seg < 4u; seg++) {\n"
"                uchar lsh = (uchar)(seg * 2u);\n"
"                uchar hsh = (uchar)(hbase + seg);\n"
"                uint g0 = (c >> 6) + seg * 2u;\n"
"                __local const uint *xm = xq_u32 + ((c + seg * 128u) >> 2);\n"
"                int da = 0, db = 0;\n"
"                for (uint i = 0u; i < 16u; i++) {\n"
"                    uchar4 la = (vload4(0, blo + (i << 2))       >> (uchar4)lsh) & (uchar4)0x03u;\n"
"                    uchar4 lb = (vload4(0, blo + (i << 2) + 64u) >> (uchar4)lsh) & (uchar4)0x03u;\n"
"                    uchar4 ha = (vload4(0, bhi + (i << 2))       >> (uchar4)hsh) & (uchar4)0x01u;\n"
"                    uchar4 hb = (vload4(0, bhi + (i << 2) + 64u) >> (uchar4)hsh) & (uchar4)0x01u;\n"
"                    da = dot4_s8_acc(la | (ha << (uchar4)2u), as_char4(xm[i]),       da);\n"
"                    db = dot4_s8_acc(lb | (hb << (uchar4)2u), as_char4(xm[i + 16u]), db);\n"
"                }\n"
"                float sa = f16_to_f32_exact(rd_u16(sr + 2u * g0));\n"
"                float sb = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 1u)));\n"
"                acc = fma((float)(2 * da - 7 * xsum[g0]),      sa * xd[g0],      acc);\n"
"                acc = fma((float)(2 * db - 7 * xsum[g0 + 1u]), sb * xd[g0 + 1u], acc);\n"
"            }\n"
"        }\n"
"    } else if (qt == QT_W2) {\n"
"        __global const uchar *tile = base + (ulong)t_idx * (ulong)(9u * K);\n"
"        __global const uchar *qr   = tile + (ulong)r * (ulong)(K >> 2);\n"
"        __global const uchar *sr   = tile + (ulong)(8u * K) + (ulong)r * (ulong)(ng * 2u);\n"
"        for (uint c = 0u; c < K; c += 512u) {\n"
"            __global const uchar *blk = qr + (c >> 2);\n"
"            for (uint seg = 0u; seg < 4u; seg++) {\n"
"                uchar sh = (uchar)(seg * 2u);\n"
"                uint g0 = (c >> 6) + seg * 2u;\n"
"                __local const uint *xm = xq_u32 + ((c + seg * 128u) >> 2);\n"
"                int da = 0, db = 0;\n"
"                for (uint i = 0u; i < 16u; i++) {\n"
"                    uchar4 la = (vload4(0, blk + (i << 2))       >> (uchar4)sh) & (uchar4)0x03u;\n"
"                    uchar4 lb = (vload4(0, blk + (i << 2) + 64u) >> (uchar4)sh) & (uchar4)0x03u;\n"
"                    da = dot4_s8_acc(la, as_char4(xm[i]),       da);\n"
"                    db = dot4_s8_acc(lb, as_char4(xm[i + 16u]), db);\n"
"                }\n"
"                float sa = f16_to_f32_exact(rd_u16(sr + 2u * g0));\n"
"                float sb = f16_to_f32_exact(rd_u16(sr + 2u * (g0 + 1u)));\n"
"                acc = fma((float)(2 * da - 3 * xsum[g0]),      sa * xd[g0],      acc);\n"
"                acc = fma((float)(2 * db - 3 * xsum[g0 + 1u]), sb * xd[g0 + 1u], acc);\n"
"            }\n"
"        }\n"
"    } else if (qt >= QT_FNTI8_4 && qt <= QT_FNTI8_8) {\n"
"        /* Vectorized K-specialized TRELLIS32 FNT-i8 + LDS activations + DP4A */\n"
"        uint k = (qt - QT_FNTI8_4) + 4u;\n"
"        uint half_b = 512u * k;\n"
"        uint t512_b = 64u + 1024u * k;\n"
"        uint ncb = K >> 9;\n"
"        uint b_byte = r >> 2;\n"
"        uint b_sh0  = (r & 3u) * 2u;\n"
"        for (uint cb = 0u; cb < ncb; cb++) {\n"
"            __global const uchar *tile = base + (ulong)(t_idx * ncb + cb) * (ulong)t512_b;\n"
"            float sw = f16_to_f32_exact(rd_u16(tile + 2u * half_b + 2u * r));\n"
"            float cb_sum = 0.0f;\n"
"            for (uint h = 0u; h < 2u; h++) {\n"
"                __global const uchar *hp = tile + h * half_b;\n"
"                __local const uint   *xb = xq_u32 + (cb << 7) + h * 64u;\n"
"                __local const float  *db = xd + (cb << 3) + h * 4u;\n"
"                switch (k) {\n"
"                    case 4u: CL_FNT_HALF_K(4u, hp, xb, db, r, b_byte, b_sh0, cb_sum); break;\n"
"                    case 5u: CL_FNT_HALF_K(5u, hp, xb, db, r, b_byte, b_sh0, cb_sum); break;\n"
"                    case 6u: CL_FNT_HALF_K(6u, hp, xb, db, r, b_byte, b_sh0, cb_sum); break;\n"
"                    case 7u: CL_FNT_HALF_K(7u, hp, xb, db, r, b_byte, b_sh0, cb_sum); break;\n"
"                    default: CL_FNT_HALF_K(8u, hp, xb, db, r, b_byte, b_sh0, cb_sum); break;\n"
"                }\n"
"            }\n"
"            acc = fma(cb_sum, sw, acc);\n"
"        }\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"inline float silu_f32(float x) {\n"
"    if (x >= 0.0f) return x / (1.0f + exp(-x));\n"
"    float e = exp(x);\n"
"    return x * (e / (1.0f + e));\n"
"}\n"
"\n"
"Q4_CL_SG64\n"
"__kernel void t2_gate_up_swiglu(\n"
"    __global const uchar *c0, __global const uchar *c1, __global const uchar *c2, __global const uchar *c3,\n"
"    __global const uchar *c4, __global const uchar *c5, __global const uchar *c6, __global const uchar *c7,\n"
"    __global const uchar *c8, __global const uchar *c9, __global const uchar *c10, __global const uchar *c11,\n"
"    __global const PairDesc *pdesc,\n"
"    __global const char *xq_all, __global const float *xd_all, __global const int *xsum_all,\n"
"    __global float *h_out, uint inter_stride) {\n"
"    uint lid  = get_local_id(0);\n"
"    uint row  = get_global_id(0);\n"
"    uint pair = get_global_id(1);\n"
"    PairDesc pd = pdesc[pair];\n"
"    __local uint  lx_u32[512];\n"
"    __local float lxd[32];\n"
"    __local int   lxs[32];\n"
"    __global const uint  *xq_u = (__global const uint *)(xq_all + (ulong)pd.x_slot * 2048UL);\n"
"    __global const float *xd   = xd_all   + (ulong)pd.x_slot * 32UL;\n"
"    __global const int   *xs   = xsum_all + (ulong)pd.x_slot * 32UL;\n"
"    for (uint i = lid; i < 512u; i += 64u) lx_u32[i] = xq_u[i];\n"
"    if (lid < 32u) { lxd[lid] = xd[lid]; lxs[lid] = xs[lid]; }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (row >= pd.inter_dim) return;\n"
"    __global const uchar *ch = pick_chunk(pd.chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11);\n"
"    float g = tile32_dot_row(pd.gate_qt, ch + pd.gate_byte_off, 2048u, row, lx_u32, lxd, lxs);\n"
"    float u = tile32_dot_row(pd.up_qt,   ch + pd.up_byte_off,   2048u, row, lx_u32, lxd, lxs);\n"
"    h_out[(ulong)pair * (ulong)inter_stride + row] = silu_f32(g) * u;\n"
"}\n"
"\n"
"inline ulong splitmix64_next(ulong *st) {\n"
"    ulong z = (*st += 0x9E3779B97F4A7C15UL);\n"
"    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;\n"
"    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;\n"
"    return z ^ (z >> 31);\n"
"}\n"
"\n"
"Q4_CL_SG64\n"
"__kernel void t2_fwht_quant_h(\n"
"    __global const PairDesc *pdesc,\n"
"    __global const float *h_in,\n"
"    __global char *hq_out, __global float *hd_out, __global int *hsum_out,\n"
"    uint inter_stride) {\n"
"    uint lid  = get_local_id(0);\n"
"    uint pair = get_group_id(1);\n"
"    PairDesc pd = pdesc[pair];\n"
"    uint inter = pd.inter_dim;\n"
"    __local float sh[1024];\n"
"    __local float sgn[128];\n"
"    for (uint i = lid; i < inter; i += 64u) {\n"
"        sh[i] = h_in[(ulong)pair * (ulong)inter_stride + i];\n"
"    }\n"
"    uint bs = pd.fwht_dn_bs;\n"
"    int use_s = 0;\n"
"    if (bs == 32u || bs == 64u || bs == 128u) {\n"
"        if (pd.eflags & EF_FWHT_RS) {\n"
"            use_s = 1;\n"
"            for (uint i = lid; i < bs; i += 64u) {\n"
"                uint x = i & (i >> 1);\n"
"                sgn[i] = (popcount(x) & 1u) ? -1.0f : 1.0f;\n"
"            }\n"
"        } else if ((pd.eflags & EF_FWHT_SIGNS) && pd.fwht_seed == FWHT_SEED_CANON) {\n"
"            use_s = 1;\n"
"            for (uint i = lid; i < bs; i += 64u) {\n"
"                ulong m = (i < 64u) ? (ulong)FWHT_SIGN_LO_V : (ulong)FWHT_SIGN_HI_V;\n"
"                sgn[i] = ((m >> (i & 63u)) & 1UL) ? -1.0f : 1.0f;\n"
"            }\n"
"        } else if ((pd.eflags & EF_FWHT_SIGNS) && pd.fwht_seed != 0u) {\n"
"            use_s = 1;\n"
"            if (lid == 0u) {\n"
"                ulong st = (ulong)pd.fwht_seed;\n"
"                for (uint i = 0u; i < bs; i++) sgn[i] = (splitmix64_next(&st) & 1UL) ? -1.0f : 1.0f;\n"
"            }\n"
"        }\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (bs == 32u || bs == 64u || bs == 128u) {\n"
"        float inv_sq = (bs == 64u) ? 0.125f : ((bs == 128u) ? 0.08838834764831845f : 0.1767766952966369f);\n"
"        uint half_bs = bs >> 1;\n"
"        for (uint off = 0u; off < inter; off += bs) {\n"
"            if (use_s) {\n"
"                for (uint i = lid; i < bs; i += 64u) sh[off + i] *= sgn[i];\n"
"                barrier(CLK_LOCAL_MEM_FENCE);\n"
"            }\n"
"            for (uint h = 1u; h < bs; h <<= 1) {\n"
"                uint mask = h - 1u;\n"
"                for (uint k = lid; k < half_bs; k += 64u) {\n"
"                    uint blk_i = (k & ~mask) << 1;\n"
"                    uint j = k & mask;\n"
"                    float u = sh[off + blk_i + j];\n"
"                    float v = sh[off + blk_i + j + h];\n"
"                    sh[off + blk_i + j]     = u + v;\n"
"                    sh[off + blk_i + j + h] = u - v;\n"
"                }\n"
"                barrier(CLK_LOCAL_MEM_FENCE);\n"
"            }\n"
"            for (uint i = lid; i < bs; i += 64u) sh[off + i] *= inv_sq;\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"    }\n"
"    uint ng = inter >> 6;\n"
"    uint ng_stride = inter_stride >> 6;\n"
"    for (uint g = lid; g < ng; g += 64u) {\n"
"        uint base = g * 64u;\n"
"        float amax = 0.0f;\n"
"        for (uint i = 0u; i < 64u; i++) amax = fmax(amax, fabs(sh[base + i]));\n"
"        float d = amax / 127.0f;\n"
"        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;\n"
"        hd_out[(ulong)pair * (ulong)ng_stride + g] = d * pd.inv_sh;\n"
"        __global char *qg = hq_out + (ulong)pair * (ulong)inter_stride + base;\n"
"        int s = 0;\n"
"        for (uint i = 0u; i < 64u; i++) {\n"
"            float v = sh[base + i] * inv;\n"
"            int qi = (int)round(v);\n"
"            qi = clamp(qi, -127, 127);\n"
"            qg[i] = (char)qi;\n"
"            s += qi;\n"
"        }\n"
"        hsum_out[(ulong)pair * (ulong)ng_stride + g] = s;\n"
"    }\n"
"}\n"
"\n"
"Q4_CL_SG64\n"
"__kernel void t2_down_weighted(\n"
"    __global const uchar *c0, __global const uchar *c1, __global const uchar *c2, __global const uchar *c3,\n"
"    __global const uchar *c4, __global const uchar *c5, __global const uchar *c6, __global const uchar *c7,\n"
"    __global const uchar *c8, __global const uchar *c9, __global const uchar *c10, __global const uchar *c11,\n"
"    __global const PairDesc *pdesc,\n"
"    __global const char *hq_all, __global const float *hd_all, __global const int *hsum_all,\n"
"    __global float *y_pair, uint inter_stride) {\n"
"    uint lid  = get_local_id(0);\n"
"    uint row  = get_global_id(0);\n"
"    uint pair = get_global_id(1);\n"
"    PairDesc pd = pdesc[pair];\n"
"    uint inter = pd.inter_dim;\n"
"    uint ng = inter >> 6;\n"
"    uint ng_stride = inter_stride >> 6;\n"
"    __local uint  lhq_u32[256];\n"
"    __local float lhd[16];\n"
"    __local int   lhs[16];\n"
"    __global const uint  *hq_u = (__global const uint *)(hq_all + (ulong)pair * (ulong)inter_stride);\n"
"    __global const float *hd   = hd_all   + (ulong)pair * (ulong)ng_stride;\n"
"    __global const int   *hs   = hsum_all + (ulong)pair * (ulong)ng_stride;\n"
"    uint n_u32 = inter >> 2;\n"
"    for (uint i = lid; i < n_u32; i += 64u) lhq_u32[i] = hq_u[i];\n"
"    if (lid < ng) { lhd[lid] = hd[lid]; lhs[lid] = hs[lid]; }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (row >= 2048u) return;\n"
"    __global const uchar *ch = pick_chunk(pd.chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11);\n"
"    float y = tile32_dot_row(pd.down_qt, ch + pd.down_byte_off, inter, row, lhq_u32, lhd, lhs);\n"
"    y_pair[(ulong)pair * 2048UL + row] = y * pd.router_w;\n"
"}\n";

const char *q4_tier2_gpu_kernel_source(void) {
    return k_t2_opencl_src;
}

/* Clean-room big.LITTLE fast-core selector (prevents little-core OpenCL submission stalls):
 * selects cores with 3 * cap >= 2 * max_cap when the SoC is heterogeneous (0 if homogeneous). */
uint64_t q4_tier2_gpu_select_fast_cores_mask(const uint32_t *caps, uint32_t n_cpus) {
    if (!caps || n_cpus <= 1u) return 0ULL;
    if (n_cpus > 64u) n_cpus = 64u;
    uint32_t max_cap = 0u;
    for (uint32_t i = 0u; i < n_cpus; i++) {
        if (caps[i] > max_cap) max_cap = caps[i];
    }
    if (max_cap == 0u) return 0ULL;
    uint64_t mask = 0ULL;
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < n_cpus; i++) {
        if (3ULL * (uint64_t)caps[i] >= 2ULL * (uint64_t)max_cap) {
            mask |= (1ULL << i);
            count++;
        }
    }
    return (count > 0u && count < n_cpus) ? mask : 0ULL;
}

#ifdef __linux__
typedef struct qcl_affinity_guard {
    cpu_set_t prev;
    bool      active;
} qcl_affinity_guard_t;

static uint64_t gpu_cached_fast_cores_mask(void) {
    static _Atomic int      inited = 0;
    static _Atomic uint64_t cached = 0ULL;
    if (atomic_load_explicit(&inited, memory_order_acquire)) {
        return atomic_load_explicit(&cached, memory_order_relaxed);
    }
    const char *env = getenv("Q4_OPENCL_PIN_DRIVER_CORES");
    uint64_t mask = 0ULL;
    if (!env || atoi(env) != 0) {
        uint32_t caps[64];
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < 64u; i++) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpu_capacity", i);
            FILE *f = fopen(path, "r");
            if (!f) break;
            unsigned long v = 0ul;
            int ok = (fscanf(f, "%lu", &v) == 1 && v > 0ul);
            fclose(f);
            if (!ok) break;
            caps[n++] = (uint32_t)v;
        }
        mask = q4_tier2_gpu_select_fast_cores_mask(caps, n);
    }
    atomic_store_explicit(&cached, mask, memory_order_relaxed);
    atomic_store_explicit(&inited, 1, memory_order_release);
    return mask;
}

static void gpu_pin_fast_cores_begin(qcl_affinity_guard_t *gd) {
    gd->active = false;
    uint64_t mask = gpu_cached_fast_cores_mask();
    if (mask == 0ULL) return;
    if (sched_getaffinity(0, sizeof(gd->prev), &gd->prev) != 0) return;
    cpu_set_t target;
    CPU_ZERO(&target);
    for (int i = 0; i < 64 && i < CPU_SETSIZE; i++) {
        if (((mask >> i) & 1ULL) && CPU_ISSET(i, &gd->prev)) CPU_SET(i, &target);
    }
    if (CPU_COUNT(&target) == 0 || CPU_EQUAL(&target, &gd->prev)) return;
    if (sched_setaffinity(0, sizeof(target), &target) == 0) gd->active = true;
}

static void gpu_pin_fast_cores_end(const qcl_affinity_guard_t *gd) {
    if (gd && gd->active) (void)sched_setaffinity(0, sizeof(gd->prev), &gd->prev);
}
#else
typedef struct qcl_affinity_guard { int unused; } qcl_affinity_guard_t;
static inline void gpu_pin_fast_cores_begin(qcl_affinity_guard_t *gd) { (void)gd; }
static inline void gpu_pin_fast_cores_end(const qcl_affinity_guard_t *gd) { (void)gd; }
#endif

/* ---- Host-side tiny helpers (matching tier2_neon.c exactly) ---- */
static inline float gpu_exp2_neg_bias(int8_t bias) {
    if (bias == 0) return 1.0f;
    int32_t e = 127 - (int32_t)bias;
    if (e < 1) e = 1;
    if (e > 254) e = 254;
    uint32_t u = (uint32_t)e << 23;
    float f; memcpy(&f, &u, 4); return f;
}

static inline uint64_t gpu_splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void gpu_fwht_f32(float *x, uint32_t n_elems, uint32_t bs, uint32_t eflags, uint32_t seed) {
    if (bs != 32u && bs != 64u && bs != 128u) return;
    float signs[128];
    int use_s = 0;
    if (eflags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) {
        for (uint32_t i = 0; i < bs; i++) signs[i] = (__builtin_parity(i & (i >> 1)) != 0) ? -1.0f : 1.0f;
        use_s = 1;
    } else if ((eflags & Q4_EFLAG_FWHT_SIGNS) && seed == Q4_FWHT_SEED_CANONICAL) {
        for (uint32_t i = 0; i < bs; i++) {
            uint64_t m = (i < 64u) ? Q4_FWHT_SIGN_LO : Q4_FWHT_SIGN_HI;
            signs[i] = ((m >> (i & 63u)) & 1ULL) ? -1.0f : 1.0f;
        }
        use_s = 1;
    } else if ((eflags & Q4_EFLAG_FWHT_SIGNS) && seed != 0u) {
        uint64_t st = (uint64_t)seed;
        for (uint32_t i = 0; i < bs; i++) signs[i] = (gpu_splitmix64(&st) & 1ULL) ? -1.0f : 1.0f;
        use_s = 1;
    }
    const float inv_sq = (bs == 64u) ? 0.125f : ((bs == 128u) ? 0.08838834764831845f : 0.1767766952966369f);
    for (uint32_t off = 0; off < n_elems; off += bs) {
        float *b = x + off;
        if (use_s) for (uint32_t i = 0; i < bs; i++) b[i] *= signs[i];
        for (uint32_t h = 1u; h < bs; h <<= 1) {
            for (uint32_t i = 0; i < bs; i += (h << 1)) {
                for (uint32_t j = 0; j < h; j++) {
                    float u = b[i + j], v = b[i + j + h];
                    b[i + j] = u + v; b[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < bs; i++) b[i] *= inv_sq;
    }
}

static void gpu_quant_q8_g64(const float *x, uint32_t K, float inv_sh,
                             int8_t *q_out, float *d_out, int32_t *sum_out) {
    const uint32_t ng = K >> 6;
    for (uint32_t g = 0; g < ng; g++) {
        const float *xg = x + (size_t)g * 64u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 64u; i++) {
            float a = fabsf(xg[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        d_out[g] = d * inv_sh;
        int8_t *qg = q_out + (size_t)g * 64u;
        int32_t s = 0;
        for (uint32_t i = 0; i < 64u; i++) {
            float v = xg[i] * inv;
            int32_t qi = (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qg[i] = (int8_t)qi;
            s += qi;
        }
        sum_out[g] = s;
    }
}

static bool gpu_tile32_qt_ok(uint16_t qt, uint8_t layout, uint32_t K) {
    if (layout == Q4_LAYOUT_HVX_TRELLIS32 && q4_qtype_is_fnt_i8(qt)) {
        return (K % 512u) == 0u;
    }
    if (layout != Q4_LAYOUT_HVX_TILE32 && layout != Q4_LAYOUT_HVX_TRELLIS32) return false;
    switch (qt) {
        case Q4_QT_HVX_Q8_G64:
        case Q4_QT_HVX_W4_G64: return (K % 256u) == 0u;
        case Q4_QT_HVX_W6_G64:
        case Q4_QT_HVX_W3_G64:
        case Q4_QT_HVX_W2_G64: return (K % 512u) == 0u;
        default:               return false;
    }
}

static int find_chunk_for_ptr(const q4_tier2_gpu_t *g, const uint8_t *ptr,
                              uint32_t total_bytes, uint32_t *out_off) {
    if (!g || !ptr) return -1;
    uintptr_t p = (uintptr_t)ptr;
    for (uint32_t i = 0; i < g->n_chunks; i++) {
        uintptr_t base = (uintptr_t)g->chunks[i].host_ptr;
        if (p >= base && (size_t)(p - base) + (size_t)total_bytes <= g->chunks[i].size_bytes) {
            size_t rel = (size_t)(p - base);
            if (rel <= 0xFFFFFFFFu) {
                *out_off = (uint32_t)rel;
                return (int)i;
            }
        }
    }
    return -1;
}

bool q4_tier2_gpu_supports_desc(const q4_expert_desc_t *ed, uint32_t inter_dim) {
    if (!ed) return false;
    if (inter_dim == 0u || inter_dim > Q4_GPU_MAX_INTER || (inter_dim % 64u) != 0u) return false;
    return gpu_tile32_qt_ok(ed->gate_qtype, ed->layout_mode, Q4_GPU_DIM) &&
           gpu_tile32_qt_ok(ed->up_qtype,   ed->layout_mode, Q4_GPU_DIM) &&
           gpu_tile32_qt_ok(ed->down_qtype, ed->layout_mode, inter_dim);
}

bool q4_tier2_gpu_supports_expert(const q4_tier2_gpu_t *gpu,
                                  const q4_expert_desc_t *ed,
                                  const uint8_t *weights_ptr,
                                  uint32_t inter_dim) {
    if (!gpu || !ed || !weights_ptr || gpu->n_chunks == 0u) return false;
    if (!q4_tier2_gpu_supports_desc(ed, inter_dim)) return false;
    uint32_t off = 0u;
    return find_chunk_for_ptr(gpu, weights_ptr, ed->total_bytes, &off) >= 0;
}

uint32_t q4_tier2_gpu_pick_count(uint32_t n_eligible, uint32_t batch_k, uint32_t share_pct) {
    if (n_eligible == 0u || share_pct == 0u) return 0u;
    if (share_pct >= 100u) return n_eligible;
    /* Amortize ~100.6 us Adreno OpenCL enqueue RTT: single-expert K=1 runs faster on CPU 6T (~41 us) */
    if (batch_k <= 1u && n_eligible < 2u) return 0u;
    uint32_t g = (n_eligible * share_pct + 50u) / 100u;
    if (n_eligible >= 2u) {
        if (g == 0u) g = 1u;
        if (g >= n_eligible) g = n_eligible - 1u;
    }
    return g;
}

static void release_recordings(q4_tier2_gpu_t *g) {
    if (!g || !g->ReleaseRecordingQCOM) return;
    for (uint32_t i = 0u; i <= Q4_GPU_REC_CACHE_MAX; i++) {
        if (g->rec_cache[i]) {
            (void)g->ReleaseRecordingQCOM(g->rec_cache[i]);
            g->rec_cache[i] = NULL;
        }
    }
}

static void release_scratch(q4_tier2_gpu_t *g) {
    release_recordings(g);
    if (!g) return;
    if (g->d_pdesc) { g->ReleaseMemObject(g->d_pdesc); g->d_pdesc = NULL; }
    if (g->d_xq)    { g->ReleaseMemObject(g->d_xq);    g->d_xq    = NULL; }
    if (g->d_xd)    { g->ReleaseMemObject(g->d_xd);    g->d_xd    = NULL; }
    if (g->d_xsum)  { g->ReleaseMemObject(g->d_xsum);  g->d_xsum  = NULL; }
    if (g->d_h)     { g->ReleaseMemObject(g->d_h);     g->d_h     = NULL; }
    if (g->d_hq)    { g->ReleaseMemObject(g->d_hq);    g->d_hq    = NULL; }
    if (g->d_hd)    { g->ReleaseMemObject(g->d_hd);    g->d_hd    = NULL; }
    if (g->d_hsum)  { g->ReleaseMemObject(g->d_hsum);  g->d_hsum  = NULL; }
    if (g->d_ypair) { g->ReleaseMemObject(g->d_ypair); g->d_ypair = NULL; }
    free(g->h_pdesc); g->h_pdesc = NULL;
    free(g->h_xq);    g->h_xq    = NULL;
    free(g->h_xd);    g->h_xd    = NULL;
    free(g->h_xsum);  g->h_xsum  = NULL;
    free(g->h_ypair); g->h_ypair = NULL;
    g->cap_pairs = g->cap_xslots = 0u;
}

static int ensure_scratch(q4_tier2_gpu_t *g, uint32_t need_pairs, uint32_t need_xslots) {
    if (need_pairs <= g->cap_pairs && need_xslots <= g->cap_xslots) return 0;
    release_scratch(g);
    uint32_t cp = (need_pairs < 16u) ? 16u : need_pairs;
    uint32_t cx = (need_xslots < 8u) ? 8u : need_xslots;
    const uint32_t is = g->inter_dim;
    const uint32_t ngs = is >> 6;
    qcl_int err = QCL_SUCCESS;
    g->d_pdesc = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY,  (size_t)cp * sizeof(qcl_pair_desc_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_xq    = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY,  (size_t)cx * Q4_GPU_DIM, NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_xd    = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY,  (size_t)cx * 32u * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_xsum  = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY,  (size_t)cx * 32u * sizeof(int32_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_h     = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * is * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_hq    = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * is, NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_hd    = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * ngs * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_hsum  = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * ngs * sizeof(int32_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_ypair = g->CreateBuffer(g->ctx, QCL_MEM_WRITE_ONLY, (size_t)cp * Q4_GPU_DIM * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;

    g->h_pdesc = (qcl_pair_desc_t *)malloc((size_t)cp * sizeof(qcl_pair_desc_t));
    g->h_xq    = (int8_t *)malloc((size_t)cx * Q4_GPU_DIM);
    g->h_xd    = (float *)malloc((size_t)cx * 32u * sizeof(float));
    g->h_xsum  = (int32_t *)malloc((size_t)cx * 32u * sizeof(int32_t));
    g->h_ypair = (float *)malloc((size_t)cp * Q4_GPU_DIM * sizeof(float));
    if (!g->h_pdesc || !g->h_xq || !g->h_xd || !g->h_xsum || !g->h_ypair) goto fail;

    g->cap_pairs  = cp;
    g->cap_xslots = cx;
    return 0;
fail:
    release_scratch(g);
    return -1;
}

q4_tier2_gpu_t *q4_tier2_gpu_create_path(uint32_t inter_dim, const char *opencl_so_path, bool verbose) {
    if (inter_dim == 0u) inter_dim = Q4_EXPERT_INTER;
    if (inter_dim > Q4_GPU_MAX_INTER || (inter_dim % 64u) != 0u) return NULL;

    void *dl = NULL;
    if (opencl_so_path && opencl_so_path[0]) {
        dl = dlopen(opencl_so_path, RTLD_NOW | RTLD_LOCAL);
    } else {
        static const char *const kPaths[] = {
            "/vendor/lib64/libOpenCL.so",
            "/system/vendor/lib64/libOpenCL.so",
            "libOpenCL.so"
        };
        for (size_t i = 0; i < sizeof(kPaths) / sizeof(kPaths[0]) && !dl; i++) {
            dl = dlopen(kPaths[i], RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (!dl) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: libOpenCL.so unavailable (auto-fallback to hybrid-cpu)\n");
        return NULL;
    }

    q4_tier2_gpu_t *g = (q4_tier2_gpu_t *)calloc(1, sizeof(*g));
    if (!g) { dlclose(dl); return NULL; }
    g->dl_handle = dl;
    g->inter_dim = inter_dim;
    atomic_init(&g->stat_calls, 0ULL);
    atomic_init(&g->stat_experts, 0ULL);
    atomic_init(&g->stat_bytes, 0ULL);
    atomic_init(&g->stat_ns, 0ULL);
    atomic_init(&g->stat_fallbacks, 0ULL);

    #define LOAD_SYM(NAME) do { \
        void *_sym = dlsym(dl, "cl" #NAME); \
        if (!_sym) { q4_tier2_gpu_destroy(g); return NULL; } \
        memcpy(&g->NAME, &_sym, sizeof(_sym)); \
    } while (0)
    LOAD_SYM(GetPlatformIDs);
    LOAD_SYM(GetDeviceIDs);
    LOAD_SYM(GetDeviceInfo);
    LOAD_SYM(CreateContext);
    LOAD_SYM(ReleaseContext);
    LOAD_SYM(CreateCommandQueue);
    LOAD_SYM(ReleaseCommandQueue);
    LOAD_SYM(CreateBuffer);
    LOAD_SYM(ReleaseMemObject);
    LOAD_SYM(CreateProgramWithSource);
    LOAD_SYM(BuildProgram);
    LOAD_SYM(GetProgramBuildInfo);
    LOAD_SYM(ReleaseProgram);
    LOAD_SYM(CreateKernel);
    LOAD_SYM(ReleaseKernel);
    LOAD_SYM(SetKernelArg);
    LOAD_SYM(EnqueueWriteBuffer);
    LOAD_SYM(EnqueueReadBuffer);
    LOAD_SYM(EnqueueNDRangeKernel);
    LOAD_SYM(Flush);
    LOAD_SYM(Finish);
    #undef LOAD_SYM

    qcl_platform_id plats[4];
    qcl_uint n_plat = 0u;
    if (g->GetPlatformIDs(4u, plats, &n_plat) != QCL_SUCCESS || n_plat == 0u) {
        q4_tier2_gpu_destroy(g); return NULL;
    }
    qcl_device_id dev = NULL;
    for (qcl_uint p = 0; p < n_plat && !dev; p++) {
        qcl_uint nd = 0u;
        if (g->GetDeviceIDs(plats[p], QCL_DEVICE_TYPE_GPU, 1u, &dev, &nd) != QCL_SUCCESS || nd == 0u) {
            dev = NULL;
        }
    }
    if (!dev) {
        if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: no OpenCL GPU device found\n");
        q4_tier2_gpu_destroy(g); return NULL;
    }
    g->dev = dev;
    (void)g->GetDeviceInfo(dev, QCL_DEVICE_NAME, sizeof(g->dev_name) - 1u, g->dev_name, NULL);

    /* Probe cl_qcom_recordable_queues dynamically (#245, 0 new DT_NEEDED) */
    qcl_platform_id active_plat = plats[0];
    for (qcl_uint p = 0; p < n_plat; p++) {
        qcl_device_id td = NULL; qcl_uint nd = 0;
        if (g->GetDeviceIDs(plats[p], QCL_DEVICE_TYPE_GPU, 1u, &td, &nd) == QCL_SUCCESS && td == dev) {
            active_plat = plats[p]; break;
        }
    }
    size_t ext_sz = 0u;
    bool has_rec_ext = false;
    bool has_dp4a_ext = false;
    bool has_qcom_sg_ext = false;
    if (g->GetDeviceInfo(dev, QCL_DEVICE_EXTENSIONS, 0u, NULL, &ext_sz) == QCL_SUCCESS && ext_sz > 0u && ext_sz < 65536u) {
        char *exts = (char *)calloc(1, ext_sz + 1u);
        if (exts) {
            if (g->GetDeviceInfo(dev, QCL_DEVICE_EXTENSIONS, ext_sz, exts, NULL) == QCL_SUCCESS) {
                if (strstr(exts, "cl_qcom_recordable_queues") != NULL) {
                    qcl_uint max_rec = 0u;
                    if (g->GetDeviceInfo(dev, QCL_DEVICE_RECORDABLE_MAX_QCOM, sizeof(max_rec), &max_rec, NULL) == QCL_SUCCESS &&
                        max_rec >= 3u) {
                        has_rec_ext = true;
                    }
                }
                if (strstr(exts, "cl_khr_integer_dot_product") != NULL) {
                    qcl_bitfield dp_caps = 0ULL;
                    if (g->GetDeviceInfo(dev, QCL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR,
                                         sizeof(dp_caps), &dp_caps, NULL) == QCL_SUCCESS &&
                        (dp_caps & QCL_DEVICE_INTEGER_DOT_PRODUCT_INPUT_4x8BIT_PACKED) != 0ULL) {
                        has_dp4a_ext = true;
                    }
                }
                if (strstr(exts, "cl_qcom_reqd_sub_group_size") != NULL) {
                    has_qcom_sg_ext = true;
                }
            }
            free(exts);
        }
    }

    qcl_int err = QCL_SUCCESS;
    qcl_affinity_guard_t ctx_aff;
    gpu_pin_fast_cores_begin(&ctx_aff);
    g->ctx = g->CreateContext(NULL, 1u, &dev, NULL, NULL, &err);
    if (!g->ctx || err != QCL_SUCCESS) { gpu_pin_fast_cores_end(&ctx_aff); q4_tier2_gpu_destroy(g); return NULL; }
    g->queue = g->CreateCommandQueue(g->ctx, dev, 0ULL, &err);
    if (!g->queue || err != QCL_SUCCESS) { gpu_pin_fast_cores_end(&ctx_aff); q4_tier2_gpu_destroy(g); return NULL; }

    if (has_rec_ext) {
        pfn_clGetExtensionFunctionAddressForPlatform get_ext = NULL;
        void *sym_ext = dlsym(dl, "clGetExtensionFunctionAddressForPlatform");
        if (sym_ext) memcpy(&get_ext, &sym_ext, sizeof(get_ext));
        void *fn_new = get_ext ? get_ext(active_plat, "clNewRecordingQCOM")     : dlsym(dl, "clNewRecordingQCOM");
        void *fn_end = get_ext ? get_ext(active_plat, "clEndRecordingQCOM")     : dlsym(dl, "clEndRecordingQCOM");
        void *fn_rel = get_ext ? get_ext(active_plat, "clReleaseRecordingQCOM") : dlsym(dl, "clReleaseRecordingQCOM");
        void *fn_enq = get_ext ? get_ext(active_plat, "clEnqueueRecordingQCOM") : dlsym(dl, "clEnqueueRecordingQCOM");
        if (fn_new && fn_end && fn_rel && fn_enq) {
            memcpy(&g->NewRecordingQCOM,     &fn_new, sizeof(fn_new));
            memcpy(&g->EndRecordingQCOM,     &fn_end, sizeof(fn_end));
            memcpy(&g->ReleaseRecordingQCOM, &fn_rel, sizeof(fn_rel));
            memcpy(&g->EnqueueRecordingQCOM, &fn_enq, sizeof(fn_enq));
            qcl_int rerr = QCL_SUCCESS;
            g->rec_queue = g->CreateCommandQueue(g->ctx, dev, QCL_QUEUE_RECORDABLE_QCOM, &rerr);
            if (g->rec_queue && rerr == QCL_SUCCESS) {
                g->rec_enabled = true;
            } else if (g->rec_queue) {
                (void)g->ReleaseCommandQueue(g->rec_queue);
                g->rec_queue = NULL;
            }
        }
    }
    gpu_pin_fast_cores_end(&ctx_aff);

    const char *src_ptr = k_t2_opencl_src;
    size_t src_len = sizeof(k_t2_opencl_src) - 1u;
    g->prog = g->CreateProgramWithSource(g->ctx, 1u, &src_ptr, &src_len, &err);
    if (!g->prog || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }

    char base_defs[512];
    snprintf(base_defs, sizeof(base_defs),
             "-DQT_Q8=%uu -DQT_W6=%uu -DQT_W4=%uu -DQT_W3=%uu -DQT_W2=%uu "
             "-DQT_FNTI8_4=%uu -DQT_FNTI8_8=%uu "
             "-DEF_FWHT_SIGNS=%uu -DEF_FWHT_RS=%uu -DFWHT_SEED_CANON=%uu "
             "-DFWHT_SIGN_LO_V=0x%llxUL -DFWHT_SIGN_HI_V=0x%llxUL",
             (unsigned)Q4_QT_HVX_Q8_G64, (unsigned)Q4_QT_HVX_W6_G64,
             (unsigned)Q4_QT_HVX_W4_G64, (unsigned)Q4_QT_HVX_W3_G64,
             (unsigned)Q4_QT_HVX_W2_G64,
             (unsigned)Q4_QT_HVX_FNTI8_4_512, (unsigned)Q4_QT_HVX_FNTI8_8_512,
             (unsigned)Q4_EFLAG_FWHT_SIGNS, (unsigned)Q4_EFLAG_FWHT_RUDIN_SHAPIRO,
             (unsigned)Q4_FWHT_SEED_CANONICAL,
             (unsigned long long)Q4_FWHT_SIGN_LO,
             (unsigned long long)Q4_FWHT_SIGN_HI);

    /* 2-stage extension build fallback: (CL3.0+DP4A+SG64) -> (CL1.2+SG64) -> (CL1.2) */
    char opts[640];
    bool built_dp4a = false;
    bool built_sg64 = false;
    err = -1;
    if (has_dp4a_ext) {
        snprintf(opts, sizeof(opts), "-cl-std=CL3.0 -DQ4_CL_DP4A=1 %s %s",
                 has_qcom_sg_ext ? "-DQ4_CL_QCOM_SG=1" : "", base_defs);
        err = g->BuildProgram(g->prog, 1u, &dev, opts, NULL, NULL);
        if (err == QCL_SUCCESS) {
            built_dp4a = true;
            built_sg64 = has_qcom_sg_ext;
        }
    }
    if (err != QCL_SUCCESS && has_qcom_sg_ext) {
        if (has_dp4a_ext) {
            (void)g->ReleaseProgram(g->prog);
            g->prog = g->CreateProgramWithSource(g->ctx, 1u, &src_ptr, &src_len, &err);
            if (!g->prog || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }
        }
        snprintf(opts, sizeof(opts), "-cl-std=CL1.2 -DQ4_CL_QCOM_SG=1 %s", base_defs);
        err = g->BuildProgram(g->prog, 1u, &dev, opts, NULL, NULL);
        if (err == QCL_SUCCESS) {
            built_sg64 = true;
        }
    }
    if (err != QCL_SUCCESS) {
        if (has_dp4a_ext || has_qcom_sg_ext) {
            (void)g->ReleaseProgram(g->prog);
            g->prog = g->CreateProgramWithSource(g->ctx, 1u, &src_ptr, &src_len, &err);
            if (!g->prog || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }
        }
        snprintf(opts, sizeof(opts), "-cl-std=CL1.2 %s", base_defs);
        err = g->BuildProgram(g->prog, 1u, &dev, opts, NULL, NULL);
    }
    if (err != QCL_SUCCESS) {
        if (verbose) {
            size_t lsz = 0;
            (void)g->GetProgramBuildInfo(g->prog, dev, QCL_PROGRAM_BUILD_LOG, 0, NULL, &lsz);
            char *log = lsz ? (char *)calloc(1, lsz + 1u) : NULL;
            if (log) {
                (void)g->GetProgramBuildInfo(g->prog, dev, QCL_PROGRAM_BUILD_LOG, lsz, log, NULL);
                fprintf(stderr, "[q4-npu] tier2_gpu OpenCL build err=%d:\n%s\n", (int)err, log);
                free(log);
            }
        }
        q4_tier2_gpu_destroy(g);
        return NULL;
    }

    g->k_gate_up      = g->CreateKernel(g->prog, "t2_gate_up_swiglu", &err);
    if (!g->k_gate_up || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }
    g->k_fwht_quant_h = g->CreateKernel(g->prog, "t2_fwht_quant_h", &err);
    if (!g->k_fwht_quant_h || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }
    g->k_down         = g->CreateKernel(g->prog, "t2_down_weighted", &err);
    if (!g->k_down || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }

    g->dummy_chunk = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY, 64u, NULL, &err);
    if (!g->dummy_chunk || err != QCL_SUCCESS) { q4_tier2_gpu_destroy(g); return NULL; }

    if (verbose) {
        fprintf(stderr, "[q4-npu] tier2_gpu: initialized OpenCL device '%s' (inter=%u, recordable_q=%s, dp4a=%s, sg64=%s)\n",
                g->dev_name[0] ? g->dev_name : "unknown-gpu", g->inter_dim,
                g->rec_enabled ? "yes" : "no",
                built_dp4a ? "yes" : "no",
                built_sg64 ? "yes" : "no");
    }
    return g;
}

q4_tier2_gpu_t *q4_tier2_gpu_create(uint32_t inter_dim, bool verbose) {
    return q4_tier2_gpu_create_path(inter_dim, NULL, verbose);
}

void q4_tier2_gpu_destroy(q4_tier2_gpu_t *g) {
    if (!g) return;
    if (g->queue && g->Finish) (void)g->Finish(g->queue);
    release_scratch(g);
    for (uint32_t i = 0; i < g->n_chunks; i++) {
        if (g->chunks[i].mem && g->ReleaseMemObject) {
            (void)g->ReleaseMemObject(g->chunks[i].mem);
        }
    }
    if (g->dummy_chunk && g->ReleaseMemObject) (void)g->ReleaseMemObject(g->dummy_chunk);
    if (g->k_down && g->ReleaseKernel)         (void)g->ReleaseKernel(g->k_down);
    if (g->k_fwht_quant_h && g->ReleaseKernel) (void)g->ReleaseKernel(g->k_fwht_quant_h);
    if (g->k_gate_up && g->ReleaseKernel)      (void)g->ReleaseKernel(g->k_gate_up);
    if (g->prog && g->ReleaseProgram)          (void)g->ReleaseProgram(g->prog);
    if (g->rec_queue && g->ReleaseCommandQueue) (void)g->ReleaseCommandQueue(g->rec_queue);
    if (g->queue && g->ReleaseCommandQueue)     (void)g->ReleaseCommandQueue(g->queue);
    if (g->ctx && g->ReleaseContext)           (void)g->ReleaseContext(g->ctx);
    if (g->dl_handle)                          (void)dlclose(g->dl_handle);
    free(g);
}

uint32_t q4_tier2_gpu_register_chunks(q4_tier2_gpu_t *g,
                                      const q4_rpc_chunk_desc_t *chunks,
                                      uint32_t num_chunks,
                                      bool verbose) {
    if (!g || !chunks || num_chunks == 0u) return 0u;
    uint32_t added = 0u, ion_cnt = 0u;
    for (uint32_t i = 0; i < num_chunks && g->n_chunks < Q4_GPU_MAX_CHUNKS; i++) {
        const q4_rpc_chunk_desc_t *cd = &chunks[i];
        if (!cd->host_ptr || cd->size_bytes == 0u) continue;
        qcl_mem mem = NULL;
        bool is_ion = false;
        qcl_int err = -1;
        if (cd->dmabuf_fd >= 0) {
            /* #25/#62 verified SM8850 zero-copy ION DMA-BUF policy ladder */
            const qcl_uint policies[3] = {
                QCL_MEM_HOST_IOCOHERENT_QCOM,
                QCL_MEM_HOST_WRITEBACK_QCOM,
                QCL_MEM_HOST_UNCACHED_QCOM
            };
            for (int pi = 0; pi < 3 && !mem; pi++) {
                qcl_ion_host_ptr_t hp;
                memset(&hp, 0, sizeof(hp));
                hp.ext_host_ptr.allocation_type   = QCL_MEM_ION_HOST_PTR_QCOM;
                hp.ext_host_ptr.host_cache_policy = policies[pi];
                hp.filedesc = cd->dmabuf_fd;
                hp.hostptr  = (void *)cd->host_ptr;
                mem = g->CreateBuffer(g->ctx,
                                      QCL_MEM_READ_ONLY | QCL_MEM_USE_HOST_PTR | QCL_MEM_EXT_HOST_PTR_QCOM,
                                      cd->size_bytes, &hp, &err);
                if (mem && err == QCL_SUCCESS) { is_ion = true; break; }
                if (mem) { g->ReleaseMemObject(mem); mem = NULL; }
            }
        }
        if (!mem) {
            mem = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY | QCL_MEM_USE_HOST_PTR,
                                  cd->size_bytes, (void *)cd->host_ptr, &err);
            if (!mem || err != QCL_SUCCESS) {
                if (mem) g->ReleaseMemObject(mem);
                continue;
            }
        }
        qcl_chunk_reg_t *cr = &g->chunks[g->n_chunks++];
        cr->host_ptr   = cd->host_ptr;
        cr->size_bytes = cd->size_bytes;
        cr->dmabuf_fd  = cd->dmabuf_fd;
        cr->mem        = mem;
        cr->is_ion_zc  = is_ion;
        if (is_ion) ion_cnt++;
        added++;
    }
    if (added > 0u) release_recordings(g);
    if (ion_cnt > 0u) g->zero_copy_active = true;
    if (verbose && added > 0u) {
        fprintf(stderr, "[q4-npu] tier2_gpu: registered %u/%u Tier-2 slabs (%u ION zero-copy)\n",
                added, num_chunks, ion_cnt);
    }
    return added;
}

static int bind_chunk_args(q4_tier2_gpu_t *g, qcl_kernel k) {
    for (uint32_t c = 0; c < Q4_GPU_MAX_CHUNKS; c++) {
        qcl_mem m = (c < g->n_chunks) ? g->chunks[c].mem : g->dummy_chunk;
        if (g->SetKernelArg(k, c, sizeof(qcl_mem), &m) != QCL_SUCCESS) return -1;
    }
    return 0;
}

typedef struct xslot_key {
    uint32_t tok;
    uint32_t fwht_bs;
    uint32_t eflags;
    uint32_t seed;
    int8_t   bias;
} xslot_key_t;

int q4_tier2_gpu_submit_async(q4_tier2_gpu_t *g,
                              const float *x_in,
                              const float *weights_in,
                              uint32_t batch_k,
                              const q4_tier2_job_t *jobs,
                              uint32_t n_jobs) {
    if (!g || !x_in || !weights_in || !jobs || n_jobs == 0u || batch_k == 0u || batch_k > 32u) {
        return -1;
    }
    if (g->has_inflight) return -1;

    uint64_t t0 = q4_now_ns();
    /* 1. Count active (job, token) pairs & unique quantized x slots */
    uint32_t n_pairs = 0u;
    for (uint32_t ji = 0; ji < n_jobs; ji++) {
        const float *wr = weights_in + (size_t)jobs[ji].mb_entry_idx * batch_k;
        for (uint32_t t = 0; t < batch_k; t++) {
            if ((jobs[ji].token_mask_lo & (1u << t)) && wr[t] != 0.0f) n_pairs++;
        }
    }
    if (n_pairs == 0u) {
        g->inflight_pairs = 0u; g->inflight_experts = 0u; g->inflight_bytes = 0ULL;
        g->has_inflight = true;
        return 0;
    }
    if (n_pairs > Q4_GPU_MAX_PAIRS) {
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    if (ensure_scratch(g, n_pairs, n_pairs) != 0) {
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }

    xslot_key_t xkeys[Q4_GPU_MAX_PAIRS];
    uint32_t n_xs = 0u;
    uint32_t pi = 0u;
    uint64_t bytes = 0ULL;
    float x_rot[Q4_GPU_DIM];

    for (uint32_t ji = 0; ji < n_jobs; ji++) {
        const q4_tier2_job_t *j = &jobs[ji];
        const q4_expert_desc_t *ed = j->desc;
        uint32_t base_off = 0u;
        int ci = find_chunk_for_ptr(g, j->weights_ptr, ed->total_bytes, &base_off);
        if (ci < 0) {
            atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
            return -1;
        }
        uint32_t f_gu = (ed->flags & Q4_EFLAG_FWHT_GATE_UP) ? ed->fwht_block_size : 0u;
        uint32_t f_dn = (ed->flags & Q4_EFLAG_FWHT_DOWN)    ? ed->fwht_block_size : 0u;
        float inv_sh  = gpu_exp2_neg_bias(ed->scale_exp_bias);
        const float *wr = weights_in + (size_t)j->mb_entry_idx * batch_k;
        bool any_tok = false;
        for (uint32_t t = 0; t < batch_k; t++) {
            if (!(j->token_mask_lo & (1u << t)) || wr[t] == 0.0f) continue;
            any_tok = true;
            /* Deduplicate quantized activation row across experts sharing FWHT/bias! */
            uint32_t xslot = UINT32_MAX;
            uint32_t fm = ed->flags & (Q4_EFLAG_FWHT_SIGNS | Q4_EFLAG_FWHT_RUDIN_SHAPIRO);
            for (uint32_t xi = 0; xi < n_xs; xi++) {
                if (xkeys[xi].tok == t && xkeys[xi].fwht_bs == f_gu &&
                    xkeys[xi].eflags == fm && xkeys[xi].seed == ed->fwht_seed &&
                    xkeys[xi].bias == ed->scale_exp_bias) {
                    xslot = xi; break;
                }
            }
            if (xslot == UINT32_MAX) {
                xslot = n_xs++;
                xkeys[xslot].tok     = t;
                xkeys[xslot].fwht_bs = f_gu;
                xkeys[xslot].eflags  = fm;
                xkeys[xslot].seed    = ed->fwht_seed;
                xkeys[xslot].bias    = ed->scale_exp_bias;
                memcpy(x_rot, x_in + (size_t)t * Q4_GPU_DIM, Q4_GPU_DIM * sizeof(float));
                if (f_gu) gpu_fwht_f32(x_rot, Q4_GPU_DIM, f_gu, fm, ed->fwht_seed);
                gpu_quant_q8_g64(x_rot, Q4_GPU_DIM, inv_sh,
                                 g->h_xq   + (size_t)xslot * Q4_GPU_DIM,
                                 g->h_xd   + (size_t)xslot * 32u,
                                 g->h_xsum + (size_t)xslot * 32u);
            }
            qcl_pair_desc_t *pd = &g->h_pdesc[pi++];
            memset(pd, 0, sizeof(*pd));
            pd->chunk_idx     = (uint32_t)ci;
            pd->gate_byte_off = base_off + ed->gate_off;
            pd->up_byte_off   = base_off + ed->up_off;
            pd->down_byte_off = base_off + ed->down_off;
            pd->gate_qt       = ed->gate_qtype;
            pd->up_qt         = ed->up_qtype;
            pd->down_qt       = ed->down_qtype;
            pd->inter_dim     = g->inter_dim;
            pd->fwht_dn_bs    = f_dn;
            pd->eflags        = fm;
            pd->fwht_seed     = ed->fwht_seed;
            pd->tok_idx       = t;
            pd->inv_sh        = inv_sh;
            pd->router_w      = wr[t];
            pd->x_slot        = xslot;
        }
        if (any_tok) bytes += ed->total_bytes;
    }

    /* 2. Non-blocking upload + batched 3-stage pipeline + single clFlush() on fast CPU cores */
    qcl_affinity_guard_t sub_aff;
    gpu_pin_fast_cores_begin(&sub_aff);
    const uint32_t istr = g->inter_dim;
    if (g->EnqueueWriteBuffer(g->queue, g->d_pdesc, QCL_FALSE, 0, (size_t)pi * sizeof(qcl_pair_desc_t), g->h_pdesc, 0, NULL, NULL) != QCL_SUCCESS ||
        g->EnqueueWriteBuffer(g->queue, g->d_xq,    QCL_FALSE, 0, (size_t)n_xs * Q4_GPU_DIM, g->h_xq, 0, NULL, NULL) != QCL_SUCCESS ||
        g->EnqueueWriteBuffer(g->queue, g->d_xd,    QCL_FALSE, 0, (size_t)n_xs * 32u * sizeof(float), g->h_xd, 0, NULL, NULL) != QCL_SUCCESS ||
        g->EnqueueWriteBuffer(g->queue, g->d_xsum,  QCL_FALSE, 0, (size_t)n_xs * 32u * sizeof(int32_t), g->h_xsum, 0, NULL, NULL) != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }

    /* #245: cl_qcom_recordable_queues single-call replay of 3-kernel pipeline for pi <= 16 */
    if (g->rec_enabled && pi <= Q4_GPU_REC_CACHE_MAX) {
        qcl_recording_qcom rec = g->rec_cache[pi];
        if (!rec) {
            qcl_int rerr = QCL_SUCCESS;
            rec = g->NewRecordingQCOM(g->rec_queue, &rerr);
            if (rec && rerr == QCL_SUCCESS) {
                const size_t g1r[2] = { (size_t)istr, (size_t)pi }, l1r[2] = { 64u, 1u };
                const size_t g2r[2] = { 64u, (size_t)pi },          l2r[2] = { 64u, 1u };
                const size_t g3r[2] = { (size_t)Q4_GPU_DIM, (size_t)pi }, l3r[2] = { 64u, 1u };
                bool rok = (bind_chunk_args(g, g->k_gate_up) == 0 &&
                    g->SetKernelArg(g->k_gate_up, 12, sizeof(qcl_mem), &g->d_pdesc) == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_gate_up, 13, sizeof(qcl_mem), &g->d_xq)    == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_gate_up, 14, sizeof(qcl_mem), &g->d_xd)    == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_gate_up, 15, sizeof(qcl_mem), &g->d_xsum)  == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_gate_up, 16, sizeof(qcl_mem), &g->d_h)     == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_gate_up, 17, sizeof(uint32_t), &istr)      == QCL_SUCCESS &&
                    g->EnqueueNDRangeKernel(g->rec_queue, g->k_gate_up, 2u, NULL, g1r, l1r, 0, NULL, NULL) == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_fwht_quant_h, 0, sizeof(qcl_mem), &g->d_pdesc) == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_fwht_quant_h, 1, sizeof(qcl_mem), &g->d_h)     == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_fwht_quant_h, 2, sizeof(qcl_mem), &g->d_hq)    == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_fwht_quant_h, 3, sizeof(qcl_mem), &g->d_hd)    == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_fwht_quant_h, 4, sizeof(qcl_mem), &g->d_hsum)  == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_fwht_quant_h, 5, sizeof(uint32_t), &istr)      == QCL_SUCCESS &&
                    g->EnqueueNDRangeKernel(g->rec_queue, g->k_fwht_quant_h, 2u, NULL, g2r, l2r, 0, NULL, NULL) == QCL_SUCCESS &&
                    bind_chunk_args(g, g->k_down) == 0 &&
                    g->SetKernelArg(g->k_down, 12, sizeof(qcl_mem), &g->d_pdesc) == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_down, 13, sizeof(qcl_mem), &g->d_hq)    == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_down, 14, sizeof(qcl_mem), &g->d_hd)    == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_down, 15, sizeof(qcl_mem), &g->d_hsum)  == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_down, 16, sizeof(qcl_mem), &g->d_ypair) == QCL_SUCCESS &&
                    g->SetKernelArg(g->k_down, 17, sizeof(uint32_t), &istr)      == QCL_SUCCESS &&
                    g->EnqueueNDRangeKernel(g->rec_queue, g->k_down, 2u, NULL, g3r, l3r, 0, NULL, NULL) == QCL_SUCCESS &&
                    g->EndRecordingQCOM(rec) == QCL_SUCCESS);
                if (rok) {
                    g->rec_cache[pi] = rec;
                } else {
                    (void)g->EndRecordingQCOM(rec);
                    (void)g->ReleaseRecordingQCOM(rec);
                    rec = NULL;
                    g->rec_enabled = false;
                }
            } else {
                g->rec_enabled = false;
            }
        }
        if (rec) {
            if (g->EnqueueRecordingQCOM(g->queue, rec, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL,
                                        0u, NULL, NULL) == QCL_SUCCESS) {
                atomic_fetch_add_explicit(&g->stat_rec_replays, 1ULL, memory_order_relaxed);
                (void)g->Flush(g->queue);
                gpu_pin_fast_cores_end(&sub_aff);
                g->inflight_pairs   = pi;
                g->inflight_experts = n_jobs;
                g->inflight_bytes   = bytes;
                g->inflight_t0_ns   = t0;
                g->has_inflight     = true;
                return 0;
            }
            /* Clean driver fallback to 3-kernel path without counting a host fallback */
            g->rec_enabled = false;
            release_recordings(g);
        }
    }

    if (bind_chunk_args(g, g->k_gate_up) != 0 ||
        g->SetKernelArg(g->k_gate_up, 12, sizeof(qcl_mem), &g->d_pdesc) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_gate_up, 13, sizeof(qcl_mem), &g->d_xq)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_gate_up, 14, sizeof(qcl_mem), &g->d_xd)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_gate_up, 15, sizeof(qcl_mem), &g->d_xsum)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_gate_up, 16, sizeof(qcl_mem), &g->d_h)     != QCL_SUCCESS ||
        g->SetKernelArg(g->k_gate_up, 17, sizeof(uint32_t), &istr)      != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }
    const size_t g1[2] = { (size_t)istr, (size_t)pi };
    const size_t l1[2] = { 64u, 1u };
    if (g->EnqueueNDRangeKernel(g->queue, g->k_gate_up, 2u, NULL, g1, l1, 0, NULL, NULL) != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }

    if (g->SetKernelArg(g->k_fwht_quant_h, 0, sizeof(qcl_mem), &g->d_pdesc) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fwht_quant_h, 1, sizeof(qcl_mem), &g->d_h)     != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fwht_quant_h, 2, sizeof(qcl_mem), &g->d_hq)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fwht_quant_h, 3, sizeof(qcl_mem), &g->d_hd)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fwht_quant_h, 4, sizeof(qcl_mem), &g->d_hsum)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fwht_quant_h, 5, sizeof(uint32_t), &istr)      != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }
    const size_t g2[2] = { 64u, (size_t)pi };
    const size_t l2[2] = { 64u, 1u };
    if (g->EnqueueNDRangeKernel(g->queue, g->k_fwht_quant_h, 2u, NULL, g2, l2, 0, NULL, NULL) != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }

    if (bind_chunk_args(g, g->k_down) != 0 ||
        g->SetKernelArg(g->k_down, 12, sizeof(qcl_mem), &g->d_pdesc) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_down, 13, sizeof(qcl_mem), &g->d_hq)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_down, 14, sizeof(qcl_mem), &g->d_hd)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_down, 15, sizeof(qcl_mem), &g->d_hsum)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_down, 16, sizeof(qcl_mem), &g->d_ypair) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_down, 17, sizeof(uint32_t), &istr)      != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }
    const size_t g3[2] = { (size_t)Q4_GPU_DIM, (size_t)pi };
    const size_t l3[2] = { 64u, 1u };
    if (g->EnqueueNDRangeKernel(g->queue, g->k_down, 2u, NULL, g3, l3, 0, NULL, NULL) != QCL_SUCCESS) {
        gpu_pin_fast_cores_end(&sub_aff);
        goto fail;
    }
    (void)g->Flush(g->queue);
    gpu_pin_fast_cores_end(&sub_aff);

    g->inflight_pairs   = pi;
    g->inflight_experts = n_jobs;
    g->inflight_bytes   = bytes;
    g->inflight_t0_ns   = t0;
    g->has_inflight     = true;
    return 0;

fail:
    atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
    return -1;
}

int q4_tier2_gpu_wait_and_accum(q4_tier2_gpu_t *g, float *y_out, uint32_t batch_k) {
    if (!g || !g->has_inflight) return -1;
    g->has_inflight = false;
    uint32_t pi = g->inflight_pairs;
    if (pi == 0u) return 0;
    if (!y_out) return -1;

    if (g->EnqueueReadBuffer(g->queue, g->d_ypair, QCL_TRUE, 0,
                             (size_t)pi * Q4_GPU_DIM * sizeof(float),
                             g->h_ypair, 0, NULL, NULL) != QCL_SUCCESS) {
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    uint64_t dt = q4_now_ns() - g->inflight_t0_ns;

    /* Canonical deterministic accumulation in caller's ascending expert_id order */
    for (uint32_t p = 0; p < pi; p++) {
        uint32_t tok = g->h_pdesc[p].tok_idx;
        if (tok >= batch_k) continue;
        float *dst = y_out + (size_t)tok * Q4_GPU_DIM;
        const float *src = g->h_ypair + (size_t)p * Q4_GPU_DIM;
        for (uint32_t d = 0; d < Q4_GPU_DIM; d++) dst[d] += src[d];
    }

    atomic_fetch_add_explicit(&g->stat_calls, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_experts, g->inflight_experts, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_bytes, g->inflight_bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_ns, dt, memory_order_relaxed);
    return 0;
}

void q4_tier2_gpu_get_stats(const q4_tier2_gpu_t *g, q4_tier2_gpu_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!g) return;
    out->calls        = atomic_load_explicit(&g->stat_calls, memory_order_relaxed);
    out->experts      = atomic_load_explicit(&g->stat_experts, memory_order_relaxed);
    out->bytes        = atomic_load_explicit(&g->stat_bytes, memory_order_relaxed);
    out->time_ns      = atomic_load_explicit(&g->stat_ns, memory_order_relaxed);
    out->fallbacks    = atomic_load_explicit(&g->stat_fallbacks, memory_order_relaxed);
    out->zero_copy         = g->zero_copy_active;
    out->chunks_bound      = g->n_chunks;
    out->recordable_queues = g->rec_enabled;
    out->rec_replays       = atomic_load_explicit(&g->stat_rec_replays, memory_order_relaxed);
    snprintf(out->device_name, sizeof(out->device_name), "%s", g->dev_name);
}

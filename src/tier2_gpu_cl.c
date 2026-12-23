/*
 * SPDX-License-Identifier: Apache-2.0
 *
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
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "tier2_gpu_internal.h"
#include "../hw_quant/v4/fitq_ref.h"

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
#define QCL_QUEUE_PROFILING_ENABLE      (1ULL << 1)
#define Q4_GPU_REC_CACHE_MAX            16u     /* cached 3-kernel graphs for n_pairs=1..16 */
#define QCL_PROGRAM_BUILD_LOG           0x1183u

#define QCL_CONTEXT_PLATFORM            0x1084
#define QCL_CONTEXT_PERF_HINT_QCOM      0x40C2  /* cl_qcom_perf_hint */
#define QCL_PERF_HINT_HIGH_QCOM         0x40C3
#define QCL_CONTEXT_PRIORITY_HINT_QCOM  0x40C9  /* cl_qcom_priority_hint */
#define QCL_PRIORITY_HINT_HIGH_QCOM     0x40CA

#define QCL_PROFILING_COMMAND_QUEUED    0x1280u
#define QCL_PROFILING_COMMAND_SUBMIT    0x1281u
#define QCL_PROFILING_COMMAND_START     0x1282u
#define QCL_PROFILING_COMMAND_END       0x1283u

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
typedef qcl_int (*pfn_clGetEventProfilingInfo)(qcl_event, qcl_uint, size_t, void *, size_t *);
typedef qcl_int (*pfn_clReleaseEvent)(qcl_event);
typedef void   *(*pfn_clGetExtensionFunctionAddressForPlatform)(qcl_platform_id, const char *);
typedef void   *qcl_recording_qcom;
typedef qcl_recording_qcom (*pfn_clNewRecordingQCOM)(qcl_command_queue, qcl_int *);
typedef qcl_int (*pfn_clEndRecordingQCOM)(qcl_recording_qcom);
typedef qcl_int (*pfn_clReleaseRecordingQCOM)(qcl_recording_qcom);
typedef qcl_int (*pfn_clEnqueueRecordingQCOM)(qcl_command_queue, qcl_recording_qcom,
                                            size_t, const void *, size_t, const void *,
                                            size_t, const void *, size_t, const void *,
                                            qcl_uint, const qcl_event *, qcl_event *);

#define Q4_GPU_MAX_CHUNKS        12u /* 12 x 512 MiB = 6.0 GiB (> 5.0 GiB verified SM8850 limit) */
#define Q4_GPU_DIM               Q4_HIDDEN_SIZE /* 2048 */
#define Q4_GPU_MAX_INTER         1024u
#define Q4_GPU_MAX_PAIRS         256u  /* legacy TILE32 max (expert, token) pairs */
#define Q4_GPU_FITQ_STRIP_MAX_T  4u    /* 1..4 tokens/strip -> 1.0x LPDDR5X read & 4..16 GPR accs */
#define Q4_GPU_FITQ_MAX_STRIPS   1024u /* up to 1024 strips (handles HARMONY_GPU_MAX_STRIP=1 @ 1024 pairs!) */
#define Q4_GPU_FITQ_MAX_PAIRS    1024u /* up to 64 * 16 pairs */
#define Q4_GPU_FITQ_MAX_XSLOTS   1024u /* up to 1024 unique (tok, rot_in, in_signs) GPU Stage-0 slots */
#define Q4_GPU_FITQ_XHT_SIZE     2048u /* power-of-2 O(1) open-address xslot dedup table */
#define Q4_GPU_FITQ_EXP_CACHE_SIZE 16384u /* direct-mapped per-expert parsed metadata cache (>10,240 experts!) */

/* Wave-10B V5: naturally 4-byte aligned FITQ_TILE32 GPU descriptors (0 packed overhead, 0 144B copy!) */
typedef struct qcl_fitq_quant_x_desc {
    uint32_t tok;        /* token index [0..batch_k-1] inside d_fxin */
    uint32_t chunk_idx;  /* registered chunk holding in_signs (0 if insign_off == 0xFFFFFFFFu) */
    uint32_t insign_off; /* byte offset of 256B in_signs bitmask in chunk, or 0xFFFFFFFFu */
    uint32_t rot_in;     /* power-of-2 FWHT block size (<= 512, or <= 1 for none) */
} qcl_fitq_quant_x_desc_t;
_Static_assert(sizeof(qcl_fitq_quant_x_desc_t) == 16, "qcl_fitq_quant_x_desc_t must be 16 bytes");

typedef struct qcl_fitq_gu_task {
    uint32_t chunk_idx;
    uint32_t tiles_off;
    uint32_t srow_off;
    uint32_t outsign_off; /* 0xFFFFFFFFu if absent */
    uint32_t pair_base;
    uint32_t meta;        /* bits[1:0]=code_id, bits[3:2]=(nt-1), bit[4]=is_up, bits[15:5]=rot_out */
    float    unit;
    int32_t  c256_eff;    /* c256 for t4, (c256 - 32768) for SyAv t2/t2p5/t3 */
    uint32_t x_slot[4];
} qcl_fitq_gu_task_t;
_Static_assert(sizeof(qcl_fitq_gu_task_t) == 48, "qcl_fitq_gu_task_t must be 48 bytes");

/* Wave-10F: 80-byte naturally aligned pair metadata driving fused Stage-2 (t2 GU reduce+epilogue+SwiGLU+quant)
 * and Stage-3B (t2 Down epilogue) so Stage-1/Stage-3 t2 GEMM kernels are 100% pure-INT32 v5 clones! */
typedef struct qcl_fitq_pair_meta {
    uint32_t chunk_idx;
    uint32_t g_srow_off;
    uint32_t g_os_off;      /* 0xFFFFFFFFu if absent */
    uint32_t g_xslot;
    float    g_unit;
    int32_t  g_c256_eff;
    uint32_t u_srow_off;
    uint32_t u_os_off;      /* 0xFFFFFFFFu if absent */
    uint32_t u_xslot;
    float    u_unit;
    int32_t  u_c256_eff;
    uint32_t d_insign_off;  /* 0xFFFFFFFFu if absent */
    uint32_t d_srow_off;
    uint32_t d_os_off;      /* 0xFFFFFFFFu if absent */
    float    d_unit;
    int32_t  d_c256_eff;
    float    router_w;
    uint32_t rot_packed0;   /* bits[15:0]=g_rot_out, bits[31:16]=u_rot_out */
    uint32_t rot_packed1;   /* bits[15:0]=d_rot_in,  bits[31:16]=d_rot_out */
    uint32_t flags;         /* bit0=g_is_t2, bit1=u_is_t2, bit2=d_is_t2 */
} qcl_fitq_pair_meta_t;
_Static_assert(sizeof(qcl_fitq_pair_meta_t) == 80, "qcl_fitq_pair_meta_t must be 80 bytes");

typedef struct qcl_fitq_down_task {
    uint32_t chunk_idx;
    uint32_t tiles_off;
    uint32_t srow_off;
    uint32_t outsign_off; /* 0xFFFFFFFFu if absent */
    uint32_t pair_base;
    uint32_t meta;        /* bits[1:0]=code_id, bits[3:2]=(nt-1), bits[15:4]=rot_out */
    float    unit;
    int32_t  c256_eff;
    float    router_w[4];
} qcl_fitq_down_task_t;
_Static_assert(sizeof(qcl_fitq_down_task_t) == 48, "qcl_fitq_down_task_t must be 48 bytes");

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

typedef struct fxslot_key {
    uint32_t tok;
    uint16_t rot_in;
    uint8_t  has_signs;
    uint64_t sign_lo;
    uint64_t sign_hi;
} fxslot_key_t;

/* Wave-10E: Eviction-safe direct-mapped per-expert FITQ32 metadata cache entry
 * Keyed by (ed, weights_ptr): eliminates 100% of cold 512 MiB DMA-BUF slab reads in prep! */
typedef struct qcl_fitq_exp_cache_entry {
    const q4_expert_desc_t *ed;
    const uint8_t          *weights_ptr;
    uint64_t                g_sh_lo, g_sh_hi;
    uint64_t                u_sh_lo, u_sh_hi;
    uint32_t                chunk_idx;
    uint32_t                g_tiles_off, g_srow_off, g_ins_off, g_os_off;
    uint32_t                u_tiles_off, u_srow_off, u_ins_off, u_os_off;
    uint32_t                d_tiles_off, d_srow_off, d_ins_off, d_os_off;
    float                   g_unit, u_unit, d_unit;
    int32_t                 g_c256_eff, u_c256_eff, d_c256_eff;
    uint16_t                g_rot_in, g_rot_out;
    uint16_t                u_rot_in, u_rot_out;
    uint16_t                d_rot_in, d_rot_out;
    uint8_t                 g_code_id, u_code_id, d_code_id;
    uint8_t                 flags; /* bit0: g_has_ins, bit1: u_has_ins, bit2: gu_same_x */
} qcl_fitq_exp_cache_entry_t;

typedef struct qcl_chunk_reg {
    const uint8_t *host_ptr;
    size_t         size_bytes;
    int32_t        dmabuf_fd;
    qcl_mem        mem;
    bool           is_ion_zc;
    uint8_t        cache_pol; /* 0=hostptr, 1=iocoh, 2=wb, 3=uc */
} qcl_chunk_reg_t;

typedef struct q4_tier2_gpu_cl {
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
    /* Wave-10E: optional OpenCL event profiler (loaded only when HARMONY_GPU_PROF=1) */
    pfn_clGetEventProfilingInfo   GetEventProfilingInfo;
    pfn_clReleaseEvent            ReleaseEvent;
    bool                          perf_hint_high;
    bool                          prio_hint_high;
    bool                          prof_enabled;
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
    /* Wave-10F V5: pure-INT32 K_SPLIT=4 GU & pure-INT32 Down (nt=1,2,3,4) + fused epilogues! */
    qcl_program       prog_fitq;
    qcl_kernel        k_fitq_quant_x;
    qcl_kernel        k_fitq_gu_t2[4];     /* nt = 1, 2, 3, 4 (K_SPLIT=4 pure-INT32 v5 clones!) */
    qcl_kernel        k_fitq_gu_gen;
    qcl_kernel        k_fitq_swiglu_quant; /* Stage-2 + fused t2 GU reduce/epilogue */
    qcl_kernel        k_fitq_down_t2[4];   /* nt = 1, 2, 3, 4 (pure-INT32 v5 clones!) */
    qcl_kernel        k_fitq_down_gen;
    qcl_kernel        k_fitq_down_epilogue;/* Stage-3B fused t2 Down epilogue */
    qcl_kernel        k_fitq_reduce_y;
    bool              fitq_ready;
    bool              fitq_dp4a;
    bool              fitq_sg;
    uint32_t          max_strip;           /* HARMONY_GPU_MAX_STRIP (1..4, default 4) */
    char              dev_name[128];
    uint32_t          inter_dim;

    /* Registered Tier-2 weight slabs (zero-copy ION DMA-BUF preferred) */
    qcl_chunk_reg_t   chunks[Q4_GPU_MAX_CHUNKS];
    uint32_t          n_chunks;
    qcl_mem           dummy_chunk;
    bool              zero_copy_active;
    bool              iocoherent_active;
    char              slab_policy[16];

    /* Reusable scratch device buffers (legacy TILE32: tiny ~6 MiB max total) */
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

    /* Wave-10D V5: lazy reusable scratch device buffers for FITQ_TILE32 prefill
     * (all 5 tiny metadata arrays packed into 1 contiguous 64B-aligned d_fmeta upload!) */
    uint32_t          cap_fstrips;
    uint32_t          cap_fpairs;
    uint32_t          cap_fxslots;
    size_t            cap_fmeta;
    bool              fitq_args_bound;
    qcl_mem           d_fxin;       /* [Q4_MAX_BATCH_K * 2048] FP32 input activations */
    qcl_mem           d_fmeta;      /* single packed [qdesc | gu_tasks | pmeta | dn_tasks | tok_csr] */
    qcl_mem           d_fxq;        /* [cap_fxslots * 2048] int8 (GPU-only, 0 host upload!) */
    qcl_mem           d_fxsc;       /* [cap_fxslots] float (GPU-only) */
    qcl_mem           d_fxsum;      /* [cap_fxslots] int32 (GPU-only) */
    qcl_mem           d_fgu;        /* [cap_fpairs * 1024] float (used by !is_t2 gen path) */
    qcl_mem           d_fgu_part;   /* [cap_fpairs * 2 * 4 * 512] int32 (K_SPLIT=4 pure-INT32 partials!) */
    qcl_mem           d_fhq;        /* [cap_fpairs * 512] int8 */
    qcl_mem           d_fhsc;       /* [cap_fpairs] float */
    qcl_mem           d_fhsum;      /* [cap_fpairs] int32 */
    qcl_mem           d_fdown_i32;  /* [cap_fpairs * 2048] int32 (pure-INT32 Down accumulators!) */
    qcl_mem           d_fypair;     /* [cap_fpairs * 2048] float (GPU-only, 0 readback!) */
    qcl_mem           d_fyout;      /* [Q4_MAX_BATCH_K * 2048] float reduced output */

    /* Host staging for current in-flight async batch */
    qcl_pair_desc_t         *h_pdesc;
    int8_t                  *h_xq;
    float                   *h_xd;
    int32_t                 *h_xsum;
    float                   *h_ypair;
    uint8_t                 *h_fmeta;     /* single contiguous 64B-aligned packed metadata upload */
    qcl_fitq_gu_task_t      *h_fgu_raw;
    uint8_t                 *h_fgu_bkt;
    qcl_fitq_pair_meta_t    *h_fpmeta;
    qcl_fitq_down_task_t    *h_fdn_raw;
    uint8_t                 *h_fdn_bkt;
    int32_t                    *h_fxht;
    fxslot_key_t               *h_fxkeys;
    qcl_fitq_exp_cache_entry_t *h_fexp_cache;
    float                      *h_fyout;
    uint16_t                   *h_fitq_pair_tok;
    qcl_event                   inflight_ev[Q4_GPU_PROF_STAGES];
    uint32_t                    inflight_pairs;
    uint32_t                 inflight_experts;
    uint32_t                 inflight_batch_k;
    uint32_t                 inflight_xslots;
    uint32_t                 inflight_gu_total;
    uint32_t                 inflight_gu_t2;
    uint64_t                 inflight_bytes;
    uint64_t                 inflight_t0_ns;
    uint64_t                 inflight_t_prep_ns;
    bool                     inflight_is_fitq;
    bool                     has_inflight;

    /* Telemetry */
    _Atomic uint64_t  stat_calls;
    _Atomic uint64_t  stat_experts;
    _Atomic uint64_t  stat_bytes;
    _Atomic uint64_t  stat_ns;
    _Atomic uint64_t  stat_prep_ns;
    _Atomic uint64_t  stat_gpu_ns;
    _Atomic uint64_t  stat_rb_ns;
    _Atomic uint64_t  stat_xslots_total;
    _Atomic uint64_t  stat_gu_tasks_total;
    _Atomic uint64_t  stat_gu_t2_tasks;
    _Atomic uint64_t  stat_exp_cache_hits;
    _Atomic uint64_t  stat_exp_cache_misses;
    _Atomic uint64_t  stat_prof_ns[Q4_GPU_PROF_STAGES];
    _Atomic uint64_t  stat_prof_submit_ns;
    _Atomic uint64_t  stat_prof_gap_ns;
    _Atomic uint64_t  stat_fallbacks;
} q4_tier2_gpu_cl_t;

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
"        (OUT_SUM) = mad((float)_d0, (XD_B)[_seg], mad((float)_d1, (XD_B)[2u + _seg], (OUT_SUM))); \\\n"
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
"            acc = mad((float)(2 * d0 - 15 * xsum[g0 + 0u]), s0 * xd[g0 + 0u], acc);\n"
"            acc = mad((float)(2 * d1 - 15 * xsum[g0 + 1u]), s1 * xd[g0 + 1u], acc);\n"
"            acc = mad((float)(2 * d2 - 15 * xsum[g0 + 2u]), s2 * xd[g0 + 2u], acc);\n"
"            acc = mad((float)(2 * d3 - 15 * xsum[g0 + 3u]), s3 * xd[g0 + 3u], acc);\n"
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
"            acc = mad((float)d, sw * xd[g], acc);\n"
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
"                acc = mad((float)(2 * da - 63 * xsum[g0]),      sa * xd[g0],      acc);\n"
"                acc = mad((float)(2 * db - 63 * xsum[g0 + 1u]), sb * xd[g0 + 1u], acc);\n"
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
"                acc = mad((float)(2 * da - 7 * xsum[g0]),      sa * xd[g0],      acc);\n"
"                acc = mad((float)(2 * db - 7 * xsum[g0 + 1u]), sb * xd[g0 + 1u], acc);\n"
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
"                acc = mad((float)(2 * da - 3 * xsum[g0]),      sa * xd[g0],      acc);\n"
"                acc = mad((float)(2 * db - 3 * xsum[g0 + 1u]), sb * xd[g0 + 1u], acc);\n"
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
"            acc = mad(cb_sum, sw, acc);\n"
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

/* ---- Wave-10B V5: Ultra-Lean FITQ_TILE32 (t2-fast + gen + Stage-0/4) OpenCL DP4A Kernels ----
 * Eliminates Adreno 840v2 GPR spilling & CPU prep/readback stalls:
 *   - Stage-0 t2_fitq_quant_x: GPU in_signs -> division-free FWHT(rot_in) -> RNE int8 + xsc/xsum.
 *   - Stage-1 t2_fitq_gu_t2_nt2 / _nt4: t2-ONLY (code_id=0, rot_out<=1), 2 KiB LDS (lw[512]),
 *     0 struct copy, epilogue loaded AFTER kt loop, coalesced vstore4 (~32/48 GPRs!).
 *   - Stage-1 t2_fitq_gu_gen: fallback for t2p5/t3/t4 or rot_out>1, reusing lw[0..511] as ly (3 KiB).
 *   - Stage-2 t2_fitq_swiglu_quant: SiLU(gate)*up -> in_signs -> division-free FWHT -> RNE int8.
 *   - Stage-3 t2_fitq_down_t2_nt2 / _nt4: t2-ONLY, 2 KiB LDS reusing lw[512] via as_uint/as_float!
 *   - Stage-3 t2_fitq_down_gen: fallback for t2p5/t3/t4, reusing lw[0..511] as ly (3 KiB).
 *   - Stage-4 t2_fitq_reduce_y: deterministic ascending-expert CSR reduction -> d_fyout (<= 512 KiB). */
static const char k_t2_fitq_opencl_src[] =
"#ifdef Q4_CL_DP4A\n"
"#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
"#endif\n"
"#ifdef Q4_CL_QCOM_SG\n"
"#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable\n"
"#define Q4_FQ_SG __attribute__((qcom_reqd_sub_group_size(\"half\")))\n"
"#else\n"
"#define Q4_FQ_SG\n"
"#endif\n"
"\n"
"typedef struct {\n"
"    uint tok;\n"
"    uint chunk_idx;\n"
"    uint insign_off;\n"
"    uint rot_in;\n"
"} FitqQuantXDesc;\n"
"\n"
"typedef struct {\n"
"    uint  chunk_idx;\n"
"    uint  tiles_off;\n"
"    uint  srow_off;\n"
"    uint  outsign_off;\n"
"    uint  pair_base;\n"
"    uint  meta;\n"
"    float unit;\n"
"    int   c256_eff;\n"
"    uint  x_slot[4];\n"
"} FitqGuTask;\n"
"\n"
"typedef struct {\n"
"    uint  chunk_idx;\n"
"    uint  g_srow_off;\n"
"    uint  g_os_off;\n"
"    uint  g_xslot;\n"
"    float g_unit;\n"
"    int   g_c256_eff;\n"
"    uint  u_srow_off;\n"
"    uint  u_os_off;\n"
"    uint  u_xslot;\n"
"    float u_unit;\n"
"    int   u_c256_eff;\n"
"    uint  d_insign_off;\n"
"    uint  d_srow_off;\n"
"    uint  d_os_off;\n"
"    float d_unit;\n"
"    int   d_c256_eff;\n"
"    float router_w;\n"
"    uint  rot_packed0;\n"
"    uint  rot_packed1;\n"
"    uint  flags;\n"
"} FitqPairMeta;\n"
"\n"
"typedef struct {\n"
"    uint  chunk_idx;\n"
"    uint  tiles_off;\n"
"    uint  srow_off;\n"
"    uint  outsign_off;\n"
"    uint  pair_base;\n"
"    uint  meta;\n"
"    float unit;\n"
"    int   c256_eff;\n"
"    float router_w[4];\n"
"} FitqDownTask;\n"
"\n"
"inline float fq_f16_to_f32_exact(ushort h) {\n"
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
"inline float fq_silu(float x) {\n"
"    if (x >= 0.0f) return x / (1.0f + exp(-x));\n"
"    float e = exp(x);\n"
"    return x * (e / (1.0f + e));\n"
"}\n"
"\n"
"inline int fq_dot4_ss(uint w_u32, uint a_u32, int acc) {\n"
"#ifdef Q4_CL_DP4A\n"
"    return dot_acc_sat_4x8packed_ss_int(w_u32, a_u32, acc);\n"
"#else\n"
"    char4 w = as_char4(w_u32);\n"
"    char4 a = as_char4(a_u32);\n"
"    return acc + mad24((int)w.x, (int)a.x, mad24((int)w.y, (int)a.y,\n"
"                 mad24((int)w.z, (int)a.z, mul24((int)w.w, (int)a.w))));\n"
"#endif\n"
"}\n"
"\n"
"inline uint fq_syav_s8(uint x, uint k) {\n"
"    uint r1 = x * k;\n"
"    uint y  = r1 & 0x87878787u;\n"
"    return (r1 + y + (y << 4)) ^ 0x80808080u;\n"
"}\n"
"\n"
"inline uint fq_t4_s8(uint x, uint k0, uint k1, uint fw_shift) {\n"
"    uint A = x * k0;\n"
"    uint B = x * k1;\n"
"    uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);\n"
"    return c + ((fw_shift & 0x03030303u) << 2);\n"
"}\n"
"\n"
"inline __global const uchar *fq_pick_chunk(uint ci,\n"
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
"#define FQ_WIN32(W0, W1, BO) (((W0) << (BO)) | ((W1) >> (32u - (BO))))\n"
"\n"
"/* Division-free in-LDS FWHT for float[] of length N_ELEMS (512 or 2048), block BLK_SZ <= 512 */\n"
"#define FQ_LDS_FWHT_F32(ARR, N_ELEMS, BLK_SZ, TID) do { \\\n"
"    if ((BLK_SZ) > 1u && (BLK_SZ) <= 512u) { \\\n"
"        const uint _hb       = (BLK_SZ) >> 1; \\\n"
"        const uint _hb_mask  = _hb - 1u; \\\n"
"        const uint _hb_shift = 31u - clz(_hb); \\\n"
"        const uint _blk_sh   = _hb_shift + 1u; \\\n"
"        const uint _npairs   = (N_ELEMS) >> 1; \\\n"
"        const float _inv = ((BLK_SZ) == 512u) ? 0.04419417382415922f : \\\n"
"                           (((BLK_SZ) == 128u) ? 0.08838834764831845f : (1.0f / sqrt((float)(BLK_SZ)))); \\\n"
"        for (uint _h = 1u; _h < (BLK_SZ); _h <<= 1) { \\\n"
"            const uint _hm = _h - 1u; \\\n"
"            for (uint _p = (TID); _p < _npairs; _p += 128u) { \\\n"
"                const uint _blk = _p >> _hb_shift; \\\n"
"                const uint _k   = _p & _hb_mask; \\\n"
"                const uint _bi  = (_blk << _blk_sh) + ((_k & ~_hm) << 1) + (_k & _hm); \\\n"
"                float _u = (ARR)[_bi]; float _v = (ARR)[_bi + _h]; \\\n"
"                (ARR)[_bi] = _u + _v; (ARR)[_bi + _h] = _u - _v; \\\n"
"            } \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        } \\\n"
"        for (uint _i = (TID); _i < (N_ELEMS); _i += 128u) (ARR)[_i] *= _inv; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"/* Division-free in-LDS FWHT reusing __local uint lw[512] via zero-cost as_float/as_uint (2 KiB LDS!) */\n"
"#define FQ_LDS_FWHT512_U32(UARR, BLK_SZ, TID) do { \\\n"
"    if ((BLK_SZ) > 1u && (BLK_SZ) <= 512u) { \\\n"
"        const uint _hb       = (BLK_SZ) >> 1; \\\n"
"        const uint _hb_mask  = _hb - 1u; \\\n"
"        const uint _hb_shift = 31u - clz(_hb); \\\n"
"        const uint _blk_sh   = _hb_shift + 1u; \\\n"
"        const float _inv = ((BLK_SZ) == 512u) ? 0.04419417382415922f : \\\n"
"                           (((BLK_SZ) == 128u) ? 0.08838834764831845f : (1.0f / sqrt((float)(BLK_SZ)))); \\\n"
"        for (uint _h = 1u; _h < (BLK_SZ); _h <<= 1) { \\\n"
"            const uint _hm = _h - 1u; \\\n"
"            for (uint _p = (TID); _p < 256u; _p += 128u) { \\\n"
"                const uint _blk = _p >> _hb_shift; \\\n"
"                const uint _k   = _p & _hb_mask; \\\n"
"                const uint _bi  = (_blk << _blk_sh) + ((_k & ~_hm) << 1) + (_k & _hm); \\\n"
"                float _u = as_float((UARR)[_bi]); float _v = as_float((UARR)[_bi + _h]); \\\n"
"                (UARR)[_bi] = as_uint(_u + _v); (UARR)[_bi + _h] = as_uint(_u - _v); \\\n"
"            } \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        } \\\n"
"        for (uint _i = (TID); _i < 512u; _i += 128u) (UARR)[_i] = as_uint(as_float((UARR)[_i]) * _inv); \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"/* Stage-0: global = {128, n_xs}, local = {128, 1}: x_in -> in_signs -> FWHT -> RNE int8 + xsc + xsum */\n"
"Q4_FQ_SG __kernel void t2_fitq_quant_x(\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1,\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3,\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5,\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7,\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9,\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11,\n"
"    __global const uchar * restrict meta_buf,\n"
"    __global const float * restrict x_in,\n"
"    __global char        * restrict xq_out,\n"
"    __global float       * restrict xsc_out,\n"
"    __global int         * restrict xsum_out,\n"
"    const uint qdesc_byte_off)\n"
"{\n"
"    const uint tid = get_local_id(0);\n"
"    const uint xs  = get_group_id(1);\n"
"    __global const FitqQuantXDesc *qdesc = (__global const FitqQuantXDesc *)(meta_buf + qdesc_byte_off);\n"
"    const uint tok     = qdesc[xs].tok;\n"
"    const uint ci      = qdesc[xs].chunk_idx;\n"
"    const uint ins_off = qdesc[xs].insign_off;\n"
"    const uint rot_in  = qdesc[xs].rot_in;\n"
"    const uint has_is  = (ins_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"    __global const uchar *ch = has_is ? fq_pick_chunk(ci, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11) : c0;\n"
"    __global const uchar *ins_p = has_is ? (ch + ins_off) : c0;\n"
"    __global const float *xp = x_in + (ulong)tok * 2048UL;\n"
"    __local float sx[2048u];\n"
"    __local float lmax[128u];\n"
"    __local int   lsum[128u];\n"
"    for (uint i = tid; i < 2048u; i += 128u) {\n"
"        float v = xp[i];\n"
"        if (has_is && ((ins_p[i >> 3] >> (i & 7u)) & 1u)) v = -v;\n"
"        sx[i] = v;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    FQ_LDS_FWHT_F32(sx, 2048u, rot_in, tid);\n"
"    float mx = 0.0f;\n"
"    for (uint i = tid; i < 2048u; i += 128u) mx = fmax(mx, fabs(sx[i]));\n"
"    lmax[tid] = mx;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 64u; s > 0u; s >>= 1) {\n"
"        if (tid < s) lmax[tid] = fmax(lmax[tid], lmax[tid + s]);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    const float amax = lmax[0];\n"
"    const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;\n"
"    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n"
"    __global char *xq_p = xq_out + (ulong)xs * 2048UL;\n"
"    int my_sum = 0;\n"
"    for (uint i = tid; i < 2048u; i += 128u) {\n"
"        int qi = (amax > 0.0f) ? clamp((int)rint(clamp(sx[i] * inv, -127.0f, 127.0f)), -127, 127) : 0;\n"
"        xq_p[i] = (char)qi;\n"
"        my_sum += qi;\n"
"    }\n"
"    lsum[tid] = my_sum;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 64u; s > 0u; s >>= 1) {\n"
"        if (tid < s) lsum[tid] += lsum[tid + s];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (tid == 0u) {\n"
"        xsc_out[xs]  = sc;\n"
"        xsum_out[xs] = lsum[0];\n"
"    }\n"
"}\n"
"\n"
"/* Stage-1a..d: Wave-10F pure-INT32 K_SPLIT=4 t2 Gate/Up (v5_fitq_t2_tile32 clones: 0 epilogue, 0 spills, 4x CUs!)\n"
" * 3D grid: gsz = {n_tasks*32, 4, 4}, lsz = {32, 4, 1}; ks = get_group_id(2) in 0..3 -> kt = ks*32 .. ks*32+31.\n"
" * Stores 100% coalesced swizzled [512] int32 partials into gu_part[((pair*2 + is_up)*4 + ks)*512 + r*32 + lid]. */\n"
"#define DEFINE_FQ_GU_T2(NT) \\\n"
"Q4_FQ_SG __kernel void t2_fitq_gu_t2_nt##NT( \\\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1, \\\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3, \\\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5, \\\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7, \\\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9, \\\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11, \\\n"
"    __global const uchar * restrict meta_buf, \\\n"
"    __global const uint  * restrict xq_u32, \\\n"
"    __global int         * restrict gu_part, \\\n"
"    const uint task_byte_off) \\\n"
"{ \\\n"
"    const uint lid = get_local_id(0); \\\n"
"    const uint ty  = get_local_id(1); \\\n"
"    const uint r0  = ty * 4u; \\\n"
"    const uint ks  = get_group_id(2); \\\n"
"    const uint kt0 = ks * 32u; \\\n"
"    __global const FitqGuTask *t = ((__global const FitqGuTask *)(meta_buf + task_byte_off)) + get_group_id(0); \\\n"
"    __global const uchar *ch = fq_pick_chunk(t->chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11); \\\n"
"    __global const uint *tiles_p = (__global const uint *)(ch + t->tiles_off) + (ulong)kt0 * 512UL; \\\n"
"    const uint pair_base = t->pair_base; \\\n"
"    const uint is_up     = (t->meta >> 4) & 1u; \\\n"
"    uint xoff[NT]; \\\n"
"    _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { xoff[m] = t->x_slot[m] * 512u + kt0 * 4u; } \\\n"
"    __local uint lw[512u]; \\\n"
"    int acc0[NT], acc1[NT], acc2[NT], acc3[NT]; \\\n"
"    _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { acc0[m] = 0; acc1[m] = 0; acc2[m] = 0; acc3[m] = 0; } \\\n"
"    for (uint kt = 0u; kt < 32u; kt++) { \\\n"
"        const uint kb = kt * 512u; \\\n"
"        lw[(r0 + 0u) * 32u + lid] = tiles_p[kb + (r0 + 0u) * 32u + lid]; \\\n"
"        lw[(r0 + 1u) * 32u + lid] = tiles_p[kb + (r0 + 1u) * 32u + lid]; \\\n"
"        lw[(r0 + 2u) * 32u + lid] = tiles_p[kb + (r0 + 2u) * 32u + lid]; \\\n"
"        lw[(r0 + 3u) * 32u + lid] = tiles_p[kb + (r0 + 3u) * 32u + lid]; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        uint a0[NT], a1[NT], a2[NT], a3[NT]; \\\n"
"        const uint koff = kt * 4u; \\\n"
"        _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"            const uint mb = xoff[m] + koff; \\\n"
"            a0[m] = xq_u32[mb + 0u]; a1[m] = xq_u32[mb + 1u]; \\\n"
"            a2[m] = xq_u32[mb + 2u]; a3[m] = xq_u32[mb + 3u]; \\\n"
"        } \\\n"
"        uint wp = lw[((r0 + 15u) & 15u) * 32u + lid]; \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 0u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc0[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc0[m] = s; \\\n"
"            } \\\n"
"            wp = wc; \\\n"
"        } \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 1u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc1[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc1[m] = s; \\\n"
"            } \\\n"
"            wp = wc; \\\n"
"        } \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 2u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc2[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc2[m] = s; \\\n"
"            } \\\n"
"            wp = wc; \\\n"
"        } \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 3u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc3[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc3[m] = s; \\\n"
"            } \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"        const ulong om = (((ulong)(pair_base + m) * 2UL + (ulong)is_up) * 4UL + (ulong)ks) * 512UL; \\\n"
"        gu_part[om + (r0 + 0u) * 32u + lid] = acc0[m]; \\\n"
"        gu_part[om + (r0 + 1u) * 32u + lid] = acc1[m]; \\\n"
"        gu_part[om + (r0 + 2u) * 32u + lid] = acc2[m]; \\\n"
"        gu_part[om + (r0 + 3u) * 32u + lid] = acc3[m]; \\\n"
"    } \\\n"
"}\n"
"DEFINE_FQ_GU_T2(1)\n"
"DEFINE_FQ_GU_T2(2)\n"
"DEFINE_FQ_GU_T2(3)\n"
"DEFINE_FQ_GU_T2(4)\n"
"\n"
"#define FQ_GEN_DOT4_NT(W0, W1, W2, W3, ACCV) do { \\\n"
"    int _s = (ACCV).x; \\\n"
"    _s = fq_dot4_ss((W0), _a0.x, _s); _s = fq_dot4_ss((W1), _a0.y, _s); \\\n"
"    _s = fq_dot4_ss((W2), _a0.z, _s); _s = fq_dot4_ss((W3), _a0.w, _s); \\\n"
"    (ACCV).x = _s; \\\n"
"    if (nt > 1u) { \\\n"
"        _s = (ACCV).y; \\\n"
"        _s = fq_dot4_ss((W0), _a1.x, _s); _s = fq_dot4_ss((W1), _a1.y, _s); \\\n"
"        _s = fq_dot4_ss((W2), _a1.z, _s); _s = fq_dot4_ss((W3), _a1.w, _s); \\\n"
"        (ACCV).y = _s; \\\n"
"    } \\\n"
"    if (nt > 2u) { \\\n"
"        _s = (ACCV).z; \\\n"
"        _s = fq_dot4_ss((W0), _a2.x, _s); _s = fq_dot4_ss((W1), _a2.y, _s); \\\n"
"        _s = fq_dot4_ss((W2), _a2.z, _s); _s = fq_dot4_ss((W3), _a2.w, _s); \\\n"
"        (ACCV).z = _s; \\\n"
"    } \\\n"
"    if (nt > 3u) { \\\n"
"        _s = (ACCV).w; \\\n"
"        _s = fq_dot4_ss((W0), _a3.x, _s); _s = fq_dot4_ss((W1), _a3.y, _s); \\\n"
"        _s = fq_dot4_ss((W2), _a3.z, _s); _s = fq_dot4_ss((W3), _a3.w, _s); \\\n"
"        (ACCV).w = _s; \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"#define FQ_GEN_SYAV_ROW(V0A,V0B,B0, V1A,V1B,B1, V2A,V2B,B2, V3A,V3B,B3, ACCV) do { \\\n"
"    uint _w0 = fq_syav_s8(FQ_WIN32((V0A), (V0B), (B0)), 0x229C08B7u); \\\n"
"    uint _w1 = fq_syav_s8(FQ_WIN32((V1A), (V1B), (B1)), 0x1721C301u); \\\n"
"    uint _w2 = fq_syav_s8(FQ_WIN32((V2A), (V2B), (B2)), 0x1CBE79B1u); \\\n"
"    uint _w3 = fq_syav_s8(FQ_WIN32((V3A), (V3B), (B3)), 0xEF93FDEDu); \\\n"
"    FQ_GEN_DOT4_NT(_w0, _w1, _w2, _w3, ACCV); \\\n"
"} while (0)\n"
"\n"
"#define FQ_GEN_SYAV_ROW_Z3(V0A,V0B,B0, V1A,V1B,B1, V2A,V2B,B2, V3, ACCV) do { \\\n"
"    uint _w0 = fq_syav_s8(FQ_WIN32((V0A), (V0B), (B0)), 0x229C08B7u); \\\n"
"    uint _w1 = fq_syav_s8(FQ_WIN32((V1A), (V1B), (B1)), 0x1721C301u); \\\n"
"    uint _w2 = fq_syav_s8(FQ_WIN32((V2A), (V2B), (B2)), 0x1CBE79B1u); \\\n"
"    uint _w3 = fq_syav_s8((V3),                         0xEF93FDEDu); \\\n"
"    FQ_GEN_DOT4_NT(_w0, _w1, _w2, _w3, ACCV); \\\n"
"} while (0)\n"
"\n"
"#define FQ_GEN_BAND_DOT_LOOP(TILES_P, CODE_ID, N_KT, A_BASE, O0, O1, O2, O3, ACC0, ACC1, ACC2, ACC3) do { \\\n"
"    if ((CODE_ID) == 0u) { \\\n"
"        for (uint kt = 0u; kt < (N_KT); kt++) { \\\n"
"            const uint kb = kt * 512u; \\\n"
"            lw[(r0 + 0u) * 32u + lid] = (TILES_P)[kb + (r0 + 0u) * 32u + lid]; \\\n"
"            lw[(r0 + 1u) * 32u + lid] = (TILES_P)[kb + (r0 + 1u) * 32u + lid]; \\\n"
"            lw[(r0 + 2u) * 32u + lid] = (TILES_P)[kb + (r0 + 2u) * 32u + lid]; \\\n"
"            lw[(r0 + 3u) * 32u + lid] = (TILES_P)[kb + (r0 + 3u) * 32u + lid]; \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"            const uint koff = kt * 4u; \\\n"
"            uint4 _a0 = vload4(0, (A_BASE) + (O0) + koff); \\\n"
"            uint4 _a1 = (nt > 1u) ? vload4(0, (A_BASE) + (O1) + koff) : (uint4)(0u); \\\n"
"            uint4 _a2 = (nt > 2u) ? vload4(0, (A_BASE) + (O2) + koff) : (uint4)(0u); \\\n"
"            uint4 _a3 = (nt > 3u) ? vload4(0, (A_BASE) + (O3) + koff) : (uint4)(0u); \\\n"
"            uint wp = lw[((r0 + 15u) & 15u) * 32u + lid]; \\\n"
"            uint wc = lw[(r0 + 0u) * 32u + lid]; FQ_GEN_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, ACC0); wp = wc; \\\n"
"            wc      = lw[(r0 + 1u) * 32u + lid]; FQ_GEN_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, ACC1); wp = wc; \\\n"
"            wc      = lw[(r0 + 2u) * 32u + lid]; FQ_GEN_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, ACC2); wp = wc; \\\n"
"            wc      = lw[(r0 + 3u) * 32u + lid]; FQ_GEN_SYAV_ROW_Z3(wp, wc, 8u, wp, wc, 16u, wp, wc, 24u, wc, ACC3); \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        } \\\n"
"    } else if ((CODE_ID) == 1u) { \\\n"
"        const uint b = ty * 5u; \\\n"
"        const uint bm1 = (b + 19u) % 20u; \\\n"
"        for (uint kt = 0u; kt < (N_KT); kt++) { \\\n"
"            const uint kb = kt * 640u; \\\n"
"            lw[(b + 0u) * 32u + lid] = (TILES_P)[kb + (b + 0u) * 32u + lid]; \\\n"
"            lw[(b + 1u) * 32u + lid] = (TILES_P)[kb + (b + 1u) * 32u + lid]; \\\n"
"            lw[(b + 2u) * 32u + lid] = (TILES_P)[kb + (b + 2u) * 32u + lid]; \\\n"
"            lw[(b + 3u) * 32u + lid] = (TILES_P)[kb + (b + 3u) * 32u + lid]; \\\n"
"            lw[(b + 4u) * 32u + lid] = (TILES_P)[kb + (b + 4u) * 32u + lid]; \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"            const uint koff = kt * 4u; \\\n"
"            uint4 _a0 = vload4(0, (A_BASE) + (O0) + koff); \\\n"
"            uint4 _a1 = (nt > 1u) ? vload4(0, (A_BASE) + (O1) + koff) : (uint4)(0u); \\\n"
"            uint4 _a2 = (nt > 2u) ? vload4(0, (A_BASE) + (O2) + koff) : (uint4)(0u); \\\n"
"            uint4 _a3 = (nt > 3u) ? vload4(0, (A_BASE) + (O3) + koff) : (uint4)(0u); \\\n"
"            uint wm1 = lw[bm1 * 32u + lid]; \\\n"
"            uint w0  = lw[(b + 0u) * 32u + lid]; uint w1 = lw[(b + 1u) * 32u + lid]; \\\n"
"            uint w2  = lw[(b + 2u) * 32u + lid]; uint w3 = lw[(b + 3u) * 32u + lid]; \\\n"
"            uint w4  = lw[(b + 4u) * 32u + lid]; \\\n"
"            FQ_GEN_SYAV_ROW(wm1, w0, 10u, wm1, w0, 20u, wm1, w0, 30u, w0, w1,  8u, ACC0); \\\n"
"            FQ_GEN_SYAV_ROW(w0,  w1, 18u, w0,  w1, 28u, w1,  w2,  6u, w1, w2, 16u, ACC1); \\\n"
"            FQ_GEN_SYAV_ROW(w1,  w2, 26u, w2,  w3,  4u, w2,  w3, 14u, w2, w3, 24u, ACC2); \\\n"
"            FQ_GEN_SYAV_ROW_Z3(w3, w4, 2u, w3, w4, 12u, w3, w4, 22u, w4, ACC3); \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        } \\\n"
"    } else if ((CODE_ID) == 2u) { \\\n"
"        const uint b = ty * 6u; \\\n"
"        const uint bm1 = (b + 23u) % 24u; \\\n"
"        for (uint kt = 0u; kt < (N_KT); kt++) { \\\n"
"            const uint kb = kt * 768u; \\\n"
"            lw[(b + 0u) * 32u + lid] = (TILES_P)[kb + (b + 0u) * 32u + lid]; \\\n"
"            lw[(b + 1u) * 32u + lid] = (TILES_P)[kb + (b + 1u) * 32u + lid]; \\\n"
"            lw[(b + 2u) * 32u + lid] = (TILES_P)[kb + (b + 2u) * 32u + lid]; \\\n"
"            lw[(b + 3u) * 32u + lid] = (TILES_P)[kb + (b + 3u) * 32u + lid]; \\\n"
"            lw[(b + 4u) * 32u + lid] = (TILES_P)[kb + (b + 4u) * 32u + lid]; \\\n"
"            lw[(b + 5u) * 32u + lid] = (TILES_P)[kb + (b + 5u) * 32u + lid]; \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"            const uint koff = kt * 4u; \\\n"
"            uint4 _a0 = vload4(0, (A_BASE) + (O0) + koff); \\\n"
"            uint4 _a1 = (nt > 1u) ? vload4(0, (A_BASE) + (O1) + koff) : (uint4)(0u); \\\n"
"            uint4 _a2 = (nt > 2u) ? vload4(0, (A_BASE) + (O2) + koff) : (uint4)(0u); \\\n"
"            uint4 _a3 = (nt > 3u) ? vload4(0, (A_BASE) + (O3) + koff) : (uint4)(0u); \\\n"
"            uint wm1 = lw[bm1 * 32u + lid]; \\\n"
"            uint w0  = lw[(b + 0u) * 32u + lid]; uint w1 = lw[(b + 1u) * 32u + lid]; \\\n"
"            uint w2  = lw[(b + 2u) * 32u + lid]; uint w3 = lw[(b + 3u) * 32u + lid]; \\\n"
"            uint w4  = lw[(b + 4u) * 32u + lid]; uint w5 = lw[(b + 5u) * 32u + lid]; \\\n"
"            FQ_GEN_SYAV_ROW(wm1, w0, 12u, wm1, w0, 24u, w0, w1,  4u, w0, w1, 16u, ACC0); \\\n"
"            FQ_GEN_SYAV_ROW_Z3(w0, w1, 28u, w1, w2, 8u, w1, w2, 20u, w2, ACC1); \\\n"
"            FQ_GEN_SYAV_ROW(w2,  w3, 12u, w2,  w3, 24u, w3, w4,  4u, w3, w4, 16u, ACC2); \\\n"
"            FQ_GEN_SYAV_ROW_Z3(w3, w4, 28u, w4, w5, 8u, w4, w5, 20u, w5, ACC3); \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        } \\\n"
"    } else { \\\n"
"        for (uint kt = 0u; kt < (N_KT); kt++) { \\\n"
"            const uint kb = kt * 1024u; \\\n"
"            lw[(r0 + 0u) * 32u + lid] = (TILES_P)[kb + (r0 + 0u) * 32u + lid]; \\\n"
"            lw[(r0 + 1u) * 32u + lid] = (TILES_P)[kb + (r0 + 1u) * 32u + lid]; \\\n"
"            lw[(r0 + 2u) * 32u + lid] = (TILES_P)[kb + (r0 + 2u) * 32u + lid]; \\\n"
"            lw[(r0 + 3u) * 32u + lid] = (TILES_P)[kb + (r0 + 3u) * 32u + lid]; \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"            const uint koff = kt * 4u; \\\n"
"            uint4 _a0 = vload4(0, (A_BASE) + (O0) + koff); \\\n"
"            uint4 _a1 = (nt > 1u) ? vload4(0, (A_BASE) + (O1) + koff) : (uint4)(0u); \\\n"
"            uint4 _a2 = (nt > 2u) ? vload4(0, (A_BASE) + (O2) + koff) : (uint4)(0u); \\\n"
"            uint4 _a3 = (nt > 3u) ? vload4(0, (A_BASE) + (O3) + koff) : (uint4)(0u); \\\n"
"            uint wp = lw[((r0 + 15u) & 15u) * 32u + lid]; \\\n"
"            { uint wc = lw[(r0 + 0u) * 32u + lid]; uint fw = (TILES_P)[kb + (16u + r0 + 0u) * 32u + lid]; \\\n"
"              uint w0 = fq_t4_s8(FQ_WIN32(wp, wc,  8u), 0xA4B0A0D3u, 0xCA260199u, fw); \\\n"
"              uint w1 = fq_t4_s8(FQ_WIN32(wp, wc, 16u), 0x56A38BFBu, 0xE0A3BAE7u, fw >> 2); \\\n"
"              uint w2 = fq_t4_s8(FQ_WIN32(wp, wc, 24u), 0x67BC822Du, 0x30541CA5u, fw >> 4); \\\n"
"              uint w3 = fq_t4_s8(wc,                    0xED744423u, 0x6764AA37u, fw >> 6); \\\n"
"              FQ_GEN_DOT4_NT(w0, w1, w2, w3, ACC0); wp = wc; } \\\n"
"            { uint wc = lw[(r0 + 1u) * 32u + lid]; uint fw = (TILES_P)[kb + (16u + r0 + 1u) * 32u + lid]; \\\n"
"              uint w0 = fq_t4_s8(FQ_WIN32(wp, wc,  8u), 0xA4B0A0D3u, 0xCA260199u, fw); \\\n"
"              uint w1 = fq_t4_s8(FQ_WIN32(wp, wc, 16u), 0x56A38BFBu, 0xE0A3BAE7u, fw >> 2); \\\n"
"              uint w2 = fq_t4_s8(FQ_WIN32(wp, wc, 24u), 0x67BC822Du, 0x30541CA5u, fw >> 4); \\\n"
"              uint w3 = fq_t4_s8(wc,                    0xED744423u, 0x6764AA37u, fw >> 6); \\\n"
"              FQ_GEN_DOT4_NT(w0, w1, w2, w3, ACC1); wp = wc; } \\\n"
"            { uint wc = lw[(r0 + 2u) * 32u + lid]; uint fw = (TILES_P)[kb + (16u + r0 + 2u) * 32u + lid]; \\\n"
"              uint w0 = fq_t4_s8(FQ_WIN32(wp, wc,  8u), 0xA4B0A0D3u, 0xCA260199u, fw); \\\n"
"              uint w1 = fq_t4_s8(FQ_WIN32(wp, wc, 16u), 0x56A38BFBu, 0xE0A3BAE7u, fw >> 2); \\\n"
"              uint w2 = fq_t4_s8(FQ_WIN32(wp, wc, 24u), 0x67BC822Du, 0x30541CA5u, fw >> 4); \\\n"
"              uint w3 = fq_t4_s8(wc,                    0xED744423u, 0x6764AA37u, fw >> 6); \\\n"
"              FQ_GEN_DOT4_NT(w0, w1, w2, w3, ACC2); wp = wc; } \\\n"
"            { uint wc = lw[(r0 + 3u) * 32u + lid]; uint fw = (TILES_P)[kb + (16u + r0 + 3u) * 32u + lid]; \\\n"
"              uint w0 = fq_t4_s8(FQ_WIN32(wp, wc,  8u), 0xA4B0A0D3u, 0xCA260199u, fw); \\\n"
"              uint w1 = fq_t4_s8(FQ_WIN32(wp, wc, 16u), 0x56A38BFBu, 0xE0A3BAE7u, fw >> 2); \\\n"
"              uint w2 = fq_t4_s8(FQ_WIN32(wp, wc, 24u), 0x67BC822Du, 0x30541CA5u, fw >> 4); \\\n"
"              uint w3 = fq_t4_s8(wc,                    0xED744423u, 0x6764AA37u, fw >> 6); \\\n"
"              FQ_GEN_DOT4_NT(w0, w1, w2, w3, ACC3); } \\\n"
"            barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        } \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"/* Stage-1c: General Gate/Up (t2p5/t3/t4 or rot_out>1; 3 KiB LDS reusing lw[0..511]) */\n"
"Q4_FQ_SG __kernel void t2_fitq_gu_gen(\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1,\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3,\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5,\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7,\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9,\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11,\n"
"    __global const uchar * restrict meta_buf,\n"
"    __global const uint  * restrict xq_u32,\n"
"    __global const float * restrict xsc,\n"
"    __global const int   * restrict xsum,\n"
"    __global float       * restrict gu_out,\n"
"    const uint task_byte_off)\n"
"{\n"
"    const uint lid = get_local_id(0);\n"
"    const uint ty  = get_local_id(1);\n"
"    const uint tid = ty * 32u + lid;\n"
"    const uint r0  = ty * 4u;\n"
"    __global const FitqGuTask *t = ((__global const FitqGuTask *)(meta_buf + task_byte_off)) + get_group_id(0);\n"
"    const uint meta    = t->meta;\n"
"    const uint code_id = meta & 3u;\n"
"    const uint nt      = ((meta >> 2) & 3u) + 1u;\n"
"    __global const uchar *ch = fq_pick_chunk(t->chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11);\n"
"    __global const uint *tiles_p = (__global const uint *)(ch + t->tiles_off);\n"
"    const uint xoff0 = t->x_slot[0] * 512u;\n"
"    const uint xoff1 = t->x_slot[1] * 512u;\n"
"    const uint xoff2 = t->x_slot[2] * 512u;\n"
"    const uint xoff3 = t->x_slot[3] * 512u;\n"
"    __local uint lw[24u * 32u];\n"
"    int4 acc0 = (int4)(0), acc1 = (int4)(0), acc2 = (int4)(0), acc3 = (int4)(0);\n"
"    FQ_GEN_BAND_DOT_LOOP(tiles_p, code_id, 128u, xq_u32, xoff0, xoff1, xoff2, xoff3, acc0, acc1, acc2, acc3);\n"
"    const uint row0    = lid * 16u + r0;\n"
"    const uint is_up   = (meta >> 4) & 1u;\n"
"    const uint rot_out = (meta >> 5) & 0x7FFu;\n"
"    const uint os_off  = t->outsign_off;\n"
"    const uint has_os  = (os_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"    __global const uchar *os_p = has_os ? (ch + os_off) : c0;\n"
"    const ushort4 srh = vload4(0, (__global const ushort *)(ch + t->srow_off + 2u * row0));\n"
"    const float sr0 = fq_f16_to_f32_exact(srh.x);\n"
"    const float sr1 = fq_f16_to_f32_exact(srh.y);\n"
"    const float sr2 = fq_f16_to_f32_exact(srh.z);\n"
"    const float sr3 = fq_f16_to_f32_exact(srh.w);\n"
"    const float unit = t->unit;\n"
"    const int c256_eff = t->c256_eff;\n"
"    const uint pair_base = t->pair_base;\n"
"    for (uint m = 0u; m < nt; m++) {\n"
"        const uint xsm = t->x_slot[m];\n"
"        const int c0v = (m == 0u) ? acc0.x : ((m == 1u) ? acc0.y : ((m == 2u) ? acc0.z : acc0.w));\n"
"        const int c1v = (m == 0u) ? acc1.x : ((m == 1u) ? acc1.y : ((m == 2u) ? acc1.z : acc1.w));\n"
"        const int c2v = (m == 0u) ? acc2.x : ((m == 1u) ? acc2.y : ((m == 2u) ? acc2.z : acc2.w));\n"
"        const int c3v = (m == 0u) ? acc3.x : ((m == 1u) ? acc3.y : ((m == 2u) ? acc3.z : acc3.w));\n"
"        const long b256 = (long)xsum[xsm] * (long)c256_eff;\n"
"        const int  br_i = (int)(b256 & 255L);\n"
"        const int  bq   = (int)((b256 - (long)br_i) >> 8);\n"
"        const float br  = (float)br_i * (1.0f / 256.0f);\n"
"        const float sm  = xsc[xsm] * unit;\n"
"        lw[row0 + 0u] = as_uint((((float)(c0v - bq) - br) * sm) * sr0);\n"
"        lw[row0 + 1u] = as_uint((((float)(c1v - bq) - br) * sm) * sr1);\n"
"        lw[row0 + 2u] = as_uint((((float)(c2v - bq) - br) * sm) * sr2);\n"
"        lw[row0 + 3u] = as_uint((((float)(c3v - bq) - br) * sm) * sr3);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        FQ_LDS_FWHT512_U32(lw, rot_out, tid);\n"
"        __global float *dst = gu_out + ((ulong)(pair_base + m) * 2UL + (ulong)is_up) * 512UL;\n"
"        for (uint i = tid; i < 512u; i += 128u) {\n"
"            float v = as_float(lw[i]);\n"
"            if (has_os && ((os_p[i >> 3] >> (i & 7u)) & 1u)) v = -v;\n"
"            dst[i] = v;\n"
"        }\n"
"        if (m + 1u < nt) barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n"
"\n"
"/* Stage-2: global = {128, n_pairs}, local = {128, 1}:\n"
" * Wave-10F fused K_SPLIT=4 t2 Gate/Up reduce+srow+FWHT+outsign (or gen float read) -> SiLU*up -> down in_signs -> FWHT -> RNE int8 */\n"
"Q4_FQ_SG __kernel void t2_fitq_swiglu_quant(\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1,\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3,\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5,\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7,\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9,\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11,\n"
"    __global const uchar * restrict meta_buf,\n"
"    __global const float * restrict gu_in,\n"
"    __global const int   * restrict gu_part,\n"
"    __global const float * restrict xsc,\n"
"    __global const int   * restrict xsum,\n"
"    __global char        * restrict hq_out,\n"
"    __global float       * restrict hsc_out,\n"
"    __global int         * restrict hsum_out,\n"
"    const uint pmeta_byte_off)\n"
"{\n"
"    const uint tid  = get_local_id(0);\n"
"    const uint pair = get_group_id(1);\n"
"    __global const FitqPairMeta *pm = ((__global const FitqPairMeta *)(meta_buf + pmeta_byte_off)) + pair;\n"
"    const uint flags   = pm->flags;\n"
"    const uint g_is_t2 = flags & 1u;\n"
"    const uint u_is_t2 = (flags >> 1) & 1u;\n"
"    const uint ins_off = pm->d_insign_off;\n"
"    const uint has_is  = (ins_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"    const uint d_rot   = pm->rot_packed1 & 0xFFFFu;\n"
"    __global const uchar *ch = (g_is_t2 || u_is_t2 || has_is) ? fq_pick_chunk(pm->chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11) : c0;\n"
"    __global const uchar *ins_p = has_is ? (ch + ins_off) : c0;\n"
"    __local float lw[512u];\n"
"    __local float sh[512u];\n"
"    __local float lmax[128u];\n"
"    __local int   lsum[128u];\n"
"    if (g_is_t2) {\n"
"        const uint xsm = pm->g_xslot;\n"
"        const long b256 = (long)xsum[xsm] * (long)pm->g_c256_eff;\n"
"        const int  br_i = (int)(b256 & 255L);\n"
"        const int  bq   = (int)((b256 - (long)br_i) >> 8);\n"
"        const float br  = (float)br_i * (1.0f / 256.0f);\n"
"        const float sm  = xsc[xsm] * pm->g_unit;\n"
"        __global const int    *gp_i = gu_part + (ulong)pair * 4096UL;\n"
"        __global const ushort *gsr  = (__global const ushort *)(ch + pm->g_srow_off);\n"
"        for (uint k = 0u; k < 4u; k++) {\n"
"            const uint sw  = k * 128u + tid;\n"
"            const int  acc = gp_i[sw] + gp_i[512u + sw] + gp_i[1024u + sw] + gp_i[1536u + sw];\n"
"            const uint row = ((sw & 31u) << 4) | (sw >> 5);\n"
"            lw[row] = (((float)(acc - bq) - br) * sm) * fq_f16_to_f32_exact(gsr[row]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        const uint g_rot = pm->rot_packed0 & 0xFFFFu;\n"
"        FQ_LDS_FWHT_F32(lw, 512u, g_rot, tid);\n"
"        const uint gos_off = pm->g_os_off;\n"
"        const uint g_has_os = (gos_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"        __global const uchar *gos_p = g_has_os ? (ch + gos_off) : c0;\n"
"        for (uint i = tid; i < 512u; i += 128u) {\n"
"            float gv = lw[i];\n"
"            if (g_has_os && ((gos_p[i >> 3] >> (i & 7u)) & 1u)) gv = -gv;\n"
"            sh[i] = fq_silu(gv);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    } else {\n"
"        __global const float *gp = gu_in + (ulong)pair * 1024UL;\n"
"        for (uint i = tid; i < 512u; i += 128u) sh[i] = fq_silu(gp[i]);\n"
"    }\n"
"    if (u_is_t2) {\n"
"        const uint xsm = pm->u_xslot;\n"
"        const long b256 = (long)xsum[xsm] * (long)pm->u_c256_eff;\n"
"        const int  br_i = (int)(b256 & 255L);\n"
"        const int  bq   = (int)((b256 - (long)br_i) >> 8);\n"
"        const float br  = (float)br_i * (1.0f / 256.0f);\n"
"        const float sm  = xsc[xsm] * pm->u_unit;\n"
"        __global const int    *up_i = gu_part + (ulong)pair * 4096UL + 2048UL;\n"
"        __global const ushort *usr  = (__global const ushort *)(ch + pm->u_srow_off);\n"
"        for (uint k = 0u; k < 4u; k++) {\n"
"            const uint sw  = k * 128u + tid;\n"
"            const int  acc = up_i[sw] + up_i[512u + sw] + up_i[1024u + sw] + up_i[1536u + sw];\n"
"            const uint row = ((sw & 31u) << 4) | (sw >> 5);\n"
"            lw[row] = (((float)(acc - bq) - br) * sm) * fq_f16_to_f32_exact(usr[row]);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        const uint u_rot = (pm->rot_packed0 >> 16) & 0xFFFFu;\n"
"        FQ_LDS_FWHT_F32(lw, 512u, u_rot, tid);\n"
"        const uint uos_off = pm->u_os_off;\n"
"        const uint u_has_os = (uos_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"        __global const uchar *uos_p = u_has_os ? (ch + uos_off) : c0;\n"
"        for (uint i = tid; i < 512u; i += 128u) {\n"
"            float uv = lw[i];\n"
"            if (u_has_os && ((uos_p[i >> 3] >> (i & 7u)) & 1u)) uv = -uv;\n"
"            float h = sh[i] * uv;\n"
"            if (has_is && ((ins_p[i >> 3] >> (i & 7u)) & 1u)) h = -h;\n"
"            sh[i] = h;\n"
"        }\n"
"    } else {\n"
"        __global const float *up = gu_in + (ulong)pair * 1024UL + 512UL;\n"
"        for (uint i = tid; i < 512u; i += 128u) {\n"
"            float h = sh[i] * up[i];\n"
"            if (has_is && ((ins_p[i >> 3] >> (i & 7u)) & 1u)) h = -h;\n"
"            sh[i] = h;\n"
"        }\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    FQ_LDS_FWHT_F32(sh, 512u, d_rot, tid);\n"
"    float mx = fmax(fmax(fabs(sh[tid]), fabs(sh[tid + 128u])),\n"
"                    fmax(fabs(sh[tid + 256u]), fabs(sh[tid + 384u])));\n"
"    lmax[tid] = mx;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 64u; s > 0u; s >>= 1) {\n"
"        if (tid < s) lmax[tid] = fmax(lmax[tid], lmax[tid + s]);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    const float amax = lmax[0];\n"
"    const float sc   = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;\n"
"    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n"
"    __global char *hq_p = hq_out + (ulong)pair * 512UL;\n"
"    int my_sum = 0;\n"
"    for (uint i = tid; i < 512u; i += 128u) {\n"
"        int qi = (amax > 0.0f) ? clamp((int)rint(clamp(sh[i] * inv, -127.0f, 127.0f)), -127, 127) : 0;\n"
"        hq_p[i] = (char)qi;\n"
"        my_sum += qi;\n"
"    }\n"
"    lsum[tid] = my_sum;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 64u; s > 0u; s >>= 1) {\n"
"        if (tid < s) lsum[tid] += lsum[tid + s];\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (tid == 0u) {\n"
"        hsc_out[pair]  = sc;\n"
"        hsum_out[pair] = lsum[0];\n"
"    }\n"
"}\n"
"\n"
"/* Stage-3a..d: Wave-10F pure-INT32 t2 Down 4-band (v5_fitq_t2_tile32 clones: 0 epilogue, 0 spills!)\n"
" * 3D grid: gsz = {n_tasks*32, 4, 4}, lsz = {32, 4, 1}; band = get_group_id(2) in 0..3.\n"
" * Stores 100% coalesced swizzled [512] int32 accumulators into down_i32[((pair)*4 + band)*512 + r*32 + lid]. */\n"
"#define DEFINE_FQ_DOWN_T2(NT) \\\n"
"Q4_FQ_SG __kernel void t2_fitq_down_t2_nt##NT( \\\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1, \\\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3, \\\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5, \\\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7, \\\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9, \\\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11, \\\n"
"    __global const uchar * restrict meta_buf, \\\n"
"    __global const uint  * restrict hq_u32, \\\n"
"    __global int         * restrict down_i32, \\\n"
"    const uint task_byte_off) \\\n"
"{ \\\n"
"    const uint lid  = get_local_id(0); \\\n"
"    const uint ty   = get_local_id(1); \\\n"
"    const uint r0   = ty * 4u; \\\n"
"    const uint band = get_group_id(2); \\\n"
"    __global const FitqDownTask *t = ((__global const FitqDownTask *)(meta_buf + task_byte_off)) + get_group_id(0); \\\n"
"    __global const uchar *ch = fq_pick_chunk(t->chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11); \\\n"
"    __global const uint *tiles_p = (__global const uint *)(ch + t->tiles_off + (ulong)band * 65536UL); \\\n"
"    const uint p0     = t->pair_base; \\\n"
"    const uint a0_off = p0 * 128u; \\\n"
"    __local uint lw[512u]; \\\n"
"    int acc0[NT], acc1[NT], acc2[NT], acc3[NT]; \\\n"
"    _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { acc0[m] = 0; acc1[m] = 0; acc2[m] = 0; acc3[m] = 0; } \\\n"
"    for (uint kt = 0u; kt < 32u; kt++) { \\\n"
"        const uint kb = kt * 512u; \\\n"
"        lw[(r0 + 0u) * 32u + lid] = tiles_p[kb + (r0 + 0u) * 32u + lid]; \\\n"
"        lw[(r0 + 1u) * 32u + lid] = tiles_p[kb + (r0 + 1u) * 32u + lid]; \\\n"
"        lw[(r0 + 2u) * 32u + lid] = tiles_p[kb + (r0 + 2u) * 32u + lid]; \\\n"
"        lw[(r0 + 3u) * 32u + lid] = tiles_p[kb + (r0 + 3u) * 32u + lid]; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        uint a0[NT], a1[NT], a2[NT], a3[NT]; \\\n"
"        const uint koff = a0_off + kt * 4u; \\\n"
"        _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"            const uint mb = koff + m * 128u; \\\n"
"            a0[m] = hq_u32[mb + 0u]; a1[m] = hq_u32[mb + 1u]; \\\n"
"            a2[m] = hq_u32[mb + 2u]; a3[m] = hq_u32[mb + 3u]; \\\n"
"        } \\\n"
"        uint wp = lw[((r0 + 15u) & 15u) * 32u + lid]; \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 0u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc0[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc0[m] = s; \\\n"
"            } \\\n"
"            wp = wc; \\\n"
"        } \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 1u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc1[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc1[m] = s; \\\n"
"            } \\\n"
"            wp = wc; \\\n"
"        } \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 2u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc2[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc2[m] = s; \\\n"
"            } \\\n"
"            wp = wc; \\\n"
"        } \\\n"
"        { \\\n"
"            uint wc = lw[(r0 + 3u) * 32u + lid]; \\\n"
"            uint w0 = fq_syav_s8((wp <<  8) | (wc >> 24), 0x229C08B7u); \\\n"
"            uint w1 = fq_syav_s8((wp << 16) | (wc >> 16), 0x1721C301u); \\\n"
"            uint w2 = fq_syav_s8((wp << 24) | (wc >>  8), 0x1CBE79B1u); \\\n"
"            uint w3 = fq_syav_s8(wc,                      0xEF93FDEDu); \\\n"
"            _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"                int s = acc3[m]; \\\n"
"                s = fq_dot4_ss(w0, a0[m], s); s = fq_dot4_ss(w1, a1[m], s); \\\n"
"                s = fq_dot4_ss(w2, a2[m], s); s = fq_dot4_ss(w3, a3[m], s); \\\n"
"                acc3[m] = s; \\\n"
"            } \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    _Pragma(\"unroll\") for (uint m = 0u; m < (NT); m++) { \\\n"
"        const ulong om = ((ulong)(p0 + m) * 4UL + (ulong)band) * 512UL; \\\n"
"        down_i32[om + (r0 + 0u) * 32u + lid] = acc0[m]; \\\n"
"        down_i32[om + (r0 + 1u) * 32u + lid] = acc1[m]; \\\n"
"        down_i32[om + (r0 + 2u) * 32u + lid] = acc2[m]; \\\n"
"        down_i32[om + (r0 + 3u) * 32u + lid] = acc3[m]; \\\n"
"    } \\\n"
"}\n"
"DEFINE_FQ_DOWN_T2(1)\n"
"DEFINE_FQ_DOWN_T2(2)\n"
"DEFINE_FQ_DOWN_T2(3)\n"
"DEFINE_FQ_DOWN_T2(4)\n"
"\n"
"/* Stage-3f: Wave-10F lean t2 Down epilogue: gsz={128, n_pairs, 4}, lsz={128, 1, 1} (2 KiB LDS)\n"
" * Unswizzles down_i32 -> b256 + srow + FWHT-128 + outsign + router_w -> coalesced vstore4 to y_pair! */\n"
"Q4_FQ_SG __kernel void t2_fitq_down_epilogue(\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1,\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3,\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5,\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7,\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9,\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11,\n"
"    __global const uchar * restrict meta_buf,\n"
"    __global const int   * restrict down_i32,\n"
"    __global const float * restrict hsc,\n"
"    __global const int   * restrict hsum,\n"
"    __global float       * restrict y_pair,\n"
"    const uint pmeta_byte_off)\n"
"{\n"
"    const uint tid  = get_local_id(0);\n"
"    const uint pair = get_group_id(1);\n"
"    const uint band = get_group_id(2);\n"
"    __global const FitqPairMeta *pm = ((__global const FitqPairMeta *)(meta_buf + pmeta_byte_off)) + pair;\n"
"    if ((pm->flags & 4u) == 0u) return;\n"
"    __global const uchar *ch = fq_pick_chunk(pm->chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11);\n"
"    const long  b256 = (long)hsum[pair] * (long)pm->d_c256_eff;\n"
"    const int   br_i = (int)(b256 & 255L);\n"
"    const int   bq   = (int)((b256 - (long)br_i) >> 8);\n"
"    const float br   = (float)br_i * (1.0f / 256.0f);\n"
"    const float sm   = hsc[pair] * pm->d_unit;\n"
"    const float rw   = pm->router_w;\n"
"    __global const int    *src  = down_i32 + ((ulong)pair * 4UL + (ulong)band) * 512UL;\n"
"    __global const ushort *srow = (__global const ushort *)(ch + pm->d_srow_off + (ulong)band * 1024UL);\n"
"    __local float lw[512u];\n"
"    for (uint k = 0u; k < 4u; k++) {\n"
"        const uint sw  = k * 128u + tid;\n"
"        const uint row = ((sw & 31u) << 4) | (sw >> 5);\n"
"        lw[row] = (((float)(src[sw] - bq) - br) * sm) * fq_f16_to_f32_exact(srow[row]);\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const uint rot_out = (pm->rot_packed1 >> 16) & 0xFFFFu;\n"
"    FQ_LDS_FWHT_F32(lw, 512u, rot_out, tid);\n"
"    const uint os_off = pm->d_os_off;\n"
"    const uint has_os = (os_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"    __global const uchar *os_p = has_os ? (ch + os_off + (ulong)band * 64UL) : c0;\n"
"    const uint base = tid * 4u;\n"
"    float o0 = lw[base + 0u];\n"
"    float o1 = lw[base + 1u];\n"
"    float o2 = lw[base + 2u];\n"
"    float o3 = lw[base + 3u];\n"
"    if (has_os) {\n"
"        const uint ob = (uint)os_p[base >> 3] >> (base & 7u);\n"
"        if (ob & 1u) o0 = -o0; if (ob & 2u) o1 = -o1;\n"
"        if (ob & 4u) o2 = -o2; if (ob & 8u) o3 = -o3;\n"
"    }\n"
"    __global float *dst = y_pair + (ulong)pair * 2048UL + (ulong)band * 512UL;\n"
"    vstore4((float4)(o0 * rw, o1 * rw, o2 * rw, o3 * rw), 0, dst + base);\n"
"}\n"
"\n"
"/* Stage-3c: General Down 4-band (t2p5/t3/t4; 3 KiB LDS reusing lw[0..511]) */\n"
"Q4_FQ_SG __kernel void t2_fitq_down_gen(\n"
"    __global const uchar * restrict c0, __global const uchar * restrict c1,\n"
"    __global const uchar * restrict c2, __global const uchar * restrict c3,\n"
"    __global const uchar * restrict c4, __global const uchar * restrict c5,\n"
"    __global const uchar * restrict c6, __global const uchar * restrict c7,\n"
"    __global const uchar * restrict c8, __global const uchar * restrict c9,\n"
"    __global const uchar * restrict c10, __global const uchar * restrict c11,\n"
"    __global const uchar * restrict meta_buf,\n"
"    __global const uint  * restrict hq_u32,\n"
"    __global const float * restrict hsc,\n"
"    __global const int   * restrict hsum,\n"
"    __global float       * restrict y_pair,\n"
"    const uint task_byte_off)\n"
"{\n"
"    const uint lid  = get_local_id(0);\n"
"    const uint ty   = get_local_id(1);\n"
"    const uint tid  = ty * 32u + lid;\n"
"    const uint r0   = ty * 4u;\n"
"    const uint band = get_group_id(2);\n"
"    __global const FitqDownTask *t = ((__global const FitqDownTask *)(meta_buf + task_byte_off)) + get_group_id(0);\n"
"    const uint meta    = t->meta;\n"
"    const uint code_id = meta & 3u;\n"
"    const uint nt      = ((meta >> 2) & 3u) + 1u;\n"
"    const uint rot_out = (meta >> 4) & 0xFFFu;\n"
"    const uint nw = (code_id == 0u) ? 16u : ((code_id == 1u) ? 20u : ((code_id == 2u) ? 24u : 32u));\n"
"    __global const uchar *ch = fq_pick_chunk(t->chunk_idx, c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11);\n"
"    __global const uint *tiles_p = (__global const uint *)(ch + t->tiles_off + (ulong)band * 32UL * (ulong)nw * 128UL);\n"
"    const uint p0 = t->pair_base;\n"
"    const uint o0 = p0 * 128u;\n"
"    const uint o1 = ((nt > 1u) ? (p0 + 1u) : p0) * 128u;\n"
"    const uint o2 = ((nt > 2u) ? (p0 + 2u) : p0) * 128u;\n"
"    const uint o3 = ((nt > 3u) ? (p0 + 3u) : p0) * 128u;\n"
"    __local uint lw[24u * 32u];\n"
"    int4 acc0 = (int4)(0), acc1 = (int4)(0), acc2 = (int4)(0), acc3 = (int4)(0);\n"
"    FQ_GEN_BAND_DOT_LOOP(tiles_p, code_id, 32u, hq_u32, o0, o1, o2, o3, acc0, acc1, acc2, acc3);\n"
"    const uint row0   = lid * 16u + r0;\n"
"    const uint os_off = t->outsign_off;\n"
"    const uint has_os = (os_off != 0xFFFFFFFFu) ? 1u : 0u;\n"
"    __global const uchar *os_p = has_os ? (ch + os_off + (ulong)band * 64UL) : c0;\n"
"    const ushort4 srh = vload4(0, (__global const ushort *)(ch + t->srow_off + (ulong)band * 1024UL + 2u * row0));\n"
"    const float sr0 = fq_f16_to_f32_exact(srh.x);\n"
"    const float sr1 = fq_f16_to_f32_exact(srh.y);\n"
"    const float sr2 = fq_f16_to_f32_exact(srh.z);\n"
"    const float sr3 = fq_f16_to_f32_exact(srh.w);\n"
"    const float unit = t->unit;\n"
"    const int c256_eff = t->c256_eff;\n"
"    for (uint m = 0u; m < nt; m++) {\n"
"        const uint pm = p0 + m;\n"
"        const int c0v = (m == 0u) ? acc0.x : ((m == 1u) ? acc0.y : ((m == 2u) ? acc0.z : acc0.w));\n"
"        const int c1v = (m == 0u) ? acc1.x : ((m == 1u) ? acc1.y : ((m == 2u) ? acc1.z : acc1.w));\n"
"        const int c2v = (m == 0u) ? acc2.x : ((m == 1u) ? acc2.y : ((m == 2u) ? acc2.z : acc2.w));\n"
"        const int c3v = (m == 0u) ? acc3.x : ((m == 1u) ? acc3.y : ((m == 2u) ? acc3.z : acc3.w));\n"
"        const long b256 = (long)hsum[pm] * (long)c256_eff;\n"
"        const int  br_i = (int)(b256 & 255L);\n"
"        const int  bq   = (int)((b256 - (long)br_i) >> 8);\n"
"        const float br  = (float)br_i * (1.0f / 256.0f);\n"
"        const float sm  = hsc[pm] * unit;\n"
"        const float rw  = t->router_w[m];\n"
"        lw[row0 + 0u] = as_uint((((float)(c0v - bq) - br) * sm) * sr0);\n"
"        lw[row0 + 1u] = as_uint((((float)(c1v - bq) - br) * sm) * sr1);\n"
"        lw[row0 + 2u] = as_uint((((float)(c2v - bq) - br) * sm) * sr2);\n"
"        lw[row0 + 3u] = as_uint((((float)(c3v - bq) - br) * sm) * sr3);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        FQ_LDS_FWHT512_U32(lw, rot_out, tid);\n"
"        __global float *dst = y_pair + (ulong)pm * 2048UL + (ulong)band * 512UL;\n"
"        for (uint i = tid; i < 512u; i += 128u) {\n"
"            float v = as_float(lw[i]);\n"
"            if (has_os && ((os_p[i >> 3] >> (i & 7u)) & 1u)) v = -v;\n"
"            dst[i] = v * rw;\n"
"        }\n"
"        if (m + 1u < nt) barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"}\n"
"\n"
"/* Stage-4: global = {2048, batch_k}, local = {64, 1}: deterministic ascending-expert CSR reduce */\n"
"Q4_FQ_SG __kernel void t2_fitq_reduce_y(\n"
"    __global const float * restrict y_pair,\n"
"    __global const uchar * restrict meta_buf,\n"
"    __global float       * restrict y_out,\n"
"    const uint csr_byte_off,\n"
"    const uint batch_k)\n"
"{\n"
"    const uint d   = get_global_id(0);\n"
"    const uint tok = get_global_id(1);\n"
"    __global const uint *tok_csr = (__global const uint *)(meta_buf + csr_byte_off);\n"
"    const uint off = tok_csr[tok];\n"
"    const uint cnt = tok_csr[batch_k + tok];\n"
"    __global const uint *pids = tok_csr + 2u * batch_k + off;\n"
"    float acc = 0.0f;\n"
"    for (uint k = 0u; k < cnt; k++) {\n"
"        acc += y_pair[(ulong)pids[k] * 2048UL + d];\n"
"    }\n"
"    y_out[(ulong)tok * 2048UL + d] = acc;\n"
"}\n";

const char *q4_tier2_gpu_fitq_kernel_source(void) {
    return k_t2_fitq_opencl_src;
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
    /* #1519: Keep hot GPU dispatch off cpu0 (IRQ core) whenever >= 2 target cores remain */
    if (CPU_ISSET(0, &target) && CPU_COUNT(&target) >= 2) CPU_CLR(0, &target);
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
            if (!isfinite(v)) v = 0.0f;
            if (v >  127.0f) v =  127.0f;
            if (v < -127.0f) v = -127.0f;
            int32_t qi = (int32_t)((v >= 0.0f) ? (v + 0.5f) : (v - 0.5f));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qg[i] = (int8_t)qi;
            s += qi;
        }
        sum_out[g] = s;
    }
}

static inline bool gpu_qtype_is_fitq(uint16_t qt) {
    return qt >= Q4_QT_HVX_FITQ_T2 && qt <= Q4_QT_HVX_FITQ_T4;
}

static bool gpu_tile32_qt_ok(uint16_t qt, uint8_t layout, uint32_t K) {
    if (layout == Q4_LAYOUT_HVX_FITQ32 && gpu_qtype_is_fitq(qt)) {
        return (K % 16u) == 0u;
    }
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

static int find_chunk_for_ptr(const q4_tier2_gpu_cl_t *g, const uint8_t *ptr,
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
    if (ed->layout_mode == Q4_LAYOUT_HVX_FITQ32) {
        if (inter_dim != 512u) return false;
        return gpu_qtype_is_fitq(ed->gate_qtype) &&
               gpu_qtype_is_fitq(ed->up_qtype) &&
               gpu_qtype_is_fitq(ed->down_qtype);
    }
    if (inter_dim == 0u || inter_dim > Q4_GPU_MAX_INTER || (inter_dim % 64u) != 0u) return false;
    return gpu_tile32_qt_ok(ed->gate_qtype, ed->layout_mode, Q4_GPU_DIM) &&
           gpu_tile32_qt_ok(ed->up_qtype,   ed->layout_mode, Q4_GPU_DIM) &&
           gpu_tile32_qt_ok(ed->down_qtype, ed->layout_mode, inter_dim);
}

static bool qcl_supports_expert_impl(const void *impl,
                                     const q4_expert_desc_t *ed,
                                     const uint8_t *weights_ptr,
                                     uint32_t inter_dim) {
    const q4_tier2_gpu_cl_t *gpu = (const q4_tier2_gpu_cl_t *)impl;
    if (!gpu || !ed || !weights_ptr || gpu->n_chunks == 0u) return false;
    if (ed->layout_mode == Q4_LAYOUT_HVX_FITQ32 && !gpu->fitq_ready) return false;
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

static void release_recordings(q4_tier2_gpu_cl_t *g) {
    if (!g || !g->ReleaseRecordingQCOM) return;
    for (uint32_t i = 0u; i <= Q4_GPU_REC_CACHE_MAX; i++) {
        if (g->rec_cache[i]) {
            (void)g->ReleaseRecordingQCOM(g->rec_cache[i]);
            g->rec_cache[i] = NULL;
        }
    }
}

static inline uint32_t gpu_align64_u32(uint32_t x) {
    return (x + 63u) & ~63u;
}

static void release_fitq_scratch(q4_tier2_gpu_cl_t *g) {
    if (!g) return;
    g->fitq_args_bound = false;
    if (g->d_fxin)   { g->ReleaseMemObject(g->d_fxin);   g->d_fxin   = NULL; }
    if (g->d_fmeta)  { g->ReleaseMemObject(g->d_fmeta);  g->d_fmeta  = NULL; }
    if (g->d_fxq)    { g->ReleaseMemObject(g->d_fxq);    g->d_fxq    = NULL; }
    if (g->d_fxsc)      { g->ReleaseMemObject(g->d_fxsc);      g->d_fxsc      = NULL; }
    if (g->d_fxsum)     { g->ReleaseMemObject(g->d_fxsum);     g->d_fxsum     = NULL; }
    if (g->d_fgu)       { g->ReleaseMemObject(g->d_fgu);       g->d_fgu       = NULL; }
    if (g->d_fgu_part)  { g->ReleaseMemObject(g->d_fgu_part);  g->d_fgu_part  = NULL; }
    if (g->d_fhq)       { g->ReleaseMemObject(g->d_fhq);       g->d_fhq       = NULL; }
    if (g->d_fhsc)      { g->ReleaseMemObject(g->d_fhsc);      g->d_fhsc      = NULL; }
    if (g->d_fhsum)     { g->ReleaseMemObject(g->d_fhsum);     g->d_fhsum     = NULL; }
    if (g->d_fdown_i32) { g->ReleaseMemObject(g->d_fdown_i32); g->d_fdown_i32 = NULL; }
    if (g->d_fypair)    { g->ReleaseMemObject(g->d_fypair);    g->d_fypair    = NULL; }
    if (g->d_fyout)     { g->ReleaseMemObject(g->d_fyout);     g->d_fyout     = NULL; }
    free(g->h_fmeta);         g->h_fmeta         = NULL;
    free(g->h_fgu_raw);       g->h_fgu_raw       = NULL;
    free(g->h_fgu_bkt);       g->h_fgu_bkt       = NULL;
    free(g->h_fpmeta);        g->h_fpmeta        = NULL;
    free(g->h_fdn_raw);       g->h_fdn_raw       = NULL;
    free(g->h_fdn_bkt);       g->h_fdn_bkt       = NULL;
    free(g->h_fxht);          g->h_fxht          = NULL;
    free(g->h_fxkeys);        g->h_fxkeys        = NULL;
    free(g->h_fyout);         g->h_fyout         = NULL;
    free(g->h_fitq_pair_tok); g->h_fitq_pair_tok = NULL;
    g->cap_fstrips = g->cap_fpairs = g->cap_fxslots = 0u;
    g->cap_fmeta = 0u;
}

static int ensure_fitq_scratch(q4_tier2_gpu_cl_t *g, uint32_t need_strips,
                               uint32_t need_pairs, uint32_t need_xslots) {
    if (!g->h_fexp_cache) {
        g->h_fexp_cache = (qcl_fitq_exp_cache_entry_t *)calloc(
            Q4_GPU_FITQ_EXP_CACHE_SIZE, sizeof(qcl_fitq_exp_cache_entry_t));
        if (!g->h_fexp_cache) return -1;
    }
    if (need_strips <= g->cap_fstrips && need_pairs <= g->cap_fpairs &&
        need_xslots <= g->cap_fxslots) return 0;
    release_fitq_scratch(g);
    uint32_t cs = (need_strips < 160u) ? 160u : need_strips;
    uint32_t cp = (need_pairs  < 512u) ? 512u : need_pairs;
    uint32_t cx = (need_xslots < 256u) ? 256u : need_xslots;
    const size_t csr_bytes = ((size_t)2u * Q4_MAX_BATCH_K + (size_t)cp) * sizeof(uint32_t);
    const size_t meta_cap  = (size_t)gpu_align64_u32(cx * (uint32_t)sizeof(qcl_fitq_quant_x_desc_t)) +
                             (size_t)gpu_align64_u32(2u * cs * (uint32_t)sizeof(qcl_fitq_gu_task_t)) +
                             (size_t)gpu_align64_u32(cp * (uint32_t)sizeof(qcl_fitq_pair_meta_t)) +
                             (size_t)gpu_align64_u32(cs * (uint32_t)sizeof(qcl_fitq_down_task_t)) +
                             (size_t)gpu_align64_u32((uint32_t)csr_bytes) + 256u;
    /* Wave-10F: Fast GPU-local READ_ONLY / WRITE_ONLY buffers (no ALLOC_HOST_PTR regression!) */
    qcl_int err = QCL_SUCCESS;
    g->d_fxin      = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY,  (size_t)Q4_MAX_BATCH_K * Q4_GPU_DIM * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fmeta     = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY,  meta_cap, NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fxq       = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cx * Q4_GPU_DIM, NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fxsc      = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cx * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fxsum     = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cx * sizeof(int32_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fgu       = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * 1024u * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fgu_part  = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * 4096u * sizeof(int32_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fhq       = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * 512u, NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fhsc      = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fhsum     = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * sizeof(int32_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fdown_i32 = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * Q4_GPU_DIM * sizeof(int32_t), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fypair    = g->CreateBuffer(g->ctx, QCL_MEM_READ_WRITE, (size_t)cp * Q4_GPU_DIM * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;
    g->d_fyout     = g->CreateBuffer(g->ctx, QCL_MEM_WRITE_ONLY, (size_t)Q4_MAX_BATCH_K * Q4_GPU_DIM * sizeof(float), NULL, &err);
    if (err != QCL_SUCCESS) goto fail;

    g->h_fmeta         = (uint8_t *)malloc(meta_cap);
    g->h_fgu_raw       = (qcl_fitq_gu_task_t *)malloc((size_t)2u * cs * sizeof(qcl_fitq_gu_task_t));
    g->h_fgu_bkt       = (uint8_t *)malloc((size_t)2u * cs);
    g->h_fpmeta        = (qcl_fitq_pair_meta_t *)malloc((size_t)cp * sizeof(qcl_fitq_pair_meta_t));
    g->h_fdn_raw       = (qcl_fitq_down_task_t *)malloc((size_t)cs * sizeof(qcl_fitq_down_task_t));
    g->h_fdn_bkt       = (uint8_t *)malloc((size_t)cs);
    g->h_fxht          = (int32_t *)malloc((size_t)Q4_GPU_FITQ_XHT_SIZE * sizeof(int32_t));
    g->h_fxkeys        = (fxslot_key_t *)calloc((size_t)cx, sizeof(fxslot_key_t));
    g->h_fyout         = (float *)malloc((size_t)Q4_MAX_BATCH_K * Q4_GPU_DIM * sizeof(float));
    g->h_fitq_pair_tok = (uint16_t *)malloc((size_t)cp * sizeof(uint16_t));
    if (!g->h_fmeta || !g->h_fgu_raw || !g->h_fgu_bkt ||
        !g->h_fpmeta || !g->h_fdn_raw || !g->h_fdn_bkt ||
        !g->h_fxht || !g->h_fxkeys || !g->h_fyout || !g->h_fitq_pair_tok) goto fail;

    g->cap_fstrips = cs;
    g->cap_fpairs  = cp;
    g->cap_fxslots = cx;
    g->cap_fmeta   = meta_cap;
    g->fitq_args_bound = false;
    return 0;
fail:
    release_fitq_scratch(g);
    return -1;
}

static void release_scratch(q4_tier2_gpu_cl_t *g) {
    release_recordings(g);
    release_fitq_scratch(g);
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

static int ensure_scratch(q4_tier2_gpu_cl_t *g, uint32_t need_pairs, uint32_t need_xslots) {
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

static void qcl_destroy_impl(void *impl);
static const q4_tier2_gpu_ops_t k_qcl_ops;

void *q4_tier2_gpu_cl_create_impl(uint32_t inter_dim, const char *opencl_so_path,
                                  bool verbose, const q4_tier2_gpu_ops_t **out_ops) {
    if (out_ops) *out_ops = NULL;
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

    q4_tier2_gpu_cl_t *g = (q4_tier2_gpu_cl_t *)calloc(1, sizeof(*g));
    if (!g) { dlclose(dl); return NULL; }
    g->dl_handle = dl;
    g->inter_dim = inter_dim;
    g->max_strip = q4_tier2_gpu_parse_max_strip(getenv("HARMONY_GPU_MAX_STRIP"));
    atomic_init(&g->stat_calls, 0ULL);
    atomic_init(&g->stat_experts, 0ULL);
    atomic_init(&g->stat_bytes, 0ULL);
    atomic_init(&g->stat_ns, 0ULL);
    atomic_init(&g->stat_prep_ns, 0ULL);
    atomic_init(&g->stat_gpu_ns, 0ULL);
    atomic_init(&g->stat_rb_ns, 0ULL);
    atomic_init(&g->stat_xslots_total, 0ULL);
    atomic_init(&g->stat_gu_tasks_total, 0ULL);
    atomic_init(&g->stat_gu_t2_tasks, 0ULL);
    atomic_init(&g->stat_exp_cache_hits, 0ULL);
    atomic_init(&g->stat_exp_cache_misses, 0ULL);
    for (uint32_t pk = 0u; pk < Q4_GPU_PROF_STAGES; pk++) {
        atomic_init(&g->stat_prof_ns[pk], 0ULL);
    }
    atomic_init(&g->stat_prof_submit_ns, 0ULL);
    atomic_init(&g->stat_prof_gap_ns, 0ULL);
    atomic_init(&g->stat_fallbacks, 0ULL);

    #define LOAD_SYM(NAME) do { \
        void *_sym = dlsym(dl, "cl" #NAME); \
        if (!_sym) { qcl_destroy_impl(g); return NULL; } \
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
        qcl_destroy_impl(g); return NULL;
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
        qcl_destroy_impl(g); return NULL;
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
    bool has_rec_ext     = false;
    bool has_dp4a_ext    = false;
    bool has_qcom_sg_ext = false;
    bool has_perf_ext    = false;
    bool has_prio_ext    = false;
    bool is_qcom_dev     = (strstr(g->dev_name, "QUALCOMM") != NULL ||
                            strstr(g->dev_name, "Adreno")   != NULL);
    if (g->GetDeviceInfo(dev, QCL_DEVICE_EXTENSIONS, 0u, NULL, &ext_sz) == QCL_SUCCESS && ext_sz > 0u && ext_sz < 65536u) {
        char *exts = (char *)calloc(1, ext_sz + 1u);
        if (exts) {
            if (g->GetDeviceInfo(dev, QCL_DEVICE_EXTENSIONS, ext_sz, exts, NULL) == QCL_SUCCESS) {
                if (strstr(exts, "cl_qcom_") != NULL) is_qcom_dev = true;
                if (strstr(exts, "cl_qcom_perf_hint") != NULL)     has_perf_ext = true;
                if (strstr(exts, "cl_qcom_priority_hint") != NULL) has_prio_ext = true;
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

    /* Wave-10E: Pin Adreno DVFS clock + KGSL priority via Qualcomm context hints
     * with clean fallback ladder: (perf+prio) -> (perf) -> (prio) -> (NULL) */
    const bool try_perf = (has_perf_ext || is_qcom_dev);
    const bool try_prio = (has_prio_ext || is_qcom_dev);
    if (try_perf && try_prio) {
        const intptr_t props_both[] = {
            QCL_CONTEXT_PLATFORM,           (intptr_t)active_plat,
            QCL_CONTEXT_PERF_HINT_QCOM,     (intptr_t)QCL_PERF_HINT_HIGH_QCOM,
            QCL_CONTEXT_PRIORITY_HINT_QCOM, (intptr_t)QCL_PRIORITY_HINT_HIGH_QCOM,
            0
        };
        g->ctx = g->CreateContext(props_both, 1u, &dev, NULL, NULL, &err);
        if (g->ctx && err == QCL_SUCCESS) {
            g->perf_hint_high = true;
            g->prio_hint_high = true;
        } else if (g->ctx) {
            (void)g->ReleaseContext(g->ctx);
            g->ctx = NULL;
        }
    }
    if (!g->ctx && try_perf) {
        const intptr_t props_perf[] = {
            QCL_CONTEXT_PLATFORM,       (intptr_t)active_plat,
            QCL_CONTEXT_PERF_HINT_QCOM, (intptr_t)QCL_PERF_HINT_HIGH_QCOM,
            0
        };
        g->ctx = g->CreateContext(props_perf, 1u, &dev, NULL, NULL, &err);
        if (g->ctx && err == QCL_SUCCESS) {
            g->perf_hint_high = true;
        } else if (g->ctx) {
            (void)g->ReleaseContext(g->ctx);
            g->ctx = NULL;
        }
    }
    if (!g->ctx && try_prio) {
        const intptr_t props_prio[] = {
            QCL_CONTEXT_PLATFORM,           (intptr_t)active_plat,
            QCL_CONTEXT_PRIORITY_HINT_QCOM, (intptr_t)QCL_PRIORITY_HINT_HIGH_QCOM,
            0
        };
        g->ctx = g->CreateContext(props_prio, 1u, &dev, NULL, NULL, &err);
        if (g->ctx && err == QCL_SUCCESS) {
            g->prio_hint_high = true;
        } else if (g->ctx) {
            (void)g->ReleaseContext(g->ctx);
            g->ctx = NULL;
        }
    }
    if (!g->ctx) {
        g->ctx = g->CreateContext(NULL, 1u, &dev, NULL, NULL, &err);
    }
    if (!g->ctx || err != QCL_SUCCESS) { gpu_pin_fast_cores_end(&ctx_aff); qcl_destroy_impl(g); return NULL; }

    /* Wave-10E: Opt-in zero-overhead OpenCL hardware event profiler (HARMONY_GPU_PROF=1) */
    const char *prof_env = getenv("HARMONY_GPU_PROF");
    if (prof_env && strcmp(prof_env, "1") == 0) {
        void *s_prof = dlsym(dl, "clGetEventProfilingInfo");
        void *s_rel  = dlsym(dl, "clReleaseEvent");
        if (s_prof && s_rel) {
            memcpy(&g->GetEventProfilingInfo, &s_prof, sizeof(s_prof));
            memcpy(&g->ReleaseEvent,          &s_rel,  sizeof(s_rel));
            g->prof_enabled = true;
        }
    }
    qcl_command_queue_properties qprops = g->prof_enabled ? QCL_QUEUE_PROFILING_ENABLE : 0ULL;
    g->queue = g->CreateCommandQueue(g->ctx, dev, qprops, &err);
    if ((!g->queue || err != QCL_SUCCESS) && qprops != 0ULL) {
        if (g->queue) { (void)g->ReleaseCommandQueue(g->queue); g->queue = NULL; }
        g->prof_enabled = false;
        g->queue = g->CreateCommandQueue(g->ctx, dev, 0ULL, &err);
    }
    if (!g->queue || err != QCL_SUCCESS) { gpu_pin_fast_cores_end(&ctx_aff); qcl_destroy_impl(g); return NULL; }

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
    if (!g->prog || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }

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
        snprintf(opts, sizeof(opts), "-cl-std=CL3.0 -cl-mad-enable -DQ4_CL_DP4A=1 %s %s",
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
            if (!g->prog || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }
        }
        snprintf(opts, sizeof(opts), "-cl-std=CL1.2 -cl-mad-enable -DQ4_CL_QCOM_SG=1 %s", base_defs);
        err = g->BuildProgram(g->prog, 1u, &dev, opts, NULL, NULL);
        if (err == QCL_SUCCESS) {
            built_sg64 = true;
        }
    }
    if (err != QCL_SUCCESS) {
        if (has_dp4a_ext || has_qcom_sg_ext) {
            (void)g->ReleaseProgram(g->prog);
            g->prog = g->CreateProgramWithSource(g->ctx, 1u, &src_ptr, &src_len, &err);
            if (!g->prog || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }
        }
        snprintf(opts, sizeof(opts), "-cl-std=CL1.2 -cl-mad-enable %s", base_defs);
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
        qcl_destroy_impl(g);
        return NULL;
    }

    g->k_gate_up      = g->CreateKernel(g->prog, "t2_gate_up_swiglu", &err);
    if (!g->k_gate_up || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }
    g->k_fwht_quant_h = g->CreateKernel(g->prog, "t2_fwht_quant_h", &err);
    if (!g->k_fwht_quant_h || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }
    g->k_down         = g->CreateKernel(g->prog, "t2_down_weighted", &err);
    if (!g->k_down || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }

    g->dummy_chunk = g->CreateBuffer(g->ctx, QCL_MEM_READ_ONLY, 64u, NULL, &err);
    if (!g->dummy_chunk || err != QCL_SUCCESS) { qcl_destroy_impl(g); return NULL; }

    /* Wave-10B V5: build lean FITQ_TILE32 OpenCL DP4A program (explicitly record & log build mode!) */
    {
        const char *fsrc = k_t2_fitq_opencl_src;
        size_t flen = sizeof(k_t2_fitq_opencl_src) - 1u;
        qcl_int ferr = QCL_SUCCESS;
        g->prog_fitq = g->CreateProgramWithSource(g->ctx, 1u, &fsrc, &flen, &ferr);
        if (g->prog_fitq && ferr == QCL_SUCCESS) {
            ferr = -1;
            if (has_dp4a_ext) {
                const char *fopts = has_qcom_sg_ext
                    ? "-cl-std=CL3.0 -cl-mad-enable -DQ4_CL_DP4A=1 -DQ4_CL_QCOM_SG=1"
                    : "-cl-std=CL3.0 -cl-mad-enable -DQ4_CL_DP4A=1";
                ferr = g->BuildProgram(g->prog_fitq, 1u, &dev, fopts, NULL, NULL);
                if (ferr == QCL_SUCCESS) {
                    g->fitq_dp4a = true;
                    g->fitq_sg   = has_qcom_sg_ext;
                } else {
                    if (verbose) {
                        size_t lsz = 0u;
                        (void)g->GetProgramBuildInfo(g->prog_fitq, dev, QCL_PROGRAM_BUILD_LOG, 0u, NULL, &lsz);
                        char *log = lsz ? (char *)calloc(1, lsz + 1u) : NULL;
                        if (log) {
                            (void)g->GetProgramBuildInfo(g->prog_fitq, dev, QCL_PROGRAM_BUILD_LOG, lsz, log, NULL);
                            fprintf(stderr, "[q4-npu] tier2_gpu FITQ32 CL3.0 (%s) build err=%d:\n%s\n",
                                    fopts, (int)ferr, log);
                            free(log);
                        }
                    }
                    if (has_qcom_sg_ext) {
                        (void)g->ReleaseProgram(g->prog_fitq);
                        g->prog_fitq = g->CreateProgramWithSource(g->ctx, 1u, &fsrc, &flen, &ferr);
                        if (g->prog_fitq) {
                            ferr = g->BuildProgram(g->prog_fitq, 1u, &dev,
                                                   "-cl-std=CL3.0 -cl-mad-enable -DQ4_CL_DP4A=1", NULL, NULL);
                            if (ferr == QCL_SUCCESS) {
                                g->fitq_dp4a = true;
                                g->fitq_sg   = false;
                            }
                        }
                    }
                }
            }
            if (ferr != QCL_SUCCESS && has_qcom_sg_ext) {
                if (has_dp4a_ext && g->prog_fitq) {
                    (void)g->ReleaseProgram(g->prog_fitq);
                    g->prog_fitq = g->CreateProgramWithSource(g->ctx, 1u, &fsrc, &flen, &ferr);
                }
                if (g->prog_fitq) {
                    ferr = g->BuildProgram(g->prog_fitq, 1u, &dev, "-cl-std=CL1.2 -cl-mad-enable -DQ4_CL_QCOM_SG=1", NULL, NULL);
                    if (ferr == QCL_SUCCESS) { g->fitq_dp4a = false; g->fitq_sg = true; }
                }
            }
            if (ferr != QCL_SUCCESS) {
                if (g->prog_fitq && (has_dp4a_ext || has_qcom_sg_ext)) {
                    (void)g->ReleaseProgram(g->prog_fitq);
                    g->prog_fitq = g->CreateProgramWithSource(g->ctx, 1u, &fsrc, &flen, &ferr);
                }
                if (g->prog_fitq) {
                    ferr = g->BuildProgram(g->prog_fitq, 1u, &dev, "-cl-std=CL1.2 -cl-mad-enable", NULL, NULL);
                    if (ferr == QCL_SUCCESS) { g->fitq_dp4a = false; g->fitq_sg = false; }
                }
            }
            if (ferr == QCL_SUCCESS && g->prog_fitq) {
                static const char *const kGuT2Names[4] = {
                    "t2_fitq_gu_t2_nt1", "t2_fitq_gu_t2_nt2",
                    "t2_fitq_gu_t2_nt3", "t2_fitq_gu_t2_nt4"
                };
                static const char *const kDnT2Names[4] = {
                    "t2_fitq_down_t2_nt1", "t2_fitq_down_t2_nt2",
                    "t2_fitq_down_t2_nt3", "t2_fitq_down_t2_nt4"
                };
                g->k_fitq_quant_x = g->CreateKernel(g->prog_fitq, "t2_fitq_quant_x", &ferr);
                for (int ni = 0; ni < 4 && ferr == QCL_SUCCESS; ni++) {
                    g->k_fitq_gu_t2[ni] = g->CreateKernel(g->prog_fitq, kGuT2Names[ni], &ferr);
                }
                g->k_fitq_gu_gen        = (ferr == QCL_SUCCESS) ? g->CreateKernel(g->prog_fitq, "t2_fitq_gu_gen", &ferr) : NULL;
                g->k_fitq_swiglu_quant  = (ferr == QCL_SUCCESS) ? g->CreateKernel(g->prog_fitq, "t2_fitq_swiglu_quant", &ferr) : NULL;
                for (int ni = 0; ni < 4 && ferr == QCL_SUCCESS; ni++) {
                    g->k_fitq_down_t2[ni] = g->CreateKernel(g->prog_fitq, kDnT2Names[ni], &ferr);
                }
                g->k_fitq_down_gen      = (ferr == QCL_SUCCESS) ? g->CreateKernel(g->prog_fitq, "t2_fitq_down_gen", &ferr) : NULL;
                g->k_fitq_down_epilogue = (ferr == QCL_SUCCESS) ? g->CreateKernel(g->prog_fitq, "t2_fitq_down_epilogue", &ferr) : NULL;
                g->k_fitq_reduce_y      = (ferr == QCL_SUCCESS) ? g->CreateKernel(g->prog_fitq, "t2_fitq_reduce_y", &ferr) : NULL;
                if (g->k_fitq_quant_x &&
                    g->k_fitq_gu_t2[0] && g->k_fitq_gu_t2[1] && g->k_fitq_gu_t2[2] && g->k_fitq_gu_t2[3] &&
                    g->k_fitq_gu_gen && g->k_fitq_swiglu_quant &&
                    g->k_fitq_down_t2[0] && g->k_fitq_down_t2[1] && g->k_fitq_down_t2[2] && g->k_fitq_down_t2[3] &&
                    g->k_fitq_down_gen && g->k_fitq_down_epilogue && g->k_fitq_reduce_y &&
                    ferr == QCL_SUCCESS) {
                    g->fitq_ready = true;
                }
            } else if (verbose && g->prog_fitq) {
                size_t lsz = 0u;
                (void)g->GetProgramBuildInfo(g->prog_fitq, dev, QCL_PROGRAM_BUILD_LOG, 0u, NULL, &lsz);
                char *log = lsz ? (char *)calloc(1, lsz + 1u) : NULL;
                if (log) {
                    (void)g->GetProgramBuildInfo(g->prog_fitq, dev, QCL_PROGRAM_BUILD_LOG, lsz, log, NULL);
                    fprintf(stderr, "[q4-npu] tier2_gpu FITQ32 OpenCL build err=%d:\n%s\n", (int)ferr, log);
                    free(log);
                }
            }
        }
    }

    if (verbose) {
        fprintf(stderr, "[q4-npu] tier2_gpu: initialized backend=opencl-3.0 device='%s' (inter=%u, strip=%u, perf=%s, prio=%s, prof=%s, recordable_q=%s, dp4a=%s, sg64=%s, fitq32=%s, fitq_dp4a=%s, fitq_sg=%s)\n",
                g->dev_name[0] ? g->dev_name : "unknown-gpu", g->inter_dim, g->max_strip,
                g->perf_hint_high ? "high" : "def",
                g->prio_hint_high ? "high" : "def",
                g->prof_enabled ? "on" : "off",
                g->rec_enabled ? "yes" : "no",
                built_dp4a ? "yes" : "no",
                built_sg64 ? "yes" : "no",
                g->fitq_ready ? "yes" : "no",
                g->fitq_dp4a ? "yes" : "no",
                g->fitq_sg ? "yes" : "no");
    }
    if (out_ops) *out_ops = &k_qcl_ops;
    return g;
}

static void gpu_release_inflight_events(q4_tier2_gpu_cl_t *g) {
    if (!g) return;
    for (uint32_t k = 0u; k < Q4_GPU_PROF_STAGES; k++) {
        if (g->inflight_ev[k]) {
            if (g->ReleaseEvent) (void)g->ReleaseEvent(g->inflight_ev[k]);
            g->inflight_ev[k] = NULL;
        }
    }
}

static void gpu_harvest_fitq_prof_events(q4_tier2_gpu_cl_t *g) {
    if (!g || !g->GetEventProfilingInfo || !g->ReleaseEvent) {
        gpu_release_inflight_events(g);
        return;
    }
    bool have_first = false;
    qcl_ulong first_queued = 0ULL;
    qcl_ulong first_start  = 0ULL;
    qcl_ulong last_end     = 0ULL;
    uint64_t  sum_exec     = 0ULL;
    for (uint32_t k = 0u; k < Q4_GPU_PROF_STAGES; k++) {
        qcl_event ev = g->inflight_ev[k];
        if (!ev) continue;
        g->inflight_ev[k] = NULL;
        qcl_ulong tq = 0ULL, ts = 0ULL, te = 0ULL;
        qcl_int e1 = g->GetEventProfilingInfo(ev, QCL_PROFILING_COMMAND_QUEUED, sizeof(tq), &tq, NULL);
        qcl_int e2 = g->GetEventProfilingInfo(ev, QCL_PROFILING_COMMAND_START,  sizeof(ts), &ts, NULL);
        qcl_int e3 = g->GetEventProfilingInfo(ev, QCL_PROFILING_COMMAND_END,    sizeof(te), &te, NULL);
        (void)g->ReleaseEvent(ev);
        if (e1 == QCL_SUCCESS && e2 == QCL_SUCCESS && e3 == QCL_SUCCESS && te >= ts) {
            uint64_t dur = (uint64_t)(te - ts);
            atomic_fetch_add_explicit(&g->stat_prof_ns[k], dur, memory_order_relaxed);
            sum_exec += dur;
            if (!have_first) {
                have_first   = true;
                first_queued = tq;
                first_start  = ts;
                last_end     = te;
            } else {
                if (tq < first_queued) first_queued = tq;
                if (ts < first_start)  first_start  = ts;
                if (te > last_end)     last_end     = te;
            }
        }
    }
    if (have_first) {
        if (first_start >= first_queued) {
            atomic_fetch_add_explicit(&g->stat_prof_submit_ns,
                                      (uint64_t)(first_start - first_queued),
                                      memory_order_relaxed);
        }
        if (last_end >= first_start) {
            uint64_t span = (uint64_t)(last_end - first_start);
            uint64_t gap  = (span > sum_exec) ? (span - sum_exec) : 0ULL;
            atomic_fetch_add_explicit(&g->stat_prof_gap_ns, gap, memory_order_relaxed);
        }
    }
}

static void qcl_destroy_impl(void *impl) {
    q4_tier2_gpu_cl_t *g = (q4_tier2_gpu_cl_t *)impl;
    if (!g) return;
    if (g->queue && g->Finish) (void)g->Finish(g->queue);
    gpu_release_inflight_events(g);
    release_scratch(g);
    free(g->h_fexp_cache);
    g->h_fexp_cache = NULL;
    for (uint32_t i = 0; i < g->n_chunks; i++) {
        if (g->chunks[i].mem && g->ReleaseMemObject) {
            (void)g->ReleaseMemObject(g->chunks[i].mem);
        }
    }
    if (g->dummy_chunk && g->ReleaseMemObject)         (void)g->ReleaseMemObject(g->dummy_chunk);
    if (g->k_fitq_reduce_y && g->ReleaseKernel)        (void)g->ReleaseKernel(g->k_fitq_reduce_y);
    if (g->k_fitq_down_epilogue && g->ReleaseKernel)   (void)g->ReleaseKernel(g->k_fitq_down_epilogue);
    if (g->k_fitq_down_gen && g->ReleaseKernel)        (void)g->ReleaseKernel(g->k_fitq_down_gen);
    for (int ni = 0; ni < 4; ni++) {
        if (g->k_fitq_down_t2[ni] && g->ReleaseKernel) (void)g->ReleaseKernel(g->k_fitq_down_t2[ni]);
    }
    if (g->k_fitq_swiglu_quant && g->ReleaseKernel)    (void)g->ReleaseKernel(g->k_fitq_swiglu_quant);
    if (g->k_fitq_gu_gen && g->ReleaseKernel)          (void)g->ReleaseKernel(g->k_fitq_gu_gen);
    for (int ni = 0; ni < 4; ni++) {
        if (g->k_fitq_gu_t2[ni] && g->ReleaseKernel)   (void)g->ReleaseKernel(g->k_fitq_gu_t2[ni]);
    }
    if (g->k_fitq_quant_x && g->ReleaseKernel)         (void)g->ReleaseKernel(g->k_fitq_quant_x);
    if (g->prog_fitq && g->ReleaseProgram)             (void)g->ReleaseProgram(g->prog_fitq);
    if (g->k_down && g->ReleaseKernel)                 (void)g->ReleaseKernel(g->k_down);
    if (g->k_fwht_quant_h && g->ReleaseKernel)         (void)g->ReleaseKernel(g->k_fwht_quant_h);
    if (g->k_gate_up && g->ReleaseKernel)              (void)g->ReleaseKernel(g->k_gate_up);
    if (g->prog && g->ReleaseProgram)                  (void)g->ReleaseProgram(g->prog);
    if (g->rec_queue && g->ReleaseCommandQueue)        (void)g->ReleaseCommandQueue(g->rec_queue);
    if (g->queue && g->ReleaseCommandQueue)            (void)g->ReleaseCommandQueue(g->queue);
    if (g->ctx && g->ReleaseContext)                   (void)g->ReleaseContext(g->ctx);
    if (g->dl_handle)                                  (void)dlclose(g->dl_handle);
    free(g);
}

const char *q4_tier2_gpu_parse_slab_policy(const char *env_val) {
    if (!env_val || !env_val[0]) return "iocoh";
    if (strcmp(env_val, "wb") == 0)      return "wb";
    if (strcmp(env_val, "uc") == 0)      return "uc";
    if (strcmp(env_val, "hostptr") == 0) return "hostptr";
    return "iocoh";
}

uint32_t q4_tier2_gpu_parse_max_strip(const char *env_val) {
    if (!env_val || !env_val[0]) return Q4_GPU_FITQ_STRIP_MAX_T;
    if (strcmp(env_val, "1") == 0) return 1u;
    if (strcmp(env_val, "2") == 0) return 2u;
    if (strcmp(env_val, "3") == 0) return 3u;
    if (strcmp(env_val, "4") == 0) return 4u;
    return Q4_GPU_FITQ_STRIP_MAX_T;
}

static uint32_t qcl_register_chunks_impl(void *impl,
                                         const q4_rpc_chunk_desc_t *chunks,
                                         uint32_t num_chunks,
                                         bool verbose) {
    q4_tier2_gpu_cl_t *g = (q4_tier2_gpu_cl_t *)impl;
    if (!g || !chunks || num_chunks == 0u) return 0u;
    const char *req_pol = q4_tier2_gpu_parse_slab_policy(getenv("HARMONY_GPU_SLAB_POLICY"));
    qcl_uint ion_pols[3];
    uint8_t  ion_tags[3];
    int      n_ion_pol = 0;
    if (strcmp(req_pol, "wb") == 0) {
        ion_pols[0] = QCL_MEM_HOST_WRITEBACK_QCOM;  ion_tags[0] = 2u; n_ion_pol = 1;
    } else if (strcmp(req_pol, "uc") == 0) {
        ion_pols[0] = QCL_MEM_HOST_UNCACHED_QCOM;   ion_tags[0] = 3u; n_ion_pol = 1;
    } else if (strcmp(req_pol, "hostptr") == 0) {
        n_ion_pol = 0;
    } else {
        /* Default "iocoh": #25/#62 verified SM8850 zero-copy ION DMA-BUF policy ladder */
        ion_pols[0] = QCL_MEM_HOST_IOCOHERENT_QCOM; ion_tags[0] = 1u;
        ion_pols[1] = QCL_MEM_HOST_WRITEBACK_QCOM;  ion_tags[1] = 2u;
        ion_pols[2] = QCL_MEM_HOST_UNCACHED_QCOM;   ion_tags[2] = 3u;
        n_ion_pol = 3;
    }

    uint32_t added = 0u, ion_cnt = 0u, iocoh_cnt = 0u;
    for (uint32_t i = 0; i < num_chunks && g->n_chunks < Q4_GPU_MAX_CHUNKS; i++) {
        const q4_rpc_chunk_desc_t *cd = &chunks[i];
        if (!cd->host_ptr || cd->size_bytes == 0u) continue;
        qcl_mem mem = NULL;
        bool is_ion = false;
        uint8_t bound_tag = 0u;
        qcl_int err = -1;
        if (cd->dmabuf_fd >= 0 && n_ion_pol > 0) {
            for (int pi = 0; pi < n_ion_pol && !mem; pi++) {
                qcl_ion_host_ptr_t hp;
                memset(&hp, 0, sizeof(hp));
                hp.ext_host_ptr.allocation_type   = QCL_MEM_ION_HOST_PTR_QCOM;
                hp.ext_host_ptr.host_cache_policy = ion_pols[pi];
                hp.filedesc = cd->dmabuf_fd;
                hp.hostptr  = (void *)cd->host_ptr;
                mem = g->CreateBuffer(g->ctx,
                                      QCL_MEM_READ_ONLY | QCL_MEM_USE_HOST_PTR | QCL_MEM_EXT_HOST_PTR_QCOM,
                                      cd->size_bytes, &hp, &err);
                if (mem && err == QCL_SUCCESS) {
                    is_ion = true;
                    bound_tag = ion_tags[pi];
                    break;
                }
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
            bound_tag = 0u;
        }
        qcl_chunk_reg_t *cr = &g->chunks[g->n_chunks++];
        cr->host_ptr   = cd->host_ptr;
        cr->size_bytes = cd->size_bytes;
        cr->dmabuf_fd  = cd->dmabuf_fd;
        cr->mem        = mem;
        cr->is_ion_zc  = is_ion;
        cr->cache_pol  = bound_tag;
        if (is_ion) ion_cnt++;
        if (bound_tag == 1u) iocoh_cnt++;
        added++;
    }
    if (added > 0u) {
        release_recordings(g);
        g->fitq_args_bound = false;
        if (g->h_fexp_cache) {
            memset(g->h_fexp_cache, 0,
                   (size_t)Q4_GPU_FITQ_EXP_CACHE_SIZE * sizeof(qcl_fitq_exp_cache_entry_t));
        }
    }
    uint32_t tot_ion = 0u, tot_iocoh = 0u, tot_wb = 0u, tot_uc = 0u, tot_hp = 0u;
    for (uint32_t i = 0u; i < g->n_chunks; i++) {
        if (g->chunks[i].is_ion_zc) tot_ion++;
        switch (g->chunks[i].cache_pol) {
            case 1u: tot_iocoh++; break;
            case 2u: tot_wb++;    break;
            case 3u: tot_uc++;    break;
            default: tot_hp++;    break;
        }
    }
    g->zero_copy_active  = (tot_ion > 0u);
    g->iocoherent_active = (g->n_chunks > 0u && tot_iocoh == g->n_chunks);
    const char *act_pol  = "none";
    if (g->n_chunks > 0u) {
        if (tot_iocoh == g->n_chunks)      act_pol = "iocoh";
        else if (tot_wb == g->n_chunks)    act_pol = "wb";
        else if (tot_uc == g->n_chunks)    act_pol = "uc";
        else if (tot_hp == g->n_chunks)    act_pol = "hostptr";
        else                               act_pol = "mixed";
    }
    snprintf(g->slab_policy, sizeof(g->slab_policy), "%s", act_pol);
    if (verbose && added > 0u) {
        fprintf(stderr, "[q4-npu] tier2_gpu: registered %u/%u Tier-2 slabs (%u ION zero-copy, %u IOCOHERENT, slab_pol=%s, req=%s)\n",
                added, num_chunks, ion_cnt, iocoh_cnt, g->slab_policy, req_pol);
    }
    return added;
}

static bool qcl_is_iocoherent_impl(const void *impl) {
    const q4_tier2_gpu_cl_t *g = (const q4_tier2_gpu_cl_t *)impl;
    return g && g->iocoherent_active;
}

static int bind_chunk_args(q4_tier2_gpu_cl_t *g, qcl_kernel k) {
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

/* ---- Wave-10E V5: FITQ_TILE32 128-bit in_signs Hash, Header Validation & Parity Ref ---- */
void q4_tier2_gpu_hash128(const uint8_t *p, size_t n, uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t h1 = 0xCBF29CE484222325ULL ^ ((uint64_t)n * 0x9E3779B97F4A7C15ULL);
    uint64_t h2 = 0x84222325CBF29CE4ULL ^ ((uint64_t)n * 0xBF58476D1CE4E5B9ULL);
    if (p && n > 0u) {
        size_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            uint64_t v = 0ULL;
            memcpy(&v, p + i, 8u);
            h1 ^= v;
            h1 *= 0x100000001B3ULL;
            h1 ^= (h1 >> 33);
            h2 += v ^ (h1 >> 17);
            h2 = (h2 << 27) | (h2 >> 37);
            h2 *= 0x94D049BB133111EBULL;
        }
        for (; i < n; i++) {
            uint64_t v = (uint64_t)p[i];
            h1 ^= v;
            h1 *= 0x100000001B3ULL;
            h2 ^= (v + 0x9E3779B97F4A7C15ULL);
            h2 *= 0x94D049BB133111EBULL;
        }
    }
    h1 ^= h2 >> 29; h1 *= 0xFF51AFD7ED558CCDULL; h1 ^= h1 >> 33;
    h2 ^= h1 >> 31; h2 *= 0xC4CEB9FE1A85EC53ULL; h2 ^= h2 >> 33;
    if (out_lo) *out_lo = h1;
    if (out_hi) *out_hi = h2;
}

static inline float gpu_fitq_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp5 = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    if (exp5 == 0x1Fu) {
        uint32_t u = sign | 0x7F800000u | (man << 13);
        float f; memcpy(&f, &u, 4); return f;
    }
    if (exp5 == 0u) {
        if (man == 0u) { float f; memcpy(&f, &sign, 4); return f; }
        uint32_t su = 0x33800000u;
        float sf; memcpy(&sf, &su, 4);
        float mag = (float)man * sf;
        return sign ? -mag : mag;
    }
    uint32_t u = sign | ((exp5 + 112u) << 23) | (man << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static int gpu_fitq_read_validate_hdr(const uint8_t *mat_base, uint32_t mat_max_bytes,
                                      uint32_t exp_rows, uint32_t exp_cols,
                                      q4_fitq_mat_hdr_t *hdr) {
    if (!mat_base || mat_max_bytes < 128u || !hdr) return -1;
    memcpy(hdr, mat_base, sizeof(*hdr));
    if (hdr->magic != Q4_FITQ_MAT_MAGIC) return -1;
    const uint32_t nw = fitq_tile_words((int)hdr->code_id);
    if (nw == 0u) return -1;
    if (hdr->n_rows != exp_rows || hdr->n_cols != exp_cols) return -1;
    if (hdr->rot_in > 512u || hdr->rot_out > 512u) return -1;
    if (hdr->rot_in > 1u && ((hdr->rot_in & (hdr->rot_in - 1u)) != 0u || (exp_cols % hdr->rot_in) != 0u)) return -1;
    if (hdr->rot_out > 1u && ((hdr->rot_out & (hdr->rot_out - 1u)) != 0u || (512u % hdr->rot_out) != 0u)) return -1;
    const uint64_t tile_bytes = (uint64_t)(exp_rows >> 9) * (uint64_t)(exp_cols >> 4) * (uint64_t)nw * 128ULL;
    const uint64_t srow_bytes = (uint64_t)exp_rows * 2ULL;
    if (hdr->tiles_off < 128u || (hdr->tiles_off & 127u) != 0u ||
        (uint64_t)hdr->tiles_off + tile_bytes > (uint64_t)mat_max_bytes) return -1;
    if (hdr->srow_off < 128u || (hdr->srow_off & 127u) != 0u ||
        (uint64_t)hdr->srow_off + srow_bytes > (uint64_t)mat_max_bytes) return -1;
    if (hdr->flags & Q4_FITQ_FLAG_IN_SIGNS) {
        if (hdr->insign_off < 128u || (hdr->insign_off & 127u) != 0u ||
            (uint64_t)hdr->insign_off + (exp_cols >> 3) > (uint64_t)mat_max_bytes) return -1;
    }
    if (hdr->flags & Q4_FITQ_FLAG_OUT_SIGNS) {
        if (hdr->outsign_off < 128u || (hdr->outsign_off & 127u) != 0u ||
            (uint64_t)hdr->outsign_off + (exp_rows >> 3) > (uint64_t)mat_max_bytes) return -1;
    }
    return 0;
}

static void gpu_fitq_apply_signs(float *x, const uint8_t *bits, uint32_t n) {
    if (!bits) return;
    uint32_t *xu = (uint32_t *)(void *)x;
    for (uint32_t i = 0u; i < n; i++) {
        if ((bits[i >> 3] >> (i & 7u)) & 1u) xu[i] ^= 0x80000000u;
    }
}

static void gpu_fitq_fwht_inplace(float *x, uint32_t n_elems, uint32_t blk) {
    if (blk <= 1u || (blk & (blk - 1u)) != 0u || (n_elems % blk) != 0u) return;
    const float inv = (blk == 512u) ? 0.04419417382415922f
                    : ((blk == 128u) ? 0.08838834764831845f : (1.0f / sqrtf((float)blk)));
    const uint32_t n_blocks = n_elems / blk;
    for (uint32_t b = 0u; b < n_blocks; b++) {
        float *p = x + (size_t)b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; j++) {
                    float u = p[i + j];
                    float v = p[i + j + h];
                    p[i + j]     = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; i++) p[i] *= inv;
    }
}

static void gpu_fitq_quant_i8_sum(const float *x, uint32_t K,
                                  int8_t *q_out, float *sc_out, int32_t *sum_out) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < K; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        memset(q_out, 0, K);
        *sc_out  = 0.0f;
        *sum_out = 0;
        return;
    }
    const float sc  = amax * (1.0f / 127.0f);
    const float inv = 127.0f / amax;
    int32_t sum = 0;
    for (uint32_t i = 0u; i < K; i++) {
        float s = x[i] * inv;
        if (!isfinite(s)) s = 0.0f;
        if (s > 127.0f) s = 127.0f;
        if (s < -127.0f) s = -127.0f;
        int32_t q = (int32_t)nearbyintf(s);
        if (q >  127) q =  127;
        if (q < -127) q = -127;
        q_out[i] = (int8_t)q;
        sum += q;
    }
    *sc_out  = sc;
    *sum_out = sum;
}

/* O(1) open-address hash lookup/insert for Stage-0 GPU xslot deduplication (0 cold slab reads!) */
static uint32_t gpu_fitq_alloc_xslot_o1(int32_t *xht,
                                        fxslot_key_t *keys,
                                        qcl_fitq_quant_x_desc_t *qdesc,
                                        uint32_t *io_nxs,
                                        uint32_t max_xs,
                                        uint32_t tok,
                                        uint16_t rot_in,
                                        uint8_t  has_signs,
                                        uint64_t sign_lo,
                                        uint64_t sign_hi,
                                        uint32_t chunk_idx,
                                        uint32_t insign_off) {
    const uint64_t hk = ((uint64_t)tok * 0x9E3779B97F4A7C15ULL) ^
                        ((uint64_t)rot_in << 32) ^ sign_lo ^ (sign_hi >> 1) ^ (uint64_t)has_signs;
    uint32_t idx = (uint32_t)(hk ^ (hk >> 32)) & (Q4_GPU_FITQ_XHT_SIZE - 1u);
    for (uint32_t probe = 0u; probe < Q4_GPU_FITQ_XHT_SIZE; probe++) {
        int32_t cur = xht[idx];
        if (cur < 0) {
            uint32_t n = *io_nxs;
            if (n >= max_xs) return UINT32_MAX;
            *io_nxs = n + 1u;
            xht[idx] = (int32_t)n;
            keys[n].tok         = tok;
            keys[n].rot_in      = rot_in;
            keys[n].has_signs   = has_signs;
            keys[n].sign_lo     = sign_lo;
            keys[n].sign_hi     = sign_hi;
            qdesc[n].tok        = tok;
            qdesc[n].chunk_idx  = has_signs ? chunk_idx : 0u;
            qdesc[n].insign_off = has_signs ? insign_off : 0xFFFFFFFFu;
            qdesc[n].rot_in     = rot_in;
            return n;
        }
        if ((uint32_t)cur >= *io_nxs || (uint32_t)cur >= max_xs) {
            return UINT32_MAX;
        }
        const fxslot_key_t *k = &keys[(uint32_t)cur];
        if (k->tok == tok && k->rot_in == rot_in &&
            k->has_signs == has_signs &&
            k->sign_lo == sign_lo && k->sign_hi == sign_hi) {
            return (uint32_t)cur;
        }
        idx = (idx + 1u) & (Q4_GPU_FITQ_XHT_SIZE - 1u);
    }
    return UINT32_MAX;
}

static uint32_t gpu_fitq_get_or_quant_xslot(fxslot_key_t *keys, uint32_t *io_nxs,
                                            uint32_t max_xs,
                                            const float *x_in, uint32_t tok,
                                            uint16_t rot_in, const uint8_t *in_signs,
                                            int8_t *h_xq, float *h_xsc, int32_t *h_xsum) {
    const uint8_t hs = in_signs ? 1u : 0u;
    uint64_t sh_lo = 0ULL, sh_hi = 0ULL;
    if (hs) q4_tier2_gpu_hash128(in_signs, 256u, &sh_lo, &sh_hi);
    const uint32_t n = *io_nxs;
    for (uint32_t i = 0u; i < n; i++) {
        if (keys[i].tok == tok && keys[i].rot_in == rot_in &&
            keys[i].has_signs == hs &&
            keys[i].sign_lo == sh_lo && keys[i].sign_hi == sh_hi) {
            return i;
        }
    }
    if (n >= max_xs) return UINT32_MAX;
    uint32_t slot = (*io_nxs)++;
    keys[slot].tok       = tok;
    keys[slot].rot_in    = rot_in;
    keys[slot].has_signs = hs;
    keys[slot].sign_lo   = sh_lo;
    keys[slot].sign_hi   = sh_hi;
    float xrot[Q4_GPU_DIM];
    memcpy(xrot, x_in + (size_t)tok * Q4_GPU_DIM, Q4_GPU_DIM * sizeof(float));
    if (hs) gpu_fitq_apply_signs(xrot, in_signs, Q4_GPU_DIM);
    if (rot_in > 1u) gpu_fitq_fwht_inplace(xrot, Q4_GPU_DIM, rot_in);
    gpu_fitq_quant_i8_sum(xrot, Q4_GPU_DIM,
                          h_xq + (size_t)slot * Q4_GPU_DIM,
                          &h_xsc[slot], &h_xsum[slot]);
    return slot;
}

/* Bind invariant chunk + scratch buffer args ONCE across all 14 FITQ32 kernels! */
static int bind_fitq_invariant_args(q4_tier2_gpu_cl_t *g) {
    const uint32_t zero_off = 0u;
    if (bind_chunk_args(g, g->k_fitq_quant_x) != 0 ||
        g->SetKernelArg(g->k_fitq_quant_x, 12, sizeof(qcl_mem), &g->d_fmeta) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_quant_x, 13, sizeof(qcl_mem), &g->d_fxin)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_quant_x, 14, sizeof(qcl_mem), &g->d_fxq)   != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_quant_x, 15, sizeof(qcl_mem), &g->d_fxsc)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_quant_x, 16, sizeof(qcl_mem), &g->d_fxsum) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_quant_x, 17, sizeof(uint32_t), &zero_off)  != QCL_SUCCESS) {
        return -1;
    }
    /* Stage-1a..d: pure-INT32 K_SPLIT=4 t2 Gate/Up (nt=1..4) */
    for (int ni = 0; ni < 4; ni++) {
        qcl_kernel k = g->k_fitq_gu_t2[ni];
        if (bind_chunk_args(g, k) != 0 ||
            g->SetKernelArg(k, 12, sizeof(qcl_mem), &g->d_fmeta)    != QCL_SUCCESS ||
            g->SetKernelArg(k, 13, sizeof(qcl_mem), &g->d_fxq)      != QCL_SUCCESS ||
            g->SetKernelArg(k, 14, sizeof(qcl_mem), &g->d_fgu_part) != QCL_SUCCESS) {
            return -1;
        }
    }
    /* Stage-1e: general t2p5/t3/t4 Gate/Up */
    if (bind_chunk_args(g, g->k_fitq_gu_gen) != 0 ||
        g->SetKernelArg(g->k_fitq_gu_gen, 12, sizeof(qcl_mem), &g->d_fmeta) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_gu_gen, 13, sizeof(qcl_mem), &g->d_fxq)   != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_gu_gen, 14, sizeof(qcl_mem), &g->d_fxsc)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_gu_gen, 15, sizeof(qcl_mem), &g->d_fxsum) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_gu_gen, 16, sizeof(qcl_mem), &g->d_fgu)   != QCL_SUCCESS) {
        return -1;
    }
    /* Stage-2: fused K_SPLIT=4 t2 Gate/Up epilogue + SwiGLU + down FWHT + RNE int8 */
    if (bind_chunk_args(g, g->k_fitq_swiglu_quant) != 0 ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 12, sizeof(qcl_mem), &g->d_fmeta)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 13, sizeof(qcl_mem), &g->d_fgu)      != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 14, sizeof(qcl_mem), &g->d_fgu_part) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 15, sizeof(qcl_mem), &g->d_fxsc)     != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 16, sizeof(qcl_mem), &g->d_fxsum)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 17, sizeof(qcl_mem), &g->d_fhq)      != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 18, sizeof(qcl_mem), &g->d_fhsc)     != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_swiglu_quant, 19, sizeof(qcl_mem), &g->d_fhsum)    != QCL_SUCCESS) {
        return -1;
    }
    /* Stage-3a..d: pure-INT32 4-band t2 Down (nt=1..4) */
    for (int ni = 0; ni < 4; ni++) {
        qcl_kernel k = g->k_fitq_down_t2[ni];
        if (bind_chunk_args(g, k) != 0 ||
            g->SetKernelArg(k, 12, sizeof(qcl_mem), &g->d_fmeta)     != QCL_SUCCESS ||
            g->SetKernelArg(k, 13, sizeof(qcl_mem), &g->d_fhq)       != QCL_SUCCESS ||
            g->SetKernelArg(k, 14, sizeof(qcl_mem), &g->d_fdown_i32) != QCL_SUCCESS) {
            return -1;
        }
    }
    /* Stage-3e: general t2p5/t3/t4 Down */
    if (bind_chunk_args(g, g->k_fitq_down_gen) != 0 ||
        g->SetKernelArg(g->k_fitq_down_gen, 12, sizeof(qcl_mem), &g->d_fmeta)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_gen, 13, sizeof(qcl_mem), &g->d_fhq)    != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_gen, 14, sizeof(qcl_mem), &g->d_fhsc)   != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_gen, 15, sizeof(qcl_mem), &g->d_fhsum)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_gen, 16, sizeof(qcl_mem), &g->d_fypair) != QCL_SUCCESS) {
        return -1;
    }
    /* Stage-3f: lean t2 Down epilogue */
    if (bind_chunk_args(g, g->k_fitq_down_epilogue) != 0 ||
        g->SetKernelArg(g->k_fitq_down_epilogue, 12, sizeof(qcl_mem), &g->d_fmeta)     != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_epilogue, 13, sizeof(qcl_mem), &g->d_fdown_i32) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_epilogue, 14, sizeof(qcl_mem), &g->d_fhsc)      != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_epilogue, 15, sizeof(qcl_mem), &g->d_fhsum)     != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_down_epilogue, 16, sizeof(qcl_mem), &g->d_fypair)    != QCL_SUCCESS) {
        return -1;
    }
    if (g->SetKernelArg(g->k_fitq_reduce_y, 0, sizeof(qcl_mem), &g->d_fypair) != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_reduce_y, 1, sizeof(qcl_mem), &g->d_fmeta)  != QCL_SUCCESS ||
        g->SetKernelArg(g->k_fitq_reduce_y, 2, sizeof(qcl_mem), &g->d_fyout)  != QCL_SUCCESS) {
        return -1;
    }
    g->fitq_args_bound = true;
    return 0;
}

static int gpu_submit_fitq_3d_bucket(q4_tier2_gpu_cl_t *g, qcl_kernel k,
                                     uint32_t off_arg_idx,
                                     uint32_t task_byte_off, uint32_t n_tasks,
                                     qcl_event *ev_out) {
    if (n_tasks == 0u) return 0;
    if (g->SetKernelArg(k, off_arg_idx, sizeof(uint32_t), &task_byte_off) != QCL_SUCCESS) return -1;
    const size_t gsz[3] = { (size_t)n_tasks * 32u, 4u, 4u };
    const size_t lsz[3] = { 32u, 4u, 1u };
    return (g->EnqueueNDRangeKernel(g->queue, k, 3u, NULL, gsz, lsz, 0, NULL, ev_out) == QCL_SUCCESS) ? 0 : -1;
}

static int gpu_submit_fitq_2d_bucket(q4_tier2_gpu_cl_t *g, qcl_kernel k,
                                     uint32_t off_arg_idx,
                                     uint32_t task_byte_off, uint32_t n_tasks,
                                     qcl_event *ev_out) {
    if (n_tasks == 0u) return 0;
    if (g->SetKernelArg(k, off_arg_idx, sizeof(uint32_t), &task_byte_off) != QCL_SUCCESS) return -1;
    const size_t gsz[2] = { (size_t)n_tasks * 32u, 4u };
    const size_t lsz[2] = { 32u, 4u };
    return (g->EnqueueNDRangeKernel(g->queue, k, 2u, NULL, gsz, lsz, 0, NULL, ev_out) == QCL_SUCCESS) ? 0 : -1;
}

static int gpu_submit_fitq_async(q4_tier2_gpu_cl_t *g,
                                 const float *x_in,
                                 const float *weights_in,
                                 uint32_t batch_k,
                                 const q4_tier2_job_t *jobs,
                                 uint32_t n_jobs) {
    if (!g || !g->fitq_ready || !x_in || !weights_in || !jobs ||
        n_jobs == 0u || batch_k == 0u || batch_k > Q4_MAX_BATCH_K) {
        return -1;
    }
    uint64_t t0 = q4_now_ns();
    const uint32_t max_strip = (g->max_strip >= 1u && g->max_strip <= Q4_GPU_FITQ_STRIP_MAX_T)
                             ? g->max_strip : Q4_GPU_FITQ_STRIP_MAX_T;

    /* 1. Count total active pairs & strips across full batch_k (1..64 via cw[]) */
    uint32_t total_pairs  = 0u;
    uint32_t total_strips = 0u;
    for (uint32_t ji = 0u; ji < n_jobs; ji++) {
        const q4_expert_desc_t *ed = jobs[ji].desc;
        if (!ed || ed->layout_mode != Q4_LAYOUT_HVX_FITQ32) return -1;
        const float *wr = weights_in + (size_t)jobs[ji].mb_entry_idx * batch_k;
        uint32_t nt = 0u;
        for (uint32_t t = 0u; t < batch_k; t++) {
            if (wr[t] != 0.0f) nt++;
        }
        if (nt > 0u) {
            total_pairs  += nt;
            total_strips += (nt + max_strip - 1u) / max_strip;
        }
    }
    if (total_pairs == 0u) {
        g->inflight_pairs     = 0u;
        g->inflight_experts   = 0u;
        g->inflight_batch_k   = batch_k;
        g->inflight_xslots    = 0u;
        g->inflight_bytes     = 0ULL;
        g->inflight_t0_ns     = t0;
        g->inflight_t_prep_ns = q4_now_ns();
        g->inflight_is_fitq   = true;
        g->has_inflight       = true;
        return 0;
    }
    if (total_pairs > Q4_GPU_FITQ_MAX_PAIRS || total_strips > Q4_GPU_FITQ_MAX_STRIPS) {
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    if (ensure_fitq_scratch(g, total_strips, total_pairs, Q4_GPU_FITQ_MAX_XSLOTS) != 0) {
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }

    /* Heap-backed scratch for 5-bucket partitioning [t2_nt1 | t2_nt2 | t2_nt3 | t2_nt4 | gen] (< 2 KiB stack!) */
    int32_t                 *xht     = g->h_fxht;
    fxslot_key_t            *xkeys   = g->h_fxkeys;
    qcl_fitq_quant_x_desc_t *qdesc0  = (qcl_fitq_quant_x_desc_t *)(void *)g->h_fmeta; /* written in-place at off=0! */
    qcl_fitq_gu_task_t      *gu_raw  = g->h_fgu_raw;
    uint8_t                 *gu_bkt  = g->h_fgu_bkt;
    qcl_fitq_down_task_t    *dn_raw  = g->h_fdn_raw;
    uint8_t                 *dn_bkt  = g->h_fdn_bkt;
    memset(xht, -1, (size_t)Q4_GPU_FITQ_XHT_SIZE * sizeof(int32_t));
    uint32_t gu_cnt[5] = { 0u, 0u, 0u, 0u, 0u };
    uint32_t dn_cnt[5] = { 0u, 0u, 0u, 0u, 0u };
    uint32_t n_gu_raw = 0u, n_dn_raw = 0u;
    uint32_t n_xs = 0u;
    uint32_t pi   = 0u;
    uint32_t n_active_exp = 0u;
    uint64_t bytes = 0ULL;
    uint64_t exp_hits = 0ULL, exp_misses = 0ULL;

    for (uint32_t ji = 0u; ji < n_jobs; ji++) {
        const q4_tier2_job_t *j = &jobs[ji];
        const q4_expert_desc_t *ed = j->desc;
        const float *wr = weights_in + (size_t)j->mb_entry_idx * batch_k;
        uint16_t act_tok[Q4_MAX_BATCH_K];
        float    act_w[Q4_MAX_BATCH_K];
        uint32_t nt_exp = 0u;
        for (uint32_t t = 0u; t < batch_k; t++) {
            if (wr[t] != 0.0f) {
                act_tok[nt_exp] = (uint16_t)t;
                act_w[nt_exp]   = wr[t];
                nt_exp++;
            }
        }
        if (nt_exp == 0u) continue;

        /* Wave-10E: O(1) eviction-safe direct-mapped metadata cache keyed by (ed, weights_ptr).
         * 0 cold reads from 512 MiB DMA-BUF slabs on hit! */
        const uint32_t eidx = (uint32_t)((uintptr_t)ed / sizeof(q4_expert_desc_t)) &
                              (Q4_GPU_FITQ_EXP_CACHE_SIZE - 1u);
        qcl_fitq_exp_cache_entry_t *ce = &g->h_fexp_cache[eidx];
        if (ce->ed == ed && ce->weights_ptr == j->weights_ptr) {
            exp_hits++;
        } else {
            uint32_t base_off = 0u;
            int ci = find_chunk_for_ptr(g, j->weights_ptr, ed->total_bytes, &base_off);
            if (ci < 0 || ed->gate_off >= ed->total_bytes ||
                ed->up_off >= ed->total_bytes || ed->down_off >= ed->total_bytes) {
                atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
                return -1;
            }
            const uint8_t *gb = j->weights_ptr + ed->gate_off;
            const uint8_t *ub = j->weights_ptr + ed->up_off;
            const uint8_t *db = j->weights_ptr + ed->down_off;
            q4_fitq_mat_hdr_t hg, hu, hd;
            if (gpu_fitq_read_validate_hdr(gb, ed->total_bytes - ed->gate_off, 512u, 2048u, &hg) != 0 ||
                gpu_fitq_read_validate_hdr(ub, ed->total_bytes - ed->up_off,   512u, 2048u, &hu) != 0 ||
                gpu_fitq_read_validate_hdr(db, ed->total_bytes - ed->down_off, 2048u, 512u, &hd) != 0) {
                atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
                return -1;
            }
            const uint8_t *g_ins = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (gb + hg.insign_off) : NULL;
            const uint8_t *u_ins = (hu.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (ub + hu.insign_off) : NULL;
            uint64_t g_lo = 0ULL, g_hi = 0ULL, u_lo = 0ULL, u_hi = 0ULL;
            if (g_ins) q4_tier2_gpu_hash128(g_ins, 256u, &g_lo, &g_hi);
            const bool gu_same_sign = (g_ins == NULL && u_ins == NULL) ||
                                      (g_ins != NULL && u_ins != NULL &&
                                       (g_ins == u_ins || memcmp(g_ins, u_ins, 256u) == 0));
            if (gu_same_sign) {
                u_lo = g_lo; u_hi = g_hi;
            } else if (u_ins) {
                q4_tier2_gpu_hash128(u_ins, 256u, &u_lo, &u_hi);
            }
            const bool gu_same_x = gu_same_sign && (hg.rot_in == hu.rot_in);

            const uint32_t g_base_c = base_off + ed->gate_off;
            const uint32_t u_base_c = base_off + ed->up_off;
            const uint32_t d_base_c = base_off + ed->down_off;

            ce->ed          = ed;
            ce->weights_ptr = j->weights_ptr;
            ce->chunk_idx   = (uint32_t)ci;
            ce->g_sh_lo     = g_lo;
            ce->g_sh_hi     = g_hi;
            ce->u_sh_lo     = u_lo;
            ce->u_sh_hi     = u_hi;
            ce->g_tiles_off = g_base_c + hg.tiles_off;
            ce->g_srow_off  = g_base_c + hg.srow_off;
            ce->g_ins_off   = g_ins ? (g_base_c + hg.insign_off) : 0xFFFFFFFFu;
            ce->g_os_off    = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (g_base_c + hg.outsign_off) : 0xFFFFFFFFu;
            ce->u_tiles_off = u_base_c + hu.tiles_off;
            ce->u_srow_off  = u_base_c + hu.srow_off;
            ce->u_ins_off   = u_ins ? (u_base_c + hu.insign_off) : 0xFFFFFFFFu;
            ce->u_os_off    = (hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (u_base_c + hu.outsign_off) : 0xFFFFFFFFu;
            ce->d_tiles_off = d_base_c + hd.tiles_off;
            ce->d_srow_off  = d_base_c + hd.srow_off;
            ce->d_ins_off   = (hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (d_base_c + hd.insign_off)  : 0xFFFFFFFFu;
            ce->d_os_off    = (hd.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (d_base_c + hd.outsign_off) : 0xFFFFFFFFu;
            ce->g_unit      = hg.unit_f32;
            ce->u_unit      = hu.unit_f32;
            ce->d_unit      = hd.unit_f32;
            ce->g_c256_eff  = (hg.code_id == FITQ_CODE_T4) ? hg.c256 : (hg.c256 - 32768);
            ce->u_c256_eff  = (hu.code_id == FITQ_CODE_T4) ? hu.c256 : (hu.c256 - 32768);
            ce->d_c256_eff  = (hd.code_id == FITQ_CODE_T4) ? hd.c256 : (hd.c256 - 32768);
            ce->g_rot_in    = hg.rot_in;
            ce->g_rot_out   = hg.rot_out;
            ce->u_rot_in    = hu.rot_in;
            ce->u_rot_out   = hu.rot_out;
            ce->d_rot_in    = hd.rot_in;
            ce->d_rot_out   = hd.rot_out;
            ce->g_code_id   = (uint8_t)hg.code_id;
            ce->u_code_id   = (uint8_t)hu.code_id;
            ce->d_code_id   = (uint8_t)hd.code_id;
            ce->flags       = (uint8_t)((g_ins ? 1u : 0u) | (u_ins ? 2u : 0u) | (gu_same_x ? 4u : 0u));
            exp_misses++;
        }

        const uint32_t ci_u      = ce->chunk_idx;
        const uint8_t  g_hs      = (ce->flags & 1u) ? 1u : 0u;
        const uint8_t  u_hs      = (ce->flags & 2u) ? 1u : 0u;
        const bool     gu_same_x = (ce->flags & 4u) != 0u;
        const uint32_t pm_flags  = ((ce->g_code_id == FITQ_CODE_T2) ? 1u : 0u) |
                                   ((ce->u_code_id == FITQ_CODE_T2) ? 2u : 0u) |
                                   ((ce->d_code_id == FITQ_CODE_T2) ? 4u : 0u);
        const uint32_t rot_pk0   = (uint32_t)ce->g_rot_out | ((uint32_t)ce->u_rot_out << 16);
        const uint32_t rot_pk1   = (uint32_t)ce->d_rot_in  | ((uint32_t)ce->d_rot_out << 16);

        for (uint32_t off = 0u; off < nt_exp; off += max_strip) {
            const uint32_t snt = (nt_exp - off >= max_strip) ? max_strip : (nt_exp - off);
            const uint32_t pbase = pi;
            uint32_t gx[4], ux[4];
            float    rw[4];
            for (uint32_t m = 0u; m < snt; m++) {
                const uint32_t tok = act_tok[off + m];
                uint32_t gxs = gpu_fitq_alloc_xslot_o1(xht, xkeys, qdesc0, &n_xs, g->cap_fxslots,
                                                       tok, ce->g_rot_in, g_hs,
                                                       ce->g_sh_lo, ce->g_sh_hi, ci_u, ce->g_ins_off);
                uint32_t uxs = gu_same_x
                    ? gxs
                    : gpu_fitq_alloc_xslot_o1(xht, xkeys, qdesc0, &n_xs, g->cap_fxslots,
                                              tok, ce->u_rot_in, u_hs,
                                              ce->u_sh_lo, ce->u_sh_hi, ci_u, ce->u_ins_off);
                if (gxs == UINT32_MAX || uxs == UINT32_MAX) {
                    atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
                    return -1;
                }
                gx[m] = gxs;
                ux[m] = uxs;
                rw[m] = act_w[off + m];

                qcl_fitq_pair_meta_t *pm = &g->h_fpmeta[pi];
                pm->chunk_idx    = ci_u;
                pm->g_srow_off   = ce->g_srow_off;
                pm->g_os_off     = ce->g_os_off;
                pm->g_xslot      = gxs;
                pm->g_unit       = ce->g_unit;
                pm->g_c256_eff   = ce->g_c256_eff;
                pm->u_srow_off   = ce->u_srow_off;
                pm->u_os_off     = ce->u_os_off;
                pm->u_xslot      = uxs;
                pm->u_unit       = ce->u_unit;
                pm->u_c256_eff   = ce->u_c256_eff;
                pm->d_insign_off = ce->d_ins_off;
                pm->d_srow_off   = ce->d_srow_off;
                pm->d_os_off     = ce->d_os_off;
                pm->d_unit       = ce->d_unit;
                pm->d_c256_eff   = ce->d_c256_eff;
                pm->router_w     = act_w[off + m];
                pm->rot_packed0  = rot_pk0;
                pm->rot_packed1  = rot_pk1;
                pm->flags        = pm_flags;
                g->h_fitq_pair_tok[pi] = (uint16_t)tok;
                pi++;
            }
            for (uint32_t m = snt; m < 4u; m++) {
                gx[m] = gx[0];
                ux[m] = ux[0];
                rw[m] = 0.0f;
            }

            /* Gate task — Wave-10F: ALL t2 hit pure-INT32 K_SPLIT=4 t2_fitq_gu_t2_nt{1..4}! */
            {
                qcl_fitq_gu_task_t *gt = &gu_raw[n_gu_raw];
                gt->chunk_idx   = ci_u;
                gt->tiles_off   = ce->g_tiles_off;
                gt->srow_off    = ce->g_srow_off;
                gt->outsign_off = ce->g_os_off;
                gt->pair_base   = pbase;
                gt->meta        = (uint32_t)(ce->g_code_id & 3u) | ((snt - 1u) << 2) | (0u << 4) | ((uint32_t)ce->g_rot_out << 5);
                gt->unit        = ce->g_unit;
                gt->c256_eff    = ce->g_c256_eff;
                memcpy(gt->x_slot, gx, sizeof(gx));
                uint8_t bk = (ce->g_code_id == FITQ_CODE_T2) ? (uint8_t)(snt - 1u) : 4u;
                gu_bkt[n_gu_raw++] = bk;
                gu_cnt[bk]++;
            }
            /* Up task — Wave-10F: ALL t2 hit pure-INT32 K_SPLIT=4 t2_fitq_gu_t2_nt{1..4}! */
            {
                qcl_fitq_gu_task_t *ut = &gu_raw[n_gu_raw];
                ut->chunk_idx   = ci_u;
                ut->tiles_off   = ce->u_tiles_off;
                ut->srow_off    = ce->u_srow_off;
                ut->outsign_off = ce->u_os_off;
                ut->pair_base   = pbase;
                ut->meta        = (uint32_t)(ce->u_code_id & 3u) | ((snt - 1u) << 2) | (1u << 4) | ((uint32_t)ce->u_rot_out << 5);
                ut->unit        = ce->u_unit;
                ut->c256_eff    = ce->u_c256_eff;
                memcpy(ut->x_slot, ux, sizeof(ux));
                uint8_t bk = (ce->u_code_id == FITQ_CODE_T2) ? (uint8_t)(snt - 1u) : 4u;
                gu_bkt[n_gu_raw++] = bk;
                gu_cnt[bk]++;
            }
            /* Down task — Wave-10F: ALL t2 hit pure-INT32 4-band t2_fitq_down_t2_nt{1..4}! */
            {
                qcl_fitq_down_task_t *dt = &dn_raw[n_dn_raw];
                dt->chunk_idx   = ci_u;
                dt->tiles_off   = ce->d_tiles_off;
                dt->srow_off    = ce->d_srow_off;
                dt->outsign_off = ce->d_os_off;
                dt->pair_base   = pbase;
                dt->meta        = (uint32_t)(ce->d_code_id & 3u) | ((snt - 1u) << 2) | ((uint32_t)ce->d_rot_out << 4);
                dt->unit        = ce->d_unit;
                dt->c256_eff    = ce->d_c256_eff;
                memcpy(dt->router_w, rw, sizeof(rw));
                uint8_t bk = (ce->d_code_id == FITQ_CODE_T2) ? (uint8_t)(snt - 1u) : 4u;
                dn_bkt[n_dn_raw++] = bk;
                dn_cnt[bk]++;
            }
        }
        n_active_exp++;
        bytes += ed->total_bytes;
    }
    if (exp_hits)   atomic_fetch_add_explicit(&g->stat_exp_cache_hits,   exp_hits,   memory_order_relaxed);
    if (exp_misses) atomic_fetch_add_explicit(&g->stat_exp_cache_misses, exp_misses, memory_order_relaxed);

    /* Pack ALL 5 metadata arrays into ONE contiguous 64B-aligned upload buffer g->h_fmeta!
     * Layout: [0: qdesc (already in place!)] [off_gu: gu_tasks] [off_pmeta: pmeta] [off_dn: dn_tasks] [off_csr: tok_csr] */
    const uint32_t off_gu    = gpu_align64_u32(n_xs * (uint32_t)sizeof(qcl_fitq_quant_x_desc_t));
    const uint32_t off_pmeta = gpu_align64_u32(off_gu    + n_gu_raw * (uint32_t)sizeof(qcl_fitq_gu_task_t));
    const uint32_t off_dn    = gpu_align64_u32(off_pmeta + pi       * (uint32_t)sizeof(qcl_fitq_pair_meta_t));
    const uint32_t off_csr   = gpu_align64_u32(off_dn    + n_dn_raw * (uint32_t)sizeof(qcl_fitq_down_task_t));
    const uint32_t csr_bytes = (2u * batch_k + pi) * (uint32_t)sizeof(uint32_t);
    const size_t   meta_bytes = (size_t)gpu_align64_u32(off_csr + csr_bytes);
    if (meta_bytes > g->cap_fmeta) {
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }

    qcl_fitq_gu_task_t *gu_dst = (qcl_fitq_gu_task_t *)(void *)(g->h_fmeta + off_gu);
    uint32_t gu_off[5], gu_cur[5];
    uint32_t gacc = 0u;
    for (int bi = 0; bi < 5; bi++) { gu_off[bi] = gu_cur[bi] = gacc; gacc += gu_cnt[bi]; }
    for (uint32_t i = 0u; i < n_gu_raw; i++) {
        gu_dst[gu_cur[gu_bkt[i]]++] = gu_raw[i];
    }

    memcpy(g->h_fmeta + off_pmeta, g->h_fpmeta, (size_t)pi * sizeof(qcl_fitq_pair_meta_t));

    qcl_fitq_down_task_t *dn_dst = (qcl_fitq_down_task_t *)(void *)(g->h_fmeta + off_dn);
    uint32_t dn_off[5], dn_cur[5];
    uint32_t dacc = 0u;
    for (int bi = 0; bi < 5; bi++) { dn_off[bi] = dn_cur[bi] = dacc; dacc += dn_cnt[bi]; }
    for (uint32_t i = 0u; i < n_dn_raw; i++) {
        dn_dst[dn_cur[dn_bkt[i]]++] = dn_raw[i];
    }

    /* Build deterministic ascending-pair CSR index in-place inside g->h_fmeta + off_csr */
    uint32_t *csr_base = (uint32_t *)(void *)(g->h_fmeta + off_csr);
    uint32_t *csr_off  = csr_base;
    uint32_t *csr_cnt  = csr_base + batch_k;
    uint32_t *csr_pids = csr_base + 2u * batch_k;
    memset(csr_cnt, 0, (size_t)batch_k * sizeof(uint32_t));
    for (uint32_t p = 0u; p < pi; p++) {
        uint32_t tok = g->h_fitq_pair_tok[p];
        if (tok < batch_k) csr_cnt[tok]++;
    }
    uint32_t csr_cur[Q4_MAX_BATCH_K];
    uint32_t acc_off = 0u;
    for (uint32_t t = 0u; t < batch_k; t++) {
        csr_off[t] = acc_off;
        csr_cur[t] = acc_off;
        acc_off += csr_cnt[t];
    }
    for (uint32_t p = 0u; p < pi; p++) {
        uint32_t tok = g->h_fitq_pair_tok[p];
        if (tok < batch_k) csr_pids[csr_cur[tok]++] = p;
    }

    /* 2. 2 non-blocking uploads + cached invariant args + Wave-10F pure-INT32 pipeline + pipelined async readback! */
    gpu_release_inflight_events(g);
    const bool prof = g->prof_enabled;
    bool enqueued_any = false;
    qcl_affinity_guard_t sub_aff;
    gpu_pin_fast_cores_begin(&sub_aff);
    if (!g->fitq_args_bound && bind_fitq_invariant_args(g) != 0) goto fail_fitq;

    if (g->EnqueueWriteBuffer(g->queue, g->d_fxin, QCL_FALSE, 0,
                              (size_t)batch_k * Q4_GPU_DIM * sizeof(float), x_in, 0, NULL,
                              prof ? &g->inflight_ev[Q4_GPU_PROF_WX] : NULL) != QCL_SUCCESS) {
        goto fail_fitq;
    }
    enqueued_any = true;
    if (g->EnqueueWriteBuffer(g->queue, g->d_fmeta, QCL_FALSE, 0, meta_bytes, g->h_fmeta, 0, NULL,
                              prof ? &g->inflight_ev[Q4_GPU_PROF_WM] : NULL) != QCL_SUCCESS) {
        goto fail_fitq;
    }

    /* Stage-0: GPU in_signs -> FWHT -> RNE int8 + xsc + xsum (all args invariant!) */
    {
        const size_t g0[2] = { 128u, (size_t)n_xs };
        const size_t l0[2] = { 128u, 1u };
        if (g->EnqueueNDRangeKernel(g->queue, g->k_fitq_quant_x, 2u, NULL, g0, l0, 0, NULL,
                                    prof ? &g->inflight_ev[Q4_GPU_PROF_S0_QX] : NULL) != QCL_SUCCESS) {
            goto fail_fitq;
        }
    }

    /* Stage-1a..e: pure-INT32 K_SPLIT=4 t2_nt{1..4} (3D gsz={n*32,4,4}) + gen (2D gsz={n*32,4}) */
    if (gpu_submit_fitq_3d_bucket(g, g->k_fitq_gu_t2[0], 15u, off_gu + gu_off[0] * (uint32_t)sizeof(qcl_fitq_gu_task_t),
                                  gu_cnt[0], prof ? &g->inflight_ev[Q4_GPU_PROF_S1_GU1] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_gu_t2[1], 15u, off_gu + gu_off[1] * (uint32_t)sizeof(qcl_fitq_gu_task_t),
                                  gu_cnt[1], prof ? &g->inflight_ev[Q4_GPU_PROF_S1_GU2] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_gu_t2[2], 15u, off_gu + gu_off[2] * (uint32_t)sizeof(qcl_fitq_gu_task_t),
                                  gu_cnt[2], prof ? &g->inflight_ev[Q4_GPU_PROF_S1_GU3] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_gu_t2[3], 15u, off_gu + gu_off[3] * (uint32_t)sizeof(qcl_fitq_gu_task_t),
                                  gu_cnt[3], prof ? &g->inflight_ev[Q4_GPU_PROF_S1_GU4] : NULL) != 0 ||
        gpu_submit_fitq_2d_bucket(g, g->k_fitq_gu_gen,   17u, off_gu + gu_off[4] * (uint32_t)sizeof(qcl_fitq_gu_task_t),
                                  gu_cnt[4], prof ? &g->inflight_ev[Q4_GPU_PROF_S1_GUG] : NULL) != 0) {
        goto fail_fitq;
    }

    /* Stage-2: Fused t2 GU K_SPLIT=4 reduce+epilogue -> SiLU*up -> down in_signs -> FWHT -> RNE int8 + sum */
    {
        const size_t g2[2] = { 128u, (size_t)pi };
        const size_t l2[2] = { 128u, 1u };
        if (g->SetKernelArg(g->k_fitq_swiglu_quant, 20u, sizeof(uint32_t), &off_pmeta) != QCL_SUCCESS ||
            g->EnqueueNDRangeKernel(g->queue, g->k_fitq_swiglu_quant, 2u, NULL, g2, l2, 0, NULL,
                                    prof ? &g->inflight_ev[Q4_GPU_PROF_S2_SWG] : NULL) != QCL_SUCCESS) {
            goto fail_fitq;
        }
    }

    /* Stage-3a..e: pure-INT32 4-band t2_nt{1..4} + gen (all 3D gsz={n*32,4,4}) */
    if (gpu_submit_fitq_3d_bucket(g, g->k_fitq_down_t2[0], 15u, off_dn + dn_off[0] * (uint32_t)sizeof(qcl_fitq_down_task_t),
                                  dn_cnt[0], prof ? &g->inflight_ev[Q4_GPU_PROF_S3_DN1] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_down_t2[1], 15u, off_dn + dn_off[1] * (uint32_t)sizeof(qcl_fitq_down_task_t),
                                  dn_cnt[1], prof ? &g->inflight_ev[Q4_GPU_PROF_S3_DN2] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_down_t2[2], 15u, off_dn + dn_off[2] * (uint32_t)sizeof(qcl_fitq_down_task_t),
                                  dn_cnt[2], prof ? &g->inflight_ev[Q4_GPU_PROF_S3_DN3] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_down_t2[3], 15u, off_dn + dn_off[3] * (uint32_t)sizeof(qcl_fitq_down_task_t),
                                  dn_cnt[3], prof ? &g->inflight_ev[Q4_GPU_PROF_S3_DN4] : NULL) != 0 ||
        gpu_submit_fitq_3d_bucket(g, g->k_fitq_down_gen,   17u, off_dn + dn_off[4] * (uint32_t)sizeof(qcl_fitq_down_task_t),
                                  dn_cnt[4], prof ? &g->inflight_ev[Q4_GPU_PROF_S3_DNG] : NULL) != 0) {
        goto fail_fitq;
    }

    /* Stage-3f: Lean t2 Down epilogue (only launched if any t2 Down tasks ran!) */
    const uint32_t dn_t2_total = dn_cnt[0] + dn_cnt[1] + dn_cnt[2] + dn_cnt[3];
    if (dn_t2_total > 0u) {
        const size_t g3e[3] = { 128u, (size_t)pi, 4u };
        const size_t l3e[3] = { 128u, 1u, 1u };
        if (g->SetKernelArg(g->k_fitq_down_epilogue, 17u, sizeof(uint32_t), &off_pmeta) != QCL_SUCCESS ||
            g->EnqueueNDRangeKernel(g->queue, g->k_fitq_down_epilogue, 3u, NULL, g3e, l3e, 0, NULL,
                                    prof ? &g->inflight_ev[Q4_GPU_PROF_S3_EPI] : NULL) != QCL_SUCCESS) {
            goto fail_fitq;
        }
    }

    /* Stage-4: Deterministic ascending-expert GPU reduction y_pair -> d_fyout[batch_k, 2048] */
    {
        const size_t g4[2] = { Q4_GPU_DIM, (size_t)batch_k };
        const size_t l4[2] = { 64u, 1u };
        if (g->SetKernelArg(g->k_fitq_reduce_y, 3, sizeof(uint32_t), &off_csr) != QCL_SUCCESS ||
            g->SetKernelArg(g->k_fitq_reduce_y, 4, sizeof(uint32_t), &batch_k) != QCL_SUCCESS ||
            g->EnqueueNDRangeKernel(g->queue, g->k_fitq_reduce_y, 2u, NULL, g4, l4, 0, NULL,
                                    prof ? &g->inflight_ev[Q4_GPU_PROF_S4_RED] : NULL) != QCL_SUCCESS) {
            goto fail_fitq;
        }
    }

    /* Wave-10E: Pipeline non-blocking d_fyout -> h_fyout readback BEFORE Flush so wait_and_accum
     * needs only ONE clFinish (eliminating the 2nd KGSL ioctl round-trip completely!) */
    if (g->EnqueueReadBuffer(g->queue, g->d_fyout, QCL_FALSE, 0,
                             (size_t)batch_k * Q4_GPU_DIM * sizeof(float), g->h_fyout, 0, NULL,
                             prof ? &g->inflight_ev[Q4_GPU_PROF_RB] : NULL) != QCL_SUCCESS) {
        goto fail_fitq;
    }

    (void)g->Flush(g->queue);
    gpu_pin_fast_cores_end(&sub_aff);

    g->inflight_pairs     = pi;
    g->inflight_experts   = n_active_exp;
    g->inflight_batch_k   = batch_k;
    g->inflight_xslots    = n_xs;
    g->inflight_gu_total  = n_gu_raw;
    g->inflight_gu_t2     = gu_cnt[0] + gu_cnt[1] + gu_cnt[2] + gu_cnt[3];
    g->inflight_bytes     = bytes;
    g->inflight_t0_ns     = t0;
    g->inflight_t_prep_ns = q4_now_ns();
    g->inflight_is_fitq   = true;
    g->has_inflight       = true;
    return 0;

fail_fitq:
    gpu_pin_fast_cores_end(&sub_aff);
    if (enqueued_any) (void)g->Finish(g->queue);
    gpu_release_inflight_events(g);
    atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
    return -1;
}

/* Wave-10F host-C parity helper mirroring exact K_SPLIT=4 swizzled int32 partial reduction +
 * unswizzle epilogue (sw = r*32 + lid -> row = ((sw & 31) << 4) | (sw >> 5)) used by t2_fitq_gu_t2 / down_t2! */
static void gpu_fitq_host_t2_ksplit_ref(const uint32_t *band_tiles, uint32_t n_ktiles, uint32_t k_splits,
                                        const int8_t *a_s8, float x_sc, int32_t x_sum,
                                        float unit, int32_t c256_eff,
                                        const uint16_t *srow_512, uint16_t rot_out,
                                        const uint8_t *out_signs_64, float out_mul,
                                        float *y_512) {
    int32_t part[4][512];
    memset(part, 0, sizeof(part));
    const uint32_t kt_per_split = n_ktiles / k_splits;
    uint8_t u8[256];
    int8_t  s8[256];
    for (uint32_t ks = 0u; ks < k_splits; ks++) {
        const uint32_t kt0 = ks * kt_per_split;
        for (uint32_t kt = 0u; kt < kt_per_split; kt++) {
            const uint32_t *tk = band_tiles + (size_t)(kt0 + kt) * 512u;
            const int8_t   *ak = a_s8 + (size_t)(kt0 + kt) * 16u;
            for (uint32_t lid = 0u; lid < 32u; lid++) {
                if (fitq_decode_tile32_lane(tk, lid, FITQ_CODE_T2, u8, s8) != 0) continue;
                for (uint32_t r = 0u; r < 16u; r++) {
                    int32_t s = 0;
                    for (uint32_t c = 0u; c < 16u; c++) {
                        s += (int32_t)s8[r * 16u + c] * (int32_t)ak[c];
                    }
                    part[ks][r * 32u + lid] += s;
                }
            }
        }
    }
    const int64_t b256 = (int64_t)x_sum * (int64_t)c256_eff;
    const int32_t br_i = (int32_t)(b256 & 255LL);
    const int32_t bq   = (int32_t)((b256 - (int64_t)br_i) >> 8);
    const float   br   = (float)br_i * (1.0f / 256.0f);
    const float   sm   = x_sc * unit;
    for (uint32_t sw = 0u; sw < 512u; sw++) {
        int32_t acc = 0;
        for (uint32_t ks = 0u; ks < k_splits; ks++) acc += part[ks][sw];
        const uint32_t row = ((sw & 31u) << 4) | (sw >> 5);
        y_512[row] = (((float)(acc - bq) - br) * sm) * gpu_fitq_f16_to_f32(srow_512[row]);
    }
    if (rot_out > 1u) gpu_fitq_fwht_inplace(y_512, 512u, rot_out);
    if (out_signs_64) gpu_fitq_apply_signs(y_512, out_signs_64, 512u);
    if (out_mul != 1.0f) {
        for (uint32_t i = 0u; i < 512u; i++) y_512[i] *= out_mul;
    }
}

/* Host-C parity reference executing the exact OpenCL FITQ_TILE32 pipeline (signed int8 dot,
 * int64-split c256_eff bias, non-FTZ FP16 s_row, rot_out + out_signs, SiLU, K=1..64 cw[]). */
static void gpu_fitq_host_band_ref(const uint32_t *band_tiles, uint32_t n_ktiles, uint32_t code_id,
                                   const int8_t *a_s8, float x_sc, int32_t x_sum,
                                   float unit, int32_t c256_eff,
                                   const uint16_t *srow_512, uint16_t rot_out,
                                   const uint8_t *out_signs_64, float out_mul,
                                   float *y_512) {
    const uint32_t nw = fitq_tile_words((int)code_id);
    int32_t acc_swz[512];
    memset(acc_swz, 0, sizeof(acc_swz));
    uint8_t u8[256];
    int8_t  s8[256];
    for (uint32_t kt = 0u; kt < n_ktiles; kt++) {
        const uint32_t *tk = band_tiles + (size_t)kt * nw * 32u;
        const int8_t   *ak = a_s8 + (size_t)kt * 16u;
        for (uint32_t lane = 0u; lane < 32u; lane++) {
            if (fitq_decode_tile32_lane(tk, lane, (int)code_id, u8, s8) != 0) continue;
            for (uint32_t r = 0u; r < 16u; r++) {
                int32_t s = 0;
                for (uint32_t c = 0u; c < 16u; c++) {
                    s += (int32_t)s8[r * 16u + c] * (int32_t)ak[c];
                }
                acc_swz[r * 32u + lane] += s;
            }
        }
    }
    const int64_t b256 = (int64_t)x_sum * (int64_t)c256_eff;
    const int32_t br_i = (int32_t)(b256 & 255LL);
    const int32_t bq   = (int32_t)((b256 - (int64_t)br_i) >> 8);
    const float   br   = (float)br_i * (1.0f / 256.0f);
    const float   sm   = x_sc * unit;
    for (uint32_t lane = 0u; lane < 32u; lane++) {
        for (uint32_t r = 0u; r < 16u; r++) {
            const uint32_t row = lane * 16u + r;
            float df = (float)(acc_swz[r * 32u + lane] - bq) - br;
            y_512[row] = (df * sm) * gpu_fitq_f16_to_f32(srow_512[row]);
        }
    }
    if (rot_out > 1u) gpu_fitq_fwht_inplace(y_512, 512u, rot_out);
    if (out_signs_64) gpu_fitq_apply_signs(y_512, out_signs_64, 512u);
    if (out_mul != 1.0f) {
        for (uint32_t i = 0u; i < 512u; i++) y_512[i] *= out_mul;
    }
}

int q4_tier2_gpu_fitq_eval_host_ref(const float *x_in,
                                    const float *weights_in,
                                    uint32_t batch_k,
                                    const q4_tier2_job_t *jobs,
                                    uint32_t n_jobs,
                                    float *y_out) {
    if (!x_in || !weights_in || !jobs || !y_out ||
        n_jobs == 0u || batch_k == 0u || batch_k > Q4_MAX_BATCH_K) {
        return -1;
    }
    memset(y_out, 0, (size_t)batch_k * Q4_GPU_DIM * sizeof(float));

    int8_t       *h_xq   = (int8_t *)malloc((size_t)Q4_GPU_FITQ_MAX_XSLOTS * Q4_GPU_DIM);
    float        *h_xsc  = (float *)malloc((size_t)Q4_GPU_FITQ_MAX_XSLOTS * sizeof(float));
    int32_t      *h_xsum = (int32_t *)malloc((size_t)Q4_GPU_FITQ_MAX_XSLOTS * sizeof(int32_t));
    fxslot_key_t *xkeys  = (fxslot_key_t *)malloc((size_t)Q4_GPU_FITQ_MAX_XSLOTS * sizeof(fxslot_key_t));
    if (!h_xq || !h_xsc || !h_xsum || !xkeys) {
        free(h_xq); free(h_xsc); free(h_xsum); free(xkeys);
        return -1;
    }
    uint32_t n_xs = 0u;

    int rc = 0;
    for (uint32_t ji = 0u; ji < n_jobs; ji++) {
        const q4_tier2_job_t *j = &jobs[ji];
        const q4_expert_desc_t *ed = j->desc;
        if (!ed || !j->weights_ptr || ed->layout_mode != Q4_LAYOUT_HVX_FITQ32 ||
            ed->gate_off >= ed->total_bytes || ed->up_off >= ed->total_bytes ||
            ed->down_off >= ed->total_bytes) {
            rc = -1; break;
        }
        const uint8_t *gb = j->weights_ptr + ed->gate_off;
        const uint8_t *ub = j->weights_ptr + ed->up_off;
        const uint8_t *db = j->weights_ptr + ed->down_off;
        q4_fitq_mat_hdr_t hg, hu, hd;
        if (gpu_fitq_read_validate_hdr(gb, ed->total_bytes - ed->gate_off, 512u, 2048u, &hg) != 0 ||
            gpu_fitq_read_validate_hdr(ub, ed->total_bytes - ed->up_off,   512u, 2048u, &hu) != 0 ||
            gpu_fitq_read_validate_hdr(db, ed->total_bytes - ed->down_off, 2048u, 512u, &hd) != 0) {
            rc = -1; break;
        }
        const uint8_t  *g_ins = (hg.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (gb + hg.insign_off)  : NULL;
        const uint8_t  *u_ins = (hu.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (ub + hu.insign_off)  : NULL;
        const uint8_t  *d_ins = (hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (db + hd.insign_off)  : NULL;
        const uint8_t  *g_os  = (hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (gb + hg.outsign_off) : NULL;
        const uint8_t  *u_os  = (hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (ub + hu.outsign_off) : NULL;
        const uint8_t  *d_os  = (hd.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (db + hd.outsign_off) : NULL;
        const uint16_t *g_sr  = (const uint16_t *)(const void *)(gb + hg.srow_off);
        const uint16_t *u_sr  = (const uint16_t *)(const void *)(ub + hu.srow_off);
        const uint16_t *d_sr  = (const uint16_t *)(const void *)(db + hd.srow_off);
        const uint32_t *g_t   = (const uint32_t *)(const void *)(gb + hg.tiles_off);
        const uint32_t *u_t   = (const uint32_t *)(const void *)(ub + hu.tiles_off);
        const uint32_t *d_t   = (const uint32_t *)(const void *)(db + hd.tiles_off);
        const int32_t g_c256  = (hg.code_id == FITQ_CODE_T4) ? hg.c256 : (hg.c256 - 32768);
        const int32_t u_c256  = (hu.code_id == FITQ_CODE_T4) ? hu.c256 : (hu.c256 - 32768);
        const int32_t d_c256  = (hd.code_id == FITQ_CODE_T4) ? hd.c256 : (hd.c256 - 32768);
        const uint32_t d_nw   = fitq_tile_words((int)hd.code_id);
        const float *wr = weights_in + (size_t)j->mb_entry_idx * batch_k;

        for (uint32_t t = 0u; t < batch_k; t++) {
            if (wr[t] == 0.0f) continue;
            uint32_t gxs = gpu_fitq_get_or_quant_xslot(xkeys, &n_xs, Q4_GPU_FITQ_MAX_XSLOTS,
                                                       x_in, t, hg.rot_in, g_ins,
                                                       h_xq, h_xsc, h_xsum);
            uint32_t uxs = gpu_fitq_get_or_quant_xslot(xkeys, &n_xs, Q4_GPU_FITQ_MAX_XSLOTS,
                                                       x_in, t, hu.rot_in, u_ins,
                                                       h_xq, h_xsc, h_xsum);
            if (gxs == UINT32_MAX || uxs == UINT32_MAX) { rc = -1; break; }

            float g_vec[512], u_vec[512], h_vec[512];
            if (hg.code_id == FITQ_CODE_T2) {
                gpu_fitq_host_t2_ksplit_ref(g_t, 128u, 4u, h_xq + (size_t)gxs * Q4_GPU_DIM,
                                            h_xsc[gxs], h_xsum[gxs], hg.unit_f32, g_c256,
                                            g_sr, hg.rot_out, g_os, 1.0f, g_vec);
            } else {
                gpu_fitq_host_band_ref(g_t, 128u, hg.code_id, h_xq + (size_t)gxs * Q4_GPU_DIM,
                                       h_xsc[gxs], h_xsum[gxs], hg.unit_f32, g_c256,
                                       g_sr, hg.rot_out, g_os, 1.0f, g_vec);
            }
            if (hu.code_id == FITQ_CODE_T2) {
                gpu_fitq_host_t2_ksplit_ref(u_t, 128u, 4u, h_xq + (size_t)uxs * Q4_GPU_DIM,
                                            h_xsc[uxs], h_xsum[uxs], hu.unit_f32, u_c256,
                                            u_sr, hu.rot_out, u_os, 1.0f, u_vec);
            } else {
                gpu_fitq_host_band_ref(u_t, 128u, hu.code_id, h_xq + (size_t)uxs * Q4_GPU_DIM,
                                       h_xsc[uxs], h_xsum[uxs], hu.unit_f32, u_c256,
                                       u_sr, hu.rot_out, u_os, 1.0f, u_vec);
            }
            for (uint32_t i = 0u; i < 512u; i++) {
                float gv = g_vec[i];
                float sg = (gv >= 0.0f) ? (1.0f / (1.0f + expf(-gv)))
                                        : (expf(gv) / (1.0f + expf(gv)));
                h_vec[i] = (gv * sg) * u_vec[i];
            }
            if (d_ins) gpu_fitq_apply_signs(h_vec, d_ins, 512u);
            if (hd.rot_in > 1u) gpu_fitq_fwht_inplace(h_vec, 512u, hd.rot_in);
            int8_t  hq[512];
            float   hsc = 0.0f;
            int32_t hsum = 0;
            gpu_fitq_quant_i8_sum(h_vec, 512u, hq, &hsc, &hsum);

            float *dst = y_out + (size_t)t * Q4_GPU_DIM;
            for (uint32_t b = 0u; b < 4u; b++) {
                float yb[512];
                if (hd.code_id == FITQ_CODE_T2) {
                    gpu_fitq_host_t2_ksplit_ref(d_t + (size_t)b * 32u * d_nw * 32u, 32u, 1u,
                                                hq, hsc, hsum, hd.unit_f32, d_c256,
                                                d_sr + (size_t)b * 512u, hd.rot_out,
                                                d_os ? (d_os + (size_t)b * 64u) : NULL, wr[t], yb);
                } else {
                    gpu_fitq_host_band_ref(d_t + (size_t)b * 32u * d_nw * 32u, 32u, hd.code_id,
                                           hq, hsc, hsum, hd.unit_f32, d_c256,
                                           d_sr + (size_t)b * 512u, hd.rot_out,
                                           d_os ? (d_os + (size_t)b * 64u) : NULL, wr[t], yb);
                }
                for (uint32_t i = 0u; i < 512u; i++) dst[(size_t)b * 512u + i] += yb[i];
            }
        }
        if (rc != 0) break;
    }

    free(h_xq); free(h_xsc); free(h_xsum); free(xkeys);
    return rc;
}

static int qcl_submit_async_impl(void *impl,
                                 const float *x_in,
                                 const float *weights_in,
                                 uint32_t batch_k,
                                 const q4_tier2_job_t *jobs,
                                 uint32_t n_jobs) {
    q4_tier2_gpu_cl_t *g = (q4_tier2_gpu_cl_t *)impl;
    if (!g || !x_in || !weights_in || !jobs || n_jobs == 0u || batch_k == 0u || batch_k > Q4_MAX_BATCH_K) {
        return -1;
    }
    if (g->has_inflight) return -1;

    /* #129: Validate every job has a non-NULL desc and homogeneous layout_mode before dispatch. */
    const uint8_t first_layout = jobs[0].desc ? jobs[0].desc->layout_mode : 0xFFu;
    for (uint32_t ji = 0u; ji < n_jobs; ji++) {
        if (!jobs[ji].desc) return -1;
        if (jobs[ji].desc->layout_mode != first_layout) return -1;
    }

    /* Wave-10 V5: Zero-dup FITQ_TILE32 (t2/t2p5/t3/t4) path supports K=1..64 via cw[] */
    if (first_layout == Q4_LAYOUT_HVX_FITQ32) {
        return gpu_submit_fitq_async(g, x_in, weights_in, batch_k, jobs, n_jobs);
    }
    if (batch_k > 32u) return -1;
    g->inflight_is_fitq = false;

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
                g->inflight_pairs     = pi;
                g->inflight_experts   = n_jobs;
                g->inflight_batch_k   = batch_k;
                g->inflight_xslots    = n_xs;
                g->inflight_gu_total  = 0u;
                g->inflight_gu_t2     = 0u;
                g->inflight_bytes     = bytes;
                g->inflight_t0_ns     = t0;
                g->inflight_t_prep_ns = q4_now_ns();
                g->has_inflight       = true;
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

    g->inflight_pairs     = pi;
    g->inflight_experts   = n_jobs;
    g->inflight_batch_k   = batch_k;
    g->inflight_xslots    = n_xs;
    g->inflight_gu_total  = 0u;
    g->inflight_gu_t2     = 0u;
    g->inflight_bytes     = bytes;
    g->inflight_t0_ns     = t0;
    g->inflight_t_prep_ns = q4_now_ns();
    g->has_inflight       = true;
    return 0;

fail:
    /* #129: Drain any already-enqueued non-blocking EnqueueWriteBuffer DMA reads from host
     * staging buffers (g->h_*) before returning so callers cannot mutate/free them mid-DMA. */
    if (g->Finish && g->queue) (void)g->Finish(g->queue);
    atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
    return -1;
}

static int qcl_wait_and_accum_impl(void *impl, float *y_out, uint32_t batch_k) {
    q4_tier2_gpu_cl_t *g = (q4_tier2_gpu_cl_t *)impl;
    if (!g || !g->has_inflight) return -1;
    g->has_inflight = false;
    uint32_t pi = g->inflight_pairs;
    if (pi == 0u) return 0;
    if (!y_out) return -1;

    /* Single clFinish waits for all GPU kernels + pipelined FITQ32 async d_fyout readback! */
    if (g->Finish(g->queue) != QCL_SUCCESS) {
        gpu_release_inflight_events(g);
        atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    const uint64_t t_gpu_done = q4_now_ns();

    if (g->inflight_is_fitq) {
        const uint32_t bk = (batch_k < g->inflight_batch_k) ? batch_k : g->inflight_batch_k;
        const size_t n_elems = (size_t)bk * Q4_GPU_DIM;
        for (size_t i = 0u; i < n_elems; i++) y_out[i] += g->h_fyout[i];
    } else {
        if (g->EnqueueReadBuffer(g->queue, g->d_ypair, QCL_TRUE, 0,
                                 (size_t)pi * Q4_GPU_DIM * sizeof(float),
                                 g->h_ypair, 0, NULL, NULL) != QCL_SUCCESS) {
            gpu_release_inflight_events(g);
            atomic_fetch_add_explicit(&g->stat_fallbacks, 1ULL, memory_order_relaxed);
            return -1;
        }
        /* Canonical deterministic accumulation in caller's ascending expert_id order */
        for (uint32_t p = 0u; p < pi; p++) {
            uint32_t tok = g->h_pdesc[p].tok_idx;
            if (tok >= batch_k) continue;
            float *dst = y_out + (size_t)tok * Q4_GPU_DIM;
            const float *src = g->h_ypair + (size_t)p * Q4_GPU_DIM;
            for (uint32_t d = 0u; d < Q4_GPU_DIM; d++) dst[d] += src[d];
        }
    }

    const uint64_t t_rb_done = q4_now_ns();
    if (g->prof_enabled && g->inflight_is_fitq) {
        gpu_harvest_fitq_prof_events(g);
    } else {
        gpu_release_inflight_events(g);
    }
    const uint64_t prep_ns   = (g->inflight_t_prep_ns >= g->inflight_t0_ns)
                             ? (g->inflight_t_prep_ns - g->inflight_t0_ns) : 0ULL;
    const uint64_t gpu_ns    = (t_gpu_done >= g->inflight_t_prep_ns)
                             ? (t_gpu_done - g->inflight_t_prep_ns) : 0ULL;
    const uint64_t rb_ns     = (t_rb_done >= t_gpu_done) ? (t_rb_done - t_gpu_done) : 0ULL;
    const uint64_t dt        = t_rb_done - g->inflight_t0_ns;

    atomic_fetch_add_explicit(&g->stat_calls, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_experts, g->inflight_experts, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_bytes, g->inflight_bytes, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_ns, dt, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_prep_ns, prep_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_gpu_ns, gpu_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_rb_ns, rb_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_xslots_total, g->inflight_xslots, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_gu_tasks_total, g->inflight_gu_total, memory_order_relaxed);
    atomic_fetch_add_explicit(&g->stat_gu_t2_tasks, g->inflight_gu_t2, memory_order_relaxed);
    return 0;
}

static void qcl_get_stats_impl(const void *impl, q4_tier2_gpu_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    const q4_tier2_gpu_cl_t *g = (const q4_tier2_gpu_cl_t *)impl;
    if (!g) return;
    out->calls          = atomic_load_explicit(&g->stat_calls, memory_order_relaxed);
    out->experts        = atomic_load_explicit(&g->stat_experts, memory_order_relaxed);
    out->bytes          = atomic_load_explicit(&g->stat_bytes, memory_order_relaxed);
    out->time_ns        = atomic_load_explicit(&g->stat_ns, memory_order_relaxed);
    out->prep_ns        = atomic_load_explicit(&g->stat_prep_ns, memory_order_relaxed);
    out->gpu_ns         = atomic_load_explicit(&g->stat_gpu_ns, memory_order_relaxed);
    out->rb_ns          = atomic_load_explicit(&g->stat_rb_ns, memory_order_relaxed);
    out->xslots_total   = atomic_load_explicit(&g->stat_xslots_total, memory_order_relaxed);
    out->gu_tasks_total = atomic_load_explicit(&g->stat_gu_tasks_total, memory_order_relaxed);
    out->gu_t2_tasks    = atomic_load_explicit(&g->stat_gu_t2_tasks, memory_order_relaxed);
    out->fallbacks      = atomic_load_explicit(&g->stat_fallbacks, memory_order_relaxed);
    out->zero_copy         = g->zero_copy_active;
    out->iocoherent        = g->iocoherent_active;
    out->fitq_dp4a         = g->fitq_dp4a;
    out->fitq_sg           = g->fitq_sg;
    out->perf_hint_high    = g->perf_hint_high;
    out->prio_hint_high    = g->prio_hint_high;
    snprintf(out->slab_policy, sizeof(out->slab_policy), "%s",
             g->slab_policy[0] ? g->slab_policy : "none");
    out->exp_cache_hits    = atomic_load_explicit(&g->stat_exp_cache_hits, memory_order_relaxed);
    out->exp_cache_misses  = atomic_load_explicit(&g->stat_exp_cache_misses, memory_order_relaxed);
    out->prof_enabled      = g->prof_enabled;
    out->max_strip         = g->max_strip;
    for (uint32_t pk = 0u; pk < Q4_GPU_PROF_STAGES; pk++) {
        out->prof_ns[pk] = atomic_load_explicit(&g->stat_prof_ns[pk], memory_order_relaxed);
    }
    out->prof_submit_ns    = atomic_load_explicit(&g->stat_prof_submit_ns, memory_order_relaxed);
    out->prof_gap_ns       = atomic_load_explicit(&g->stat_prof_gap_ns, memory_order_relaxed);
    out->chunks_bound      = g->n_chunks;
    out->recordable_queues = g->rec_enabled;
    out->rec_replays       = atomic_load_explicit(&g->stat_rec_replays, memory_order_relaxed);
    snprintf(out->device_name, sizeof(out->device_name), "%s", g->dev_name);
    snprintf(out->backend_name, sizeof(out->backend_name), "%s", "opencl-3.0");
}

static const q4_tier2_gpu_ops_t k_qcl_ops = {
    "opencl-3.0",
    qcl_destroy_impl,
    qcl_register_chunks_impl,
    qcl_is_iocoherent_impl,
    qcl_supports_expert_impl,
    qcl_submit_async_impl,
    qcl_wait_and_accum_impl,
    NULL,
    NULL,
    qcl_get_stats_impl,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL
};

/* ============================================================================
 * Wave-11A Polymorphic GPU Backend Router (HARMONY_GPU_BACKEND=auto|vulkan|opencl|off)
 * ============================================================================ */
q4_tier2_gpu_t *q4_tier2_gpu_create_path(uint32_t inter_dim, const char *opencl_so_path, bool verbose) {
    if (inter_dim == 0u) inter_dim = Q4_EXPERT_INTER;
    if (inter_dim > Q4_GPU_MAX_INTER || (inter_dim % 64u) != 0u) return NULL;

    const q4_tier2_gpu_ops_t *ops = NULL;
    void *impl = NULL;
    bool auto_fallback_cl = false;

    if (opencl_so_path && opencl_so_path[0]) {
        /* Explicit OpenCL shared library path (unit tests & custom OpenCL ICDs) */
        impl = q4_tier2_gpu_cl_create_impl(inter_dim, opencl_so_path, verbose, &ops);
    } else {
        const char *mode = q4_tier2_gpu_parse_backend(getenv("HARMONY_GPU_BACKEND"));
        if (strcmp(mode, "off") == 0) {
            if (verbose) fprintf(stderr, "[q4-npu] tier2_gpu: disabled by HARMONY_GPU_BACKEND=off\n");
            return NULL;
        }
        if (strcmp(mode, "vulkan") == 0) {
            impl = q4_tier2_gpu_vk_create_impl(inter_dim, verbose, &ops);
        } else if (strcmp(mode, "opencl") == 0) {
            impl = q4_tier2_gpu_cl_create_impl(inter_dim, NULL, verbose, &ops);
        } else {
            /* Default "auto": prefer Vulkan 1.4, seamlessly fall back to Wave-10F OpenCL */
            impl = q4_tier2_gpu_vk_create_impl(inter_dim, verbose, &ops);
            if (impl && ops) {
                auto_fallback_cl = true;
            } else {
                if (verbose) {
                    fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan 1.4 unavailable; falling back to OpenCL 3.0\n");
                }
                impl = q4_tier2_gpu_cl_create_impl(inter_dim, NULL, verbose, &ops);
            }
        }
    }

    if (!impl || !ops) return NULL;
    q4_tier2_gpu_t *wrap = (q4_tier2_gpu_t *)calloc(1, sizeof(*wrap));
    if (!wrap) {
        ops->destroy(impl);
        return NULL;
    }
    wrap->ops              = ops;
    wrap->impl             = impl;
    wrap->auto_fallback_cl = auto_fallback_cl;
    wrap->inter_dim        = inter_dim;
    wrap->verbose          = verbose;
    return wrap;
}

q4_tier2_gpu_t *q4_tier2_gpu_create(uint32_t inter_dim, bool verbose) {
    return q4_tier2_gpu_create_path(inter_dim, NULL, verbose);
}

void q4_tier2_gpu_destroy(q4_tier2_gpu_t *gpu) {
    if (!gpu) return;
    if (gpu->ops && gpu->ops->destroy && gpu->impl) {
        gpu->ops->destroy(gpu->impl);
    }
    free(gpu);
}

uint32_t q4_tier2_gpu_register_chunks(q4_tier2_gpu_t *gpu,
                                      const q4_rpc_chunk_desc_t *chunks,
                                      uint32_t num_chunks,
                                      bool verbose) {
    if (!gpu || !gpu->ops || !gpu->ops->register_chunks || !gpu->impl) return 0u;
    uint32_t bound = gpu->ops->register_chunks(gpu->impl, chunks, num_chunks, verbose);
    if (bound == 0u && gpu->auto_fallback_cl) {
        /* Seamless auto fallback: Vulkan zero-copy DMA-BUF failed -> swap cleanly to OpenCL */
        if (verbose) {
            fprintf(stderr, "[q4-npu] tier2_gpu: Vulkan DMA-BUF import failed in auto mode; falling back to OpenCL 3.0\n");
        }
        const q4_tier2_gpu_ops_t *cl_ops = NULL;
        void *cl_impl = q4_tier2_gpu_cl_create_impl(gpu->inter_dim, NULL, verbose, &cl_ops);
        if (cl_impl && cl_ops) {
            gpu->ops->destroy(gpu->impl);
            gpu->ops              = cl_ops;
            gpu->impl             = cl_impl;
            gpu->auto_fallback_cl = false;
            bound = gpu->ops->register_chunks(gpu->impl, chunks, num_chunks, verbose);
        }
    }
    return bound;
}

bool q4_tier2_gpu_is_iocoherent(const q4_tier2_gpu_t *gpu) {
    if (!gpu || !gpu->ops || !gpu->ops->is_iocoherent || !gpu->impl) return false;
    return gpu->ops->is_iocoherent(gpu->impl);
}

void q4_tier2_gpu_set_idle(q4_tier2_gpu_t *gpu) {
    if (!gpu || !gpu->ops || !gpu->ops->set_idle || !gpu->impl) return;
    gpu->ops->set_idle(gpu->impl);
}

void q4_tier2_gpu_set_active(q4_tier2_gpu_t *gpu) {
    if (!gpu || !gpu->ops || !gpu->ops->set_active || !gpu->impl) return;
    gpu->ops->set_active(gpu->impl);
}

bool q4_tier2_gpu_supports_expert(const q4_tier2_gpu_t *gpu,
                                  const q4_expert_desc_t *ed,
                                  const uint8_t *weights_ptr,
                                  uint32_t inter_dim) {
    if (!gpu || !gpu->ops || !gpu->ops->supports_expert || !gpu->impl) return false;
    return gpu->ops->supports_expert(gpu->impl, ed, weights_ptr, inter_dim);
}

int q4_tier2_gpu_submit_async(q4_tier2_gpu_t *gpu,
                              const float *x_in,
                              const float *weights_in,
                              uint32_t batch_k,
                              const q4_tier2_job_t *jobs,
                              uint32_t n_jobs) {
    if (!gpu || !gpu->ops || !gpu->ops->submit_async || !gpu->impl) return -1;
    return gpu->ops->submit_async(gpu->impl, x_in, weights_in, batch_k, jobs, n_jobs);
}

int q4_tier2_gpu_wait_and_accum(q4_tier2_gpu_t *gpu, float *y_out, uint32_t batch_k) {
    if (!gpu || !gpu->ops || !gpu->ops->wait_and_accum || !gpu->impl) return -1;
    return gpu->ops->wait_and_accum(gpu->impl, y_out, batch_k);
}

uint32_t q4_parse_prefill_gpu_share_env(const char *env_val, uint32_t default_pct) {
    uint32_t def = (default_pct > 80u) ? 80u : default_pct;
    if (!env_val || !env_val[0]) return def;
    char *endp = NULL;
    long v = strtol(env_val, &endp, 10);
    if (!endp || endp == env_val || *endp != '\0' || v < 0L) return def;
    if (v > 80L) return 80u;
    return (uint32_t)v;
}

void q4_tier2_gpu_get_stats(const q4_tier2_gpu_t *gpu, q4_tier2_gpu_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!gpu || !gpu->ops || !gpu->ops->get_stats || !gpu->impl) return;
    gpu->ops->get_stats(gpu->impl, out);
}

bool q4_tier2_gpu_supports_coop_pass_b(const q4_tier2_gpu_t *gpu) {
    if (!gpu || !gpu->ops || !gpu->ops->supports_coop_pass_b || !gpu->impl) return false;
    return gpu->ops->supports_coop_pass_b(gpu->impl);
}

int q4_tier2_gpu_bind_pass_b_buffers(q4_tier2_gpu_t *gpu,
                                     int32_t arena_dmabuf_fd,
                                     size_t  arena_size_bytes,
                                     size_t  x_moe_byte_off,
                                     int32_t ygpu_dmabuf_fd,
                                     size_t  ygpu_byte_off,
                                     size_t  ygpu_size_bytes,
                                     bool    verbose) {
    if (!gpu || !gpu->ops || !gpu->ops->bind_pass_b_buffers || !gpu->impl) return -1;
    return gpu->ops->bind_pass_b_buffers(gpu->impl, arena_dmabuf_fd, arena_size_bytes,
                                         x_moe_byte_off, ygpu_dmabuf_fd, ygpu_byte_off,
                                         ygpu_size_bytes, verbose);
}

int q4_tier2_gpu_submit_pass_b_async(q4_tier2_gpu_t *gpu,
                                     uint32_t s_tok,
                                     const q4_pass_b_gpu_expert_t *experts,
                                     uint32_t n_experts,
                                     const uint16_t *csr_tok,
                                     const float *csr_w) {
    if (!gpu || !gpu->ops || !gpu->ops->submit_pass_b_async || !gpu->impl) return -1;
    return gpu->ops->submit_pass_b_async(gpu->impl, s_tok, experts, n_experts, csr_tok, csr_w);
}

int q4_tier2_gpu_submit_pass_b_async_ex(q4_tier2_gpu_t *gpu,
                                        uint32_t s_tok,
                                        uint32_t x_moe_tok_off,
                                        size_t   ygpu_byte_off,
                                        const q4_pass_b_gpu_expert_t *experts,
                                        uint32_t n_experts,
                                        const uint16_t *csr_tok,
                                        const float *csr_w) {
    if (!gpu || !gpu->ops || !gpu->impl) return -1;
    if (gpu->ops->submit_pass_b_async_ex) {
        return gpu->ops->submit_pass_b_async_ex(gpu->impl, s_tok, x_moe_tok_off, ygpu_byte_off,
                                                experts, n_experts, csr_tok, csr_w);
    }
    if (x_moe_tok_off == 0u && ygpu_byte_off == 0u && gpu->ops->submit_pass_b_async) {
        return gpu->ops->submit_pass_b_async(gpu->impl, s_tok, experts, n_experts, csr_tok, csr_w);
    }
    return -1;
}

int q4_tier2_gpu_wait_pass_b(q4_tier2_gpu_t *gpu) {
    if (!gpu || !gpu->ops || !gpu->ops->wait_pass_b || !gpu->impl) return -1;
    return gpu->ops->wait_pass_b(gpu->impl);
}

int q4_tier2_gpu_audit_pass_b_ex(q4_tier2_gpu_t *gpu,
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
                                 const float *csr_w) {
    if (!gpu || !gpu->ops || !gpu->ops->audit_pass_b_ex || !gpu->impl) return 0;
    return gpu->ops->audit_pass_b_ex(gpu->impl, layer_id, s_tok, x_moe_tok_off, ygpu_byte_off,
                                     x_moe_host, ygpu_host, ygpu_dmabuf_fd, sync_dmabuf_read,
                                     experts, n_experts, csr_tok, csr_w);
}

void q4_tier2_gpu_get_pass_b_prof(const q4_tier2_gpu_t *gpu, q4_pass_b_gpu_prof_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!gpu || !gpu->ops || !gpu->ops->get_pass_b_prof || !gpu->impl) return;
    gpu->ops->get_pass_b_prof(gpu->impl, out);
}

void q4_tier2_gpu_reset_pass_b_prof(q4_tier2_gpu_t *gpu) {
    if (!gpu || !gpu->ops || !gpu->ops->reset_pass_b_prof || !gpu->impl) return;
    gpu->ops->reset_pass_b_prof(gpu->impl);
}

bool q4_tier2_gpu_supports_qsa_tile(const q4_tier2_gpu_t *gpu, bool *out_tile_heap_active) {
    if (out_tile_heap_active) *out_tile_heap_active = false;
    if (!gpu || !gpu->ops || !gpu->ops->supports_qsa_tile || !gpu->impl) return false;
    return gpu->ops->supports_qsa_tile(gpu->impl, out_tile_heap_active);
}

int q4_tier2_gpu_run_qsa_attn(q4_tier2_gpu_t *gpu,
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
                              bool *out_tile_heap_active) {
    if (out_gpu_ms) *out_gpu_ms = 0.0;
    if (out_tile_heap_active) *out_tile_heap_active = false;
    if (!gpu || !gpu->ops || !gpu->ops->run_qsa_attn || !gpu->impl) return -1;
    return gpu->ops->run_qsa_attn(gpu->impl, q_f32, k_raw, v_raw, scales_f16, v_center,
                                  m_tokens, n_kv, pos_start, kv_fmt, causal, attn_scale,
                                  o_f32, out_gpu_ms, out_tile_heap_active);
}

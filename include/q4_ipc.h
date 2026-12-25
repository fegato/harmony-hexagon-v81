/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_ipc.h — Zero-Copy Shared-Memory IPC ABI (v1) between ARM64 Host & Hexagon v81 cDSP
 *
 * Strictly valid ISO C11 (zero external dependencies beyond <stdint.h>).
 * Binary-identical across LP64 ARM64 host (aarch64-linux-android35-clang) and
 * ILP32 Hexagon v81 cDSP (hexagon-clang -mv81 -mhvx -mhvx-length=128B -mhmx).
 *
 * Design highlights:
 *   1. Persistent FastRPC worker call -> zero per-token ioctl overhead.
 *   2. Separate 128-byte aligned producer/consumer cachelines (prevents false
 *      sharing across ARM64 64B lines & Hexagon 128B HVX lines).
 *   3. Multi-fd RPCMEM region table (supports Android DMA-BUF / ION multi-chunk
 *      allocations across dense, lm_head, expert cache, states, and drafters).
 *   4. Per-layer hit-first / miss-overlap MoE expert mailbox with 256-bit
 *      incremental host_ready_bitmap so DSP begins executing miss expert 0
 *      the instant its O_DIRECT pread finishes, while misses 1..M continue loading!
 *   5. Non-mutating speculative verification & exact 0-byte-diff state rollback
 *      for both MTP (blk.40) and DFlash2 (7-token draft / 8-token block verify).
 *   6. Optional heterogeneous offload flags (Adreno 840v2 GPU / Oryon CPU SME).
 *
 * Cache coherency:
 *   Allocate q4_ipc_ring_t (<= 64 KiB) with RPCMEM_FLAG_UNCACHED (or explicitly
 *   maintain cachelines via DMA_BUF_IOCTL_SYNC on host and qurt_mem_cache_clean
 *   on DSP). Large multi-GB expert-cache regions should be mapped cached; after
 *   host writes an O_DIRECT expert, clean/flush CPU cache before setting its
 *   bit in miss_mb.host_ready_bitmap, and DSP reads via uDMA srcbypass=1 (or
 *   invalidates D-cache). Use C11 atomic acquire/release memory ordering on all
 *   *_head, *_tail, *_seq, state, and host_ready_bitmap words.
 */

#ifndef Q4_IPC_H
#define Q4_IPC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define Q4_IPC_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_IPC_ALIGNAS(n)               alignas(n)
#else
#define Q4_IPC_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_IPC_ALIGNAS(n)               _Alignas(n)
#endif

/* =========================================================================
 * ABI Constants & Capacities
 * ========================================================================= */

#define Q4_IPC_MAGIC             0x43504934u /* "4IPC" */
#define Q4_IPC_ABI_VERSION       0x00010000u /* v1.0 */
#define Q4_IPC_CACHELINE         128u        /* 2x ARM64 line = 1x HVX vector */

#define Q4_IPC_RING_CAP          64u         /* Power of two */
#define Q4_IPC_RING_MASK         (Q4_IPC_RING_CAP - 1u)
#define Q4_MAX_MEM_REGIONS       32u         /* Multi-fd RPCMEM / DMA-BUF regions */
#define Q4_MAX_BATCH_K           128u        /* Max tokens per FORWARD_TRUNK command (Wave-11A-2 K=128) */
#define Q4_MAX_MISSES_PER_LAYER  256u        /* Covers up to all 256 experts in batch K<=128 */
#define Q4_MISS_BITMAP_WORDS     4u          /* 4 * 64 = 256 bits */
#define Q4_SLOT_INVALID          0xFFFFFFFFu
#define Q4_SM8850_DSP_VA_LIMIT   (3758096384ULL) /* Verified SM8850 max simultaneous DSP VA: 3.50 GiB */

/* Test-time calibrated MoE top-k routing (Watch Your Norms Eq. 4 / sglang#57122) */
#define Q4_MOE_MAX_TOP_K         16u  /* Hard upper bound for active test-time top-k (1..16) */
#define Q4_MOE_CAL_OFF           0u   /* Legacy top-r renorm (0-ULP identical at r=8) */
#define Q4_MOE_CAL_TOKEN_ALPHA   1u   /* Eq. 4 token_alpha: denom sums top-k_train probs */

/* =========================================================================
 * Opcodes (stored in uint32_t opcode)
 * ========================================================================= */

typedef enum q4_op_e {
    Q4_OP_NOP               = 0,
    Q4_OP_PING              = 1,  /* Liveness + clock/VTCM echo */
    Q4_OP_INIT              = 2,  /* Bind model headers, tensor/expert dirs, VTCM, threads */
    Q4_OP_REGISTER_MEM      = 3,  /* Sync updated region table entry (after FastRPC map) */
    Q4_OP_RESET_STATE       = 4,  /* Zero GDN S/conv, QSA KV/idx, PLE hist, MTP/DF2 rings */

    /* Core inference */
    Q4_OP_FORWARD_TRUNK     = 10, /* Run layers [0..39] (+ optional lm_head) for batch_k=1..128 */
    Q4_OP_COMMIT_STATE      = 11, /* Commit first n_keep tokens after non-mutating verify */
    Q4_OP_STATE_SAVE        = 12, /* Snapshot GDN + conv + PLE + seq_len to checkpoint slot */
    Q4_OP_STATE_RESTORE     = 13, /* Restore snapshot (exact 0-byte-diff rollback) */
    Q4_OP_LM_HEAD_ONLY      = 14, /* Compute logits from already-produced final hidden states */
    Q4_OP_SYNC_STATE        = 15, /* BS-S1 Q4PC prefix cache: arg[0]=0 FLUSH DSP L2 -> host export;
                                   * arg[0]=1 INVALIDATE DSP L2 & restore state counters from ring->state */
    Q4_OP_TWO_PASS_PASS_A   = 16, /* Wave-13B Two-Pass Layer-Major Pass A (dense+mHC+shared+router, K<=128) */
    Q4_OP_TWO_PASS_PASS_B   = 17, /* Wave-13B Two-Pass Layer-Major Pass B (pooled flat-u16 CSR MoE, K_super<=1024) */
    Q4_OP_TWO_PASS_EPILOGUE = 18, /* Wave-13B Two-Pass Layer-Major Epilogue (mHC y_routed merge into R_all, K_super<=1024) */
    Q4_OP_SPEC_COMMIT_AND_DRAFT = 19, /* Wave-15A-2 Fused COMMIT_STATE + DFLASH2_CONTEXT + DFLASH2_DRAFT (1 RTT) */

    /* Speculative decoding: Dec 7, 2026 MTP (blk.40) */
    Q4_OP_MTP_CATCHUP       = 20, /* Feed prompt/accepted hidden+embd tokens into blk.40 KV */
    Q4_OP_MTP_DRAFT         = 21, /* Autoregressively draft draft_steps (1..4) via blk.40 */

    /* Speculative decoding: DFlash2 (RadixArk) */
    Q4_OP_DFLASH2_CONTEXT   = 22, /* Ingest target block-input taps [K, 5, 2048] into DF2 ring */
    Q4_OP_DFLASH2_DRAFT     = 23, /* Parallel 8-token block (1 anchor + 7 masks) + top-16 sel */

    /* Native multimodal vision encoder (27L Qwen4 ViT, Mode D INT8 Deep-HMX) */
    Q4_OP_VISION_VIT_ENCODE = 24, /* Encode image/video patches -> [M, 2048] FP32 embeddings:
                                   * arg[0]=n_patches(N), arg[1]=pw, arg[2]=ph, arg[3]=Q4_VIS_ENC_FLAG_*;
                                   * embd_in_vaddr=[N,768] (or [N,1536] video) FP32 patches;
                                   * hidden_out_vaddr=[M,2048] FP32 embeddings;
                                   * aux_vaddr=Q4_RGN_VISION_WEIGHTS base (.q4v header+dir+data) */

    /* Wave-13C Layer-Major Weight-Stationary Dense Projections (K_super <= 1024) */
    Q4_OP_TWO_PASS_DENSE_PRE  = 25, /* Pre-causal weight-stationary dense (mHC_attn + GDN/QSA proj) */
    Q4_OP_TWO_PASS_DENSE_POST = 26, /* Post-causal weight-stationary dense (o_proj + mHC_mlp + router + shared) */

    /* EG-B5 DFly2 Zero-KV QSA Speculative Drafter (Q4DY: shisuiki HC3 4L + aktor 5L):
     *   - Q4_OP_DFLY2_LOAD  (27): bind host-mapped 4 KiB-aligned Q4DY blob (aux_vaddr, arg[0]=bytes, arg[1]=flags);
     *                             aux_vaddr==0 unloads & frees all lazy DFly2 scratch/index state (0 B overhead).
     *   - Q4_OP_DFLY2_DRAFT (28): draft 1..7 tokens reusing target QSA KV [23,27,31,35,39] + 1x Stage-B C2A W2
     *                             top-M shortlist (arg[0]=M, default 64, 32..128) + 7x hoisted Stage-C rerank. */
    Q4_OP_DFLY2_LOAD          = 27,
    Q4_OP_DFLY2_DRAFT         = 28,

    /* BS-S1 v2 DSP-local uDMA Q4PC multi-slot checkpoint save/restore (#1226/#1227):
     * arg[0]=Q4_PC_SLOT_SAVE(0)/RESTORE(1), arg[1]=slot_id(0..1), arg[2]=slot_cap_bytes,
     * aux_vaddr=4096B-aligned slot DSP VA (32b T1 or 40b dma40 EXT_VA40);
     * returns cpl->out_val[0]=total_b. */
    Q4_OP_Q4PC_SLOT_OP        = 29,

    /* Diagnostics, verification & A/B benchmarking */
    Q4_OP_DEBUG_DUMP_TENSOR = 30, /* Copy named intermediate tensor buffer to host dump buf */
    Q4_OP_BENCH_KERNEL      = 31, /* Isolated kernel pcycle microbench (C ref vs HVX/HMX .S) */
    Q4_OP_GET_TELEMETRY     = 32, /* Read cumulative counters, clocks, power corner, hit rate */
    Q4_OP_SET_POWER_MODE    = 33, /* Switch DCVS corner: 0=idle/NOM, 1=active/TURBO_L5 */

    Q4_OP_SHUTDOWN          = 255 /* Cleanly unlock HMX/VTCM, exit persistent loop */
} q4_op_t;

/* Self-macro so #ifndef guards in host/DSP headers evaluate false cleanly */
#define Q4_OP_DFLY2_LOAD   Q4_OP_DFLY2_LOAD
#define Q4_OP_DFLY2_DRAFT  Q4_OP_DFLY2_DRAFT
#define Q4_OP_Q4PC_SLOT_OP Q4_OP_Q4PC_SLOT_OP

/* Completion status codes (stored in int32_t status) */
typedef enum q4_status_e {
    Q4_OK                   = 0,
    Q4_ERR_INVALID_ARG      = -1,
    Q4_ERR_NOT_INIT         = -2,
    Q4_ERR_BAD_MAGIC        = -3,
    Q4_ERR_BAD_OPCODE       = -4,
    Q4_ERR_OOM_VTCM         = -5,
    Q4_ERR_HMX_LOCK         = -6,
    Q4_ERR_DMA_FAULT        = -7,
    Q4_ERR_MISS_IO_FAIL     = -8,
    Q4_ERR_CTX_OVERFLOW     = -9,
    Q4_ERR_UNSUPPORTED_QT   = -10,
    Q4_ERR_TIMEOUT          = -11,
    Q4_ERR_INTERNAL         = -12,
    Q4_ERR_WATCHDOG         = -13 /* Hardware pcycle spin-wait watchdog (<1s clean exit) */
} q4_status_t;

/* DSP persistent worker lifecycle state (dsp_ctrl.dsp_state) */
typedef enum q4_dsp_state_e {
    Q4_DSP_OFFLINE          = 0,
    Q4_DSP_BOOTING          = 1,
    Q4_DSP_IDLE             = 2,
    Q4_DSP_BUSY             = 3,
    Q4_DSP_WAIT_MISS        = 4,
    Q4_DSP_SHUTDOWN         = 5,
    Q4_DSP_FAULT            = 6
} q4_dsp_state_t;

/* Doorbell wakeup mode */
typedef enum q4_doorbell_mode_e {
    Q4_DOORBELL_SPIN        = 0, /* Lowest latency active generation spin-poll */
    Q4_DOORBELL_ADAPTIVE    = 1, /* Spin N iters, then yield/sleep backoff */
    Q4_DOORBELL_DSPQUEUE    = 2  /* Sleep on dspqueue_read when server is idle */
} q4_doorbell_mode_t;

/* RPCMEM / DMA-BUF region kinds */
typedef enum q4_region_kind_e {
    Q4_RGN_NONE             = 0,
    Q4_RGN_IPC_RING         = 1, /* Uncached q4_ipc_ring_t */
    Q4_RGN_METADATA         = 2, /* .q4rm/.q4d headers + tensor_dir + expert_dir */
    Q4_RGN_DENSE_TRUNK      = 3, /* Resident blk.0..39 dense weights */
    Q4_RGN_LM_HEAD          = 4, /* output.weight (zero-copy shareable with Adreno GPU!) */
    Q4_RGN_EXPERT_CACHE     = 5, /* Multi-chunk LRU/hot routed expert cache pool */
    Q4_RGN_GDN_STATE        = 6, /* 30 x (S[32,128,128] + conv_hist) + verify shadow */
    Q4_RGN_KV_CACHE         = 7, /* 10 trunk + 1 MTP QSA K/V + scales + k_idx */
    Q4_RGN_PLE_STAGING      = 8, /* PLE conv_hist + host O_DIRECT gathered ple_emb[K,2048] */
    Q4_RGN_MTP_DENSE        = 9, /* blk.40 dense weights */
    Q4_RGN_DFLASH2          = 10,/* DFlash2 transformer + ring KV + taps buffer */
    Q4_RGN_IO_SCRATCH       = 11,/* Tokens, embd_in[K,2048], logits[K,248320], debug dump */
    Q4_RGN_EXP_SLOT_TABLE   = 12,/* q4_exp_cache_hdr_t + q4_exp_slot_t[max_slots] */
    Q4_RGN_CHECKPOINT       = 13,/* Optional state save/restore slot */
    Q4_RGN_TIER1_STAGING    = 14,/* 64-128 MiB Tier-1 DSP VA ping-pong staging ring (from Tier-2 warm RAM / Tier-3 UFS) */
    Q4_RGN_VISION_WEIGHTS   = 15, /* Transient .q4v (Q4V1) ViT weights mapped ONLY on multimodal turns (0 MB text-only RAM) */
    Q4_RGN_IO_CTRL          = 16  /* Wave-15A-2 / 14C-2: 128 KiB fast-sync RPCMEM control + decode I/O slab */
} q4_region_kind_t;

/* FastRPC latency QoS modes (DSPRPC_CONTROL_LATENCY in SDK 6.7 remote.h) */
#define Q4_FASTRPC_QOS_DISABLE   0u
#define Q4_FASTRPC_QOS_PM        1u
#define Q4_FASTRPC_QOS_ADAPTIVE  2u
#define Q4_FASTRPC_QOS_POLL      3u    /* Verified -40% RTT @ 1000 us on SM8850 (93.7 -> 56.0 us) */
#define Q4_FASTRPC_QOS_DEF_US    1000u
#define Q4_FASTRPC_QOS_MAX_US    5000u /* Hard cap <= 5000 us; 10000 us returns AEE_EBADPARM (0xe) */

/* Region flags */
#define Q4_RGN_FLAG_UNCACHED    (1u << 0)
#define Q4_RGN_FLAG_READONLY    (1u << 1)
#define Q4_RGN_FLAG_GPU_MAPPED  (1u << 2) /* Imported into Adreno OpenCL/Vulkan zero-copy */
#define Q4_RGN_FLAG_VALID       (1u << 3)
#define Q4_RGN_FLAG_EXT_VA40    (1u << 4) /* 40-bit extended VA (FASTRPC_MAP_FD_EXTENDED=17 / DELAYED_EXT=18
                                           * + HAP_mem_request EXTENDED_MAP=2); NEVER cast to (void*),
                                           * transfer exclusively via uDMA desc_type=10! */

/* Step / forward command flags (q4_cmd_t.flags) */
#define Q4_STEP_FLAG_COMPUTE_LOGITS    (1u << 0) /* Run output_hc + lm_head */
#define Q4_STEP_FLAG_ALL_LOGITS        (1u << 1) /* Emit logits for all K tokens (else last only) */
#define Q4_STEP_FLAG_VERIFY_NOMUT      (1u << 2) /* Do NOT overwrite committed GDN/PLE/KV state until COMMIT_STATE */
#define Q4_STEP_FLAG_CAPTURE_TAPS      (1u << 3) /* Capture DFlash2 block-input taps of layers [20,24,28,32,36] */
#define Q4_STEP_FLAG_SAVE_R_TRUNK      (1u << 4) /* Save post-layer-39 4-stream H[K,4,2048] for MTP */
#define Q4_STEP_FLAG_HAS_PLE_EMB       (1u << 5) /* Host populated ple_emb_in[K, 2048] via O_DIRECT */
#define Q4_STEP_FLAG_HAS_EMBD_IN       (1u << 6) /* Host populated embd_in[K, 2048] BF16/F32 via O_DIRECT */
#define Q4_STEP_FLAG_GREEDY_ARGMAX     (1u << 7) /* DSP also outputs argmax token IDs in out_tokens */
#define Q4_STEP_FLAG_TOP16_LOGITS      (1u << 8) /* Emit top-16 (id, logit) pairs (for DFlash2 selector) */
#define Q4_STEP_FLAG_REF_C_KERNELS     (1u << 9) /* Force scalar C ref path (for A/B correctness/speed) */
#define Q4_STEP_FLAG_USE_HMX           (1u << 10)/* Allow Deep-HMX acceleration on this batch */
#define Q4_STEP_FLAG_PROFILE_DETAIL    (1u << 11)/* Record fine-grained per-stage pcycles */
#define Q4_STEP_FLAG_MTP_HNORM_STREAM  (1u << 12)/* Override: per-stream 2048 RMSNorm on nextn.hnorm */
#define Q4_STEP_FLAG_STOP_AFTER_LAYER  (1u << 13)/* Stop after cmd.layer_id (for layer-by-layer golden debug) */
#define Q4_STEP_FLAG_SYNC_ONLY_MISS    (1u << 14)/* Host already pre-loaded all needed experts (debug) */
#define Q4_STEP_FLAG_LM_HEAD_SHORTLIST (1u << 15)/* Draft-only opt-in 1-bit FWHT lm_head shortlist (K>=2048; OFF on target!) */
#define Q4_STEP_FLAG_NOP_PERTURB       (1u << 16)/* Dispatch conservative NOP-padded .S variant (hazard check) */
#define Q4_STEP_FLAG_LAYER_RANGE       (1u << 17)/* Run half-open trunk slice [start_layer, end_layer) (0 <= start < end <= n_layers;
                                                  * end==0 defaults to n_layers). Load embd_in iff start_layer==0;
                                                  * preserve 4-stream H scratch between slices; run output_hc/lm_head/
                                                  * save_r_trunk iff end_layer==n_layers. Avoids 10s CDSP watchdog. */
#define Q4_STEP_FLAG_EMBD_OVERRIDE     (1u << 18)/* Vision Phase-2 (Q4V1, see docs/QWEN4_VISION_SPEC.md): embd_in_vaddr (@72)
                                                  * holds float[batch_k, 2048] FP32 pre-mixed text+vision embeddings. Skip
                                                  * token_embd gather and broadcast each row to 4-stream H[k,0..3,:]. Keep
                                                  * tokens_vaddr (@64) populated (248056 on image cells) for layer-1 PLE hash. */
#define Q4_STEP_FLAG_MROPE_3D          (1u << 19)/* Vision Phase-2: pos_3d_vaddr (@80) holds int32_t[batch_k, 3] (t,h,w) triples
                                                  * (with mrope_mode@52 = 1) for interleaved M-RoPE [11,11,10] (axis = pair % 3,
                                                  * rotary_dim=64, theta=1e7) on all QSA layers and MTP blk.40. */
#define Q4_STEP_FLAG_RESIDUAL_IN       (1u << 20)/* Layer-major whole-prompt prefill (v3.7/arm13): when used with LAYER_RANGE
                                                  * and start_layer > 0, embd_in_vaddr (@72) holds float[batch_k, 8192] FP32
                                                  * 4-stream residual state loaded verbatim into ctx->buf_R before start_layer. */
#define Q4_STEP_FLAG_RESIDUAL_OUT      (1u << 21)/* Layer-major whole-prompt prefill (v3.7/arm13): when used with LAYER_RANGE
                                                  * and end_layer < n_layers, store ctx->buf_R float[batch_k, 8192] FP32
                                                  * verbatim to hidden_out_vaddr (@96) upon completing end_layer - 1. */
#define Q4_STEP_FLAG_TAPS_DSP_LOCAL    (1u << 22)/* Wave-15A-2: Keep df_taps hot in DSP L2 (0 clean in verify, 0 inval in context) */
#define Q4_STEP_FLAG_TREE_VERIFY       (1u << 23)/* Wave-14C-2 + EG-B3: K<=8 ancestor-closed tree verify (arg[5..6]) & winning-path commit (arg[0]) */
#define Q4_STEP_FLAG_DENSE_BATCHED     (1u << 24)/* Wave-13C: PASS_A consumes pre-projected dense_io (causal Phase A2 only) */
#define Q4_STEP_FLAG_HMX_DENSE_LOW_M   (1u << 25)/* EG-A3(b): Opt-in A/B lowering dense W4/Q8 HMX gate from batch_k>=16 to >=4 (default OFF) */
#define Q4_STEP_FLAG_D05_HC_ZEROSHOT   (1u << 26)/* EG-B4: Zero-shot L->L+1 hc_ffn + router top-16 cold-miss (<=4/layer) prefetch via d05_mb */
/* Reserved internal Q4_STEP_FLAG bits (do NOT collide):
 *   bit 27: Q4_STEP_FLAG_PREFETCH_D05 (src/q4_runtime.h)
 *   bit 30: Q4_STEP_FLAG_GDN_HMX_PP   (dsp/q4_dsp_internal.h, default-ON GDN C=64 PP HMX) */

/* Q4_OP_VISION_VIT_ENCODE arg[3] flags (cmd.flags still carries Q4_STEP_FLAG_USE_HMX / REF_C) */
#define Q4_VIS_ENC_FLAG_STILL          0u        /* embd_in_vaddr holds [N, 768] still-image patches */
#define Q4_VIS_ENC_FLAG_VIDEO          (1u << 0) /* embd_in_vaddr holds [N, 1536] temporal-2 video patches */
#define Q4_VIS_ENC_FLAG_GELU_TANH      (1u << 1) /* Override merger activation to gelu_pytorch_tanh (default: exact erf GELU) */

/* Heterogeneous offload bitmask (q4_cmd_t.accel_mask) */
#define Q4_ACCEL_NPU_DEFAULT           (1u << 0)
#define Q4_ACCEL_GPU_LM_HEAD           (1u << 1) /* Skip lm_head on DSP; host runs on Adreno 840v2 */
#define Q4_ACCEL_GPU_DF_CODEBOOK       (1u << 2) /* Host runs DFlash2 selector on GPU/CPU */
#define Q4_ACCEL_CPU_SME_COLD_EXP      (1u << 3) /* Host CPU SME computes miss experts while DSP runs hits */
#define Q4_ACCEL_GPU_PREFILL_MOE       (1u << 4) /* Wave-10 V5: Peel prefill (K>=16) T2 dma40 FITQ experts to Adreno GPU || NPU */

/* KV cache quantization format (q4_state_desc_t.kv_format) */
#define Q4_KV_FMT_FP16                 0u
#define Q4_KV_FMT_INT8_SYM             1u /* Per-head/group int8 + fp16 scale (50% RAM savings) */
#define Q4_KV_FMT_BF16                 2u
#define Q4_KV_FMT_K8V4_G64             3u /* K=INT8 g=64 (respects RoPE[0..63]/NoPE), V=INT4 g=64 + optional kv_v_center */

/* Debug capture points for Q4_OP_DEBUG_DUMP_TENSOR / --verify-golden */
typedef enum q4_debug_point_e {
    Q4_DBG_POST_EMBD        = 1, /* Initial H[K, 4, 2048] */
    Q4_DBG_POST_HC_ATTN     = 2, /* mixed[K, 2048] entering token mixer of layer_id */
    Q4_DBG_POST_PLE         = 3, /* Layer-1 PLE gated delta / updated H */
    Q4_DBG_POST_GDN         = 4, /* Token mixer output of GDN layer_id */
    Q4_DBG_POST_QSA         = 5, /* Token mixer output of QSA layer_id */
    Q4_DBG_QSA_IDX_TOPK     = 6, /* Selected top-512 block indices of QSA layer_id */
    Q4_DBG_ROUTER_TOPK      = 7, /* (expert_id[r], weight[r]) of layer_id (r=moe_top_k, default 8, max 16) */
    Q4_DBG_POST_MOE         = 8, /* MoE output (routed + shared) of layer_id */
    Q4_DBG_POST_LAYER_H     = 9, /* Full 4-stream H[K, 4, 2048] after layer_id */
    Q4_DBG_GDN_STATE_HASH   = 10,/* FNV-1a / CRC64 hash of GDN S + conv_hist (rollback test) */
    Q4_DBG_FINAL_HIDDEN     = 11,/* Collapsed [K, 2048] pre-lm_head */
    Q4_DBG_FINAL_LOGITS     = 12,/* [K, vocab] FP32 logits */
    Q4_DBG_DFLASH2_TAPS     = 13,/* Captured [K, 5, 2048] DFlash2 taps */
    Q4_DBG_DFLASH2_HIDDEN   = 14 /* DFlash2 output [8, 2048] */
} q4_debug_point_t;

/* Expert cache slot states */
#define Q4_SLOT_EMPTY     0u
#define Q4_SLOT_LOADING   1u
#define Q4_SLOT_READY     2u
#define Q4_SLOT_PINNED    3u
#define Q4_SLOT_EVICTING  4u

/* Miss entry status */
#define Q4_MISS_PENDING   0u
#define Q4_MISS_READY     1u
#define Q4_MISS_OFFLOADED 2u /* Computed on CPU SME; partial output in cpu_offload_buf */
#define Q4_MISS_ERROR     3u

/* =========================================================================
 * Multi-fd RPCMEM Region Descriptor (64 bytes)
 * ========================================================================= */

typedef struct q4_mem_region_s {
    uint64_t host_vaddr;       /* Host userspace VA (informational; NEVER deref on DSP) */
    uint64_t dsp_vaddr;        /* Mapped cDSP VA (32-bit zero-extended to uint64_t) */
    uint64_t size_bytes;       /* Mapped byte length */
    uint64_t file_base_off;    /* Optional backing file offset if 1:1 slice */
    int32_t  dmabuf_fd;        /* Host DMA-BUF / rpcmem fd (-1 if unused) */
    uint32_t region_id;        /* Slot index 0..31 */
    uint32_t kind;             /* q4_region_kind_t */
    uint32_t flags;            /* Q4_RGN_FLAG_* */
    uint8_t  reserved[16];
} q4_mem_region_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_mem_region_t) == 64, "q4_mem_region_t must be 64 bytes");

/* =========================================================================
 * Multi-fd Expert-Cache Slot Table (lives in Q4_RGN_EXP_SLOT_TABLE)
 *
 * O(1) lookup table: layer_expert_to_slot[layer * 256 + expert] holds either
 * Q4_SLOT_INVALID (miss) or slot_idx in [0 .. max_slots - 1] (hit!).
 * Host manages LRU/clock eviction & assigns destination slots for misses.
 * ========================================================================= */

typedef struct q4_exp_slot_s {
    uint32_t packed_key;       /* (layer_id << 16) | expert_id; 0xFFFFFFFF if empty */
    uint32_t state;            /* Q4_SLOT_* (atomic) */
    uint32_t generation;       /* Incremented on every load into this slot */
    uint32_t ref_count;        /* Non-zero while DSP DMA/compute is reading slot */
    uint64_t dsp_vaddr;        /* Direct 4KB-aligned DSP VA of expert payload */
    uint32_t region_id;        /* Owning Q4_RGN_EXPERT_CACHE region index */
    uint32_t byte_size;        /* Capacity / current expert total_bytes (4KB multiple) */
} q4_exp_slot_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_exp_slot_t) == 32, "q4_exp_slot_t must be 32 bytes");

typedef struct q4_exp_cache_hdr_s {
    Q4_IPC_ALIGNAS(128) uint32_t magic;        /* 0x43584534u ("4EXC") */
    uint32_t version;                          /* Q4_IPC_ABI_VERSION */
    uint32_t max_slots;                        /* Number of q4_exp_slot_t entries */
    uint32_t n_pinned_slots;                   /* Permanently resident hot slots */
    uint32_t slot_stride_bytes;                /* 0 if variable-sized, else uniform slot stride */
    uint32_t n_layers_indexed;                 /* 40 or 41 */
    uint32_t n_experts_per_layer;              /* 256 */
    uint32_t flags;
    uint64_t lookup_table_off;                 /* Byte offset of uint32_t[n_layers * 256] */
    uint64_t slots_off;                        /* Byte offset of q4_exp_slot_t[max_slots] */
    uint64_t total_pool_bytes;                 /* Sum across all Q4_RGN_EXPERT_CACHE regions */
    uint64_t total_hits;                       /* Atomic telemetry */
    uint64_t total_misses;                     /* Atomic telemetry */
    uint8_t  reserved[128 - 72];
} q4_exp_cache_hdr_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_exp_cache_hdr_t) == 128, "q4_exp_cache_hdr_t must be 128 bytes");

/* =========================================================================
 * Per-Layer Hit-First / Miss-Overlap Mailbox (embedded in q4_ipc_ring_t)
 *
 * Protocol per MoE layer L:
 *   1. DSP runs router for all K tokens, forms deduplicated unique experts set.
 *   2. DSP probes layer_expert_to_slot[L*256 + e]:
 *        - Hits: queued locally in DSP hit list (pin ref_count if dynamic).
 *        - Misses: DSP writes entries[0..n_misses-1] (layer_id, expert_id,
 *          file_offset, total_bytes, status=PENDING), clears host_ready_bitmap,
 *          and executes release-store dsp_req_seq++.
 *   3. IMMEDIATELY (without blocking!), DSP computes shared expert + ALL hit
 *      routed experts via uDMA ping-pong into VTCM.
 *   4. In parallel, ARM64 host wakes on dsp_req_seq, assigns/evicts cache slots
 *      (or computes on Oryon SME if Q4_ACCEL_CPU_SME_COLD_EXP), issues parallel
 *      O_DIRECT preads, syncs DMA-BUF cache, fills slot_dsp_vaddr + status=READY,
 *      and atomically sets bit i in host_ready_bitmap[i >> 6].
 *   5. As DSP finishes hits, it drains any bit set in host_ready_bitmap[0..3]
 *      incrementally (no barrier waiting for all misses!) until all n_misses
 *      complete or host_err_count > 0.
 * ========================================================================= */

/* Miss mailbox req_flags bits (q4_miss_mailbox_t.req_flags) */
#define Q4_MB_FLAG_MTP_LAYER   (1u << 0)
#define Q4_MB_FLAG_CPU_SME     (1u << 1)
#define Q4_MB_FLAG_KV_EVICT    (1u << 2) /* Wave-9 1M KV: evict 64-tok ring page to host spill */
#define Q4_MB_FLAG_KV_FETCH    (1u << 3) /* Wave-9 1M KV: gather cold R=4 blocks into Gather Arena */
#define Q4_MB_FLAG_PREFILL_GPU (1u << 4) /* Wave-10 V5: entries include peeled T2 dma40 FITQ experts for Adreno GPU (K=1..64 via cw[]) */
#define Q4_MB_FLAG_EMBD_FETCH  (1u << 5) /* EG-B5 DFly2: host reads FP32 token_embd[layer_id][0..n_misses-1] into &mb->entries[0] */

/* Wave-9 1M QSA KV Paging Descriptor (128 B, stored inside Q4_RGN_KV_CACHE;
 * DSP VA placed in q4_state_desc_t.qsa_k_idx_pending @72 when max_ctx > 16384) */
#define Q4_KV_PAGING_MAGIC     0x50564B34u /* "4KVP" */
#define Q4_KV_PAGING_VER       1u
#define Q4_KVP_FLAG_EXT40_IDX  (1u << 0) /* idx_ext40_vaddr backs ix_pooled via uDMA desc_type=10 */
#define Q4_KVP_FLAG_IDX_INT8   (1u << 1) /* Optional 130 B/blk INT8+FP16 indexer */
#define Q4_KV_GATHER_TAG       0x80000000u /* Tagged cell ID inside Shared Gather Arena */

typedef struct q4_kv_paging_desc_s {
    uint32_t magic;                /* @0   Q4_KV_PAGING_MAGIC ("4KVP") */
    uint32_t version;              /* @4   1 */
    uint32_t logical_max_ctx;      /* @8   Up to 1,048,576 (1M) */
    uint32_t ring_cap_toks;        /* @12  14,336 (multiple of 64; >= 256) */
    uint32_t verify_runway_toks;   /* @16  64 (reserved uncommitted slots for 0-diff VERIFY_NOMUT) */
    uint32_t gather_cap_blocks;    /* @20  4,096 (16,384 tokens) */
    uint32_t flags;                /* @24  Q4_KVP_FLAG_* */
    uint32_t kv_slab_region_id;    /* @28  Q4_RGN_KV_CACHE slot in ring->regions[] */
    uint64_t gather_k_vaddr;       /* @32  DSP VA of Shared Gather Arena K plane (128B aligned) */
    uint64_t gather_v_vaddr;       /* @40  DSP VA of Shared Gather Arena V plane (128B aligned) */
    uint64_t gather_s_vaddr;       /* @48  DSP VA of Shared Gather Arena Scales plane (128B aligned) */
    uint64_t idx_ext40_vaddr;      /* @56  Optional 40-bit EXT_VA40 indexer slab (0 = DSP heap) */
    uint64_t idx_layer_stride_b;   /* @64  Byte stride between QSA slots inside idx_ext40_vaddr */
    uint32_t idx_cap_blocks;       /* @72  Committed block capacity per layer in idx_ext40_vaddr */
    uint32_t reserved[13];         /* @76..127 */
} q4_kv_paging_desc_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_kv_paging_desc_t) == 128, "q4_kv_paging_desc_t must be 128 bytes");

/* Completion flags (q4_cpl_t.flags) */
#define Q4_CPL_FLAG_GREEDY_INLINE    (1u << 0)  /* greedy_toks[0..7] & greedy_top1_f16[0..7] populated inline */
#define Q4_CPL_FLAG_DRAFT_TOP2       (1u << 1)  /* Wave-14C-2: Q4_RGN_IO_CTRL holds draft_toks_top2 + draft_p{1,2}_f16 */
#define Q4_CPL_FLAG_ASTRA_TREE       (1u << 2)  /* EG-B3: DSP built ancestor-closed K<=8 Astra-Tree (cpl->out_val[0..2] + io_ctrl) */

/* Q4_OP_PING capability bits advertised non-destructively in cpl->flags (0 on legacy skels) */
#define Q4_DSP_CAP_SPEC_COMMIT_DRAFT (1u << 8)  /* Wave-15A-2: Q4_OP_SPEC_COMMIT_AND_DRAFT (19) + Q4_RGN_IO_CTRL */
#define Q4_DSP_CAP_TWO_PASS_DENSE    (1u << 9)  /* Wave-13C: Q4_OP_TWO_PASS_DENSE_PRE (25) / POST (26) */
#define Q4_DSP_CAP_TREE_VERIFY_K8    (1u << 10) /* Wave-14C-2: Q4_STEP_FLAG_TREE_VERIFY + Q4_CPL_FLAG_DRAFT_TOP2 */
/* bit 15 reserved by Q4_DSP_CAP_PREFETCH_D05 (src/q4_runtime.h) */
#define Q4_DSP_CAP_Q4PC_SLOT         (1u << 16) /* v2.0 BS-S1: Q4_OP_Q4PC_SLOT_OP (29) uDMA multi-slot L0/L1 save/restore */
#define Q4_DSP_CAP_M1_M3_HMX_VERIFY  (1u << 17) /* v2.0 M1+M2+M3: HMX lm_head + FITQ-t4 W8A8 + nt>=3 HMX MoE verify */
/* bits 18..20: TWO_PASS_GDN_FULL_STOK (18), TWO_PASS_QSA_FULL_STOK (19), V85_12MB_VTCM (20) */
#define Q4_DSP_CAP_DF2_GRAMMAR_MASK  (1u << 21) /* EG-A5: cmd->grammar_mask_vaddr on-DSP valid-token bitmasking before DFlash2 top-16 */
#define Q4_DSP_CAP_ASTRA_TREE_K8     (1u << 22) /* EG-B3: General ancestor-closed K<=8 Astra-Tree draft + multi-way verify */
#define Q4_DSP_CAP_HC_FFN_PREFETCH   (1u << 23) /* EG-B4: Zero-shot L->L+1 hc_ffn + router top-16 cold-miss (<=4/layer) prefetch */
#define Q4_DSP_CAP_DFLY2             (1u << 24) /* EG-B5: Q4DY Zero-KV QSA DFly2 drafter (Q4_OP_DFLY2_LOAD=27 / DRAFT=28) */
#define Q4_DSP_CAP_TWO_PASS_QSA_FULL_STOK_MROPE3D (1u << 25) /* V7 Wave-13C: full-s_tok QSA accepts Q4_STEP_FLAG_MROPE_3D via arena pos_3d */

/* EG-B5 DFly2 Q4_OP_DFLY2_LOAD (arg[1]) & Q4_OP_DFLY2_DRAFT (arg[0], arg[3]) constants */
#define Q4_DFLY2_LOAD_VERIFY_CRC     (1ULL << 0) /* Verify full Q4DY payload CRC32 at load time (header CRC always verified) */
#define Q4_DFLY2_DRAFT_SKIP_STAGE_C  (1ULL << 0) /* Debug/A-B: emit Stage-B shortlist argmax without Stage-C correction */
#define Q4_DFLY2_DRAFT_EXACT_LMHEAD  (1ULL << 1) /* Debug/A-B: bypass Stage-B W2 shortlist and run exact full lm_head per slot */
#define Q4_DFLY2_DEFAULT_SHORTLIST_M 64u         /* Validated 100.00% AL retention @ M=64 (EG-B5 Rule-1 GO gate) */
#define Q4_DFLY2_MIN_SHORTLIST_M     32u
#define Q4_DFLY2_MAX_SHORTLIST_M     128u

/* EG-A5: On-DSP DFlash2 grammar FSM bitmask contract (cmd->grammar_mask_vaddr @248, cmd->arg[7]).
 *   Layout:   packed little-endian uint64_t[Q4_GRAMMAR_MASK_WORDS(V)] (matches q4_grammar_fsm_build_mask()).
 *             V=248,320 -> 3,880 words = 31,040 B (~30.3 KiB), 8B-aligned (128B recommended).
 *   Polarity: ((mask[v >> 6] >> (v & 63u)) & 1ULL) != 0ULL => token v ALLOWED;
 *             0 => token v ILLEGAL (masked to -inf / excluded BEFORE top-16 selection).
 *   Zero VA:  grammar_mask_vaddr == 0ULL disables masking with 0 B overhead & 0-ULP unchanged output.
 *   Scope:    default (arg[7] bit 1 == 0) masks ALL draft rows 0..ndraft-1;
 *             set Q4_DF2_ARG7_GMASK_POS0_ONLY to mask ONLY draft position 0 (leaving pos 1..ndraft-1 unconstrained). */
#define Q4_GRAMMAR_MASK_WORDS(V)     (((uint32_t)(V) + 63u) >> 6)
#define Q4_GRAMMAR_MASK_BYTES(V)     (Q4_GRAMMAR_MASK_WORDS(V) * 8u)
#define Q4_DF2_ARG7_EMBD_BF16        (1ULL << 0) /* embd_in_vaddr / arg[1] mask_embd are BF16 instead of FP32 */
#define Q4_DF2_ARG7_GMASK_POS0_ONLY  (1ULL << 1) /* Apply grammar_mask_vaddr to draft pos 0 ONLY (else all 0..ndraft-1) */
#define Q4_DF2_ARG7_ASTRA_TREE_K8    (1ULL << 2) /* EG-B3: Build optimal ancestor-closed K<=8 Astra-Tree on DSP */

/* EG-B4: Zero-shot L->L+1 hc_ffn + router cold-miss prefetch constants (q4_d05_mailbox_t.flags bit 3) */
#define Q4_D05_FLAG_ZERO_SHOT_HC_FFN (1u << 3)   /* cands[0..n_cands-1] are zero-shot top-16 cold misses (<=4), no MLP/payload */
#define Q4_D05_ZEROSHOT_TOP_K        16u         /* Top-16 candidate pool from layer L+1 router logits */
#define Q4_D05_ZEROSHOT_MAX_COLD     4u          /* Hard cap <= 4 cold-miss prefetch hints per layer to protect UFS IOPS */

/* =========================================================================
 * BS-S1 v2 DSP-Local Q4PC Checkpoint Slot Header (128 B @ aux_vaddr + 0)
 *
 * Contiguous 128B-aligned payload sections starting at +128:
 *   gdn_s | gdn_conv | ple_conv | qsa_k_idx_pending | df_kv_ring | df_ring_tags
 * (0 B QSA KV copy: host invokes RESTORE only when append-only KV [0..seq_len-1]
 *  is intact and unwrapped; otherwise falls back cleanly to Q4_OP_SYNC_STATE.)
 * ========================================================================= */

#define Q4_PC_SLOT_MAGIC             0x53503451u /* "Q4PS" LE */
#define Q4_PC_SLOT_VER               1u
#define Q4_PC_SLOT_SAVE              0u          /* cmd->arg[0]: snapshot active state -> aux_vaddr */
#define Q4_PC_SLOT_RESTORE           1u          /* cmd->arg[0]: verify header & uDMA-restore -> state */
#define Q4_PC_SLOT_FLAG_GDN_F16      (1u << 0)   /* gdn_s stored as FP16 (else FP32) */
#define Q4_PC_SLOT_FLAG_HAS_DF       (1u << 1)   /* df_kv_ring + df_ring_tags sections present */

typedef struct q4_pc_slot_hdr_s {
    uint32_t magic;            /* @0   Q4_PC_SLOT_MAGIC ("Q4PS" = 0x53503451u) */
    uint32_t ver;              /* @4   Q4_PC_SLOT_VER (1) */
    uint32_t seq_len;          /* @8   Committed trunk sequence length */
    uint32_t mtp_seq_len;      /* @12  Committed MTP KV length */
    uint32_t df_ctx_len;       /* @16  Committed DFlash2 context length */
    uint32_t df_epoch;         /* @20  DFlash2 ring tag epoch */
    uint32_t gdn_s_b;          /* @24  GDN recurrent state S byte length */
    uint32_t gdn_conv_b;       /* @28  GDN causal conv history byte length */
    uint32_t ple_conv_b;       /* @32  Layer-1 Engram PLE conv history byte length */
    uint32_t qsa_pend_b;       /* @36  QSA pending R=4 block indexer accum byte length */
    uint32_t df_kv_b;          /* @40  DFlash2 sliding-window KV ring byte length */
    uint32_t df_tags_b;        /* @44  DFlash2 ring position/epoch tags byte length */
    uint32_t total_b;          /* @48  Total slot bytes (128 + sum of 128B-aligned sections) */
    uint32_t flags;            /* @52  Q4_PC_SLOT_FLAG_* (b0=gdn_f16, b1=has_df) */
    uint32_t rsv[18];          /* @56..127 Zero-padded to 128 B */
} q4_pc_slot_hdr_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_pc_slot_hdr_t) == 128, "q4_pc_slot_hdr_t must be 128 bytes");

/* =========================================================================
 * Wave-15A-2 / 14C-2: 128 KiB Fast-Sync Control + Decode I/O Slab (Q4_RGN_IO_CTRL)
 * ========================================================================= */

#define Q4_IO_CTRL_MAGIC             0x434F4934u /* "4IOC" */
#define Q4_IO_CTRL_VER               1u
#define Q4_IO_CTRL_TOTAL_BYTES       131072u     /* Exact 128 KiB */
#define Q4_IO_CTRL_FLAG_MASK_VALID   (1u << 0)
#define Q4_IO_CTRL_FLAG_WANT_TOP2    (1u << 1)
#define Q4_IO_CTRL_FLAG_ASTRA_TREE   (1u << 2) /* EG-B3: io_ctrl populated with ancestor-closed K<=8 Astra-Tree */

typedef struct q4_io_ctrl_hdr_s {
    uint32_t magic;            /* @0   Q4_IO_CTRL_MAGIC ("4IOC") */
    uint32_t version;          /* @4   1 */
    uint32_t flags;            /* @8   Q4_IO_CTRL_FLAG_* */
    uint32_t mask_token_id;    /* @12  Cached DFlash2 mask_id (e.g., 248070) */
    uint32_t commit_count;     /* @16  n_keep committed (1..8) */
    uint32_t draft_steps;      /* @20  Requested next draft_n (0..7) */
    uint32_t taps_pos_start;   /* @24  Base logical pos for DFlash2 context ingest */
    uint32_t taps_flags;       /* @28  bit0=taps_dsp_local, bit1=tree_compact */
    uint32_t anchor_token_id;  /* @32  Next cycle anchor token ID */
    uint32_t draft_n_out;      /* @36  DSP-written actual drafted count */
    uint8_t  win_path[8];      /* @40..47  Winning tree node indices (Wave-14C-2) */
    uint8_t  tree_parent[8];   /* @48..55  Echo/staging of active tree parent_idx */
    uint8_t  tree_depth[8];    /* @56..63  Echo/staging of active tree depth */
    uint8_t  reserved[64];     /* @64..127 Zero-padded to 128 B */
} q4_io_ctrl_hdr_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_io_ctrl_hdr_t) == 128, "q4_io_ctrl_hdr_t must be 128 bytes");

typedef struct q4_io_ctrl_slab_s {
    /* [0 .. 127] Control & metadata header (128 B) */
    q4_io_ctrl_hdr_t hdr;

    /* [128 .. 255] Input & output token ID arrays (128 B) */
    uint32_t tokens_in[16];          /* @128..191  Input token IDs for verify (K <= 8) */
    uint32_t out_tokens[16];         /* @192..255  Legacy mirror of argmax / drafted IDs */

    /* [256 .. 383] 3D M-RoPE positions for decode/verify (128 B) */
    int32_t  pos_3d[8][3];           /* @256..351  96 B */
    uint8_t  pad_pos[32];            /* @352..383 */

    /* [384 .. 511] Speculative verify & top-2 draft handoff (128 B) */
    uint32_t verified_tokens[8];     /* @384..415  Target argmax tokens */
    uint32_t draft_toks_top1[8];     /* @416..447  DFlash2 top-1 drafted IDs [0..6] */
    uint32_t draft_toks_top2[8];     /* @448..479  DFlash2 runner-up IDs [0..6] (Wave-14C-2) */
    uint16_t draft_p1_f16[8];        /* @480..495  Top-1 selector probability (FP16) */
    uint16_t draft_p2_f16[8];        /* @496..511  Top-2 selector probability (FP16) */

    /* [512 .. 4,607] Next-cycle DFlash2 anchor embedding (4,096 B) */
    uint16_t anchor_embd_bf16[2048]; /* @512..4607 Single BF16 row for next anchor token */

    /* [4,608 .. 8,703] Persistent DFlash2 mask_id embedding (4,096 B, written ONCE at init!) */
    uint16_t mask_embd_bf16[2048];   /* @4608..8703 Cached BF16 row for mask_token_id */

    /* [8,704 .. 41,471] Verify input token embeddings K <= 8 (32,768 B) */
    uint16_t embd_in_bf16[8][2048];  /* @8704..41471 BF16 rows for verify block */

    /* [41,472 .. 74,239] Layer-1 Engram PLE rows K <= 8 (32,768 B) */
    uint16_t ple_emb_bf16[8][2048];  /* @41472..74239 Host O_DIRECT gathered BF16 PLE */

    /* [74,240 .. 107,007] Optional FP32 override staging K <= 4 (32,768 B) */
    float    embd_in_f32[4][2048];   /* @74240..107007 */

    /* [107,008 .. 131,071] Reserved aligned headroom (24,064 B) */
    uint8_t  reserved[24064];
} q4_io_ctrl_slab_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_io_ctrl_slab_t) == 131072, "q4_io_ctrl_slab_t must be 128 KiB");

typedef struct q4_miss_entry_s {
    uint16_t layer_id;         /* Written by DSP */
    uint16_t expert_id;        /* Written by DSP */
    uint32_t token_mask_lo;    /* Bit t=1 if batch token t (0..31) routed here */
    uint64_t file_offset;      /* Written by DSP (4KB aligned .q4rm offset) */
    uint64_t slot_dsp_vaddr;   /* Written by Host before setting ready bitmap bit */
    uint32_t total_bytes;      /* Written by DSP (4KB multiple) */
    uint32_t assigned_slot;    /* Written by Host (slot index, or Q4_SLOT_INVALID) */
} q4_miss_entry_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_miss_entry_t) == 32, "q4_miss_entry_t must be 32 bytes");

typedef struct q4_miss_mailbox_s {
    /* Cacheline 0: DSP -> Host request trigger (128 B) */
    Q4_IPC_ALIGNAS(128) uint64_t dsp_req_seq;  /* Monotonic atomic release-store */
    uint32_t layer_id;
    uint32_t n_misses;                         /* 0..256 */
    uint32_t n_hits;                           /* Informational */
    uint32_t batch_k;
    uint32_t req_flags;                        /* Bit 0: MTP layer; Bit 1: allow CPU SME offload */
    uint32_t pad_dsp0;
    uint64_t cpu_x_moe_dsp_vaddr;              /* Optional input x[K,2048] if SME offload */
    uint64_t cpu_y_out_dsp_vaddr;              /* Optional partial y[K,2048] from SME offload */
    uint8_t  pad_dsp[128 - 48];

    /* Cacheline 1: Host -> DSP incremental completion bitmap (128 B) */
    Q4_IPC_ALIGNAS(128) uint64_t host_ack_seq; /* Set equal to dsp_req_seq when ALL done */
    uint64_t host_ready_bitmap[Q4_MISS_BITMAP_WORDS]; /* Bit i = entry i READY (atomic OR) */
    uint64_t host_offload_bitmap[Q4_MISS_BITMAP_WORDS];/* Bit i = entry i computed by CPU SME */
    uint32_t host_err_count;
    int32_t  host_last_errno;
    uint64_t host_io_bytes;                    /* UFS bytes read for this request */
    uint64_t host_io_ns;                       /* Host measured O_DIRECT elapsed ns */
    uint8_t  pad_host[128 - 96];

    /* Entries payload (256 * 32 B = 8,192 B) */
    q4_miss_entry_t entries[Q4_MAX_MISSES_PER_LAYER];
} q4_miss_mailbox_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_miss_mailbox_t) == 8448, "q4_miss_mailbox_t must be 8448 bytes");

/* =========================================================================
 * Model Runtime State Descriptor (256 bytes, all DSP virtual addresses)
 * ========================================================================= */

typedef struct q4_state_desc_s {
    /* Gated DeltaNet recurrent states (30 layers) */
    uint64_t gdn_s_vaddr;          /* [30, 32, 128, 128] FP32 (60 MiB) or FP16 (30 MiB) */
    uint64_t gdn_conv_vaddr;       /* [30, 3, 8192] FP32 causal conv history (2.81 MiB) */
    uint64_t gdn_shadow_s_vaddr;   /* Non-mutating verify shadow/replay buffer */
    uint64_t gdn_shadow_conv_vaddr;/* [30, 3 + K_max, 8192] verify conv shadow */

    /* QSA Sparse Attention KV + Block Indexer cache (10 trunk layers) */
    uint64_t qsa_k_vaddr;          /* [10, max_ctx, 2, 256] (FP16 or INT8) */
    uint64_t qsa_v_vaddr;          /* [10, max_ctx, 2, 256] (FP16 or INT8) */
    uint64_t qsa_kv_scale_vaddr;   /* Per-token/head FP16 scales when INT8_SYM */
    uint64_t qsa_k_idx_vaddr;      /* [10, max_ctx/4, 128] FP16/INT8 compressed keys */
    uint64_t qsa_k_idx_pending;    /* [10, 4, 128] FP32 partial current R=4 block accum */

    /* Layer-1 Engram / PLE conv1d state */
    uint64_t ple_conv_hist_vaddr;  /* [9, 8192] FP32 causal history (dilation=3, k=4) */
    uint64_t ple_shadow_hist_vaddr;/* [9 + K_max, 8192] verify rollback shadow */
    uint64_t ple_emb_in_vaddr;     /* [K_max, 2048] BF16/F32 gathered by host O_DIRECT */

    /* MTP blk.40 state & handoff */
    uint64_t mtp_k_vaddr;          /* [max_ctx, 2, 256] */
    uint64_t mtp_v_vaddr;          /* [max_ctx, 2, 256] */
    uint64_t mtp_kv_scale_vaddr;
    uint64_t mtp_k_idx_vaddr;      /* [max_ctx/4, 128] */
    uint64_t r_trunk_save_vaddr;   /* [K_max, 4, 2048] FP32 post-layer-39 stream state */

    /* DFlash2 state & tap handoff */
    uint64_t df_kv_ring_vaddr;     /* [5, 2, 2064, 2, 128] FP16 (K & V sliding ring) */
    uint64_t df_ring_tag_vaddr;    /* int32_t[2064] position/epoch validity tags */
    uint64_t df_taps_vaddr;        /* [K_max, 5, 2048] FP16/FP32 block-input taps */
    uint64_t df_conv_state_vaddr;  /* Dynamic 2-tap conv state if any */

    /* Active sequence counters & format flags */
    uint32_t max_ctx_len;          /* Allocated KV capacity (e.g. 4096, 8192, 32768) */
    uint32_t seq_len;              /* Current committed trunk sequence length */
    uint32_t mtp_seq_len;          /* Current committed MTP KV length */
    uint32_t df_ctx_len;           /* Current committed DFlash2 context length */
    uint32_t df_epoch;             /* Ring tag epoch counter */
    uint32_t kv_format;            /* Q4_KV_FMT_* */
    uint32_t gdn_state_dtype;      /* 0=F32 (default, exact), 1=F16 */
    uint32_t pending_verify_k;     /* Uncommitted verify batch K awaiting COMMIT_STATE */

    /* Metadata & table pointers (DSP VA) */
    uint64_t rm_header_vaddr;
    uint64_t tensor_dir_vaddr;
    uint64_t expert_dir_vaddr;
    uint64_t exp_cache_hdr_vaddr;
    uint64_t df_header_vaddr;
    uint64_t df_tensor_dir_vaddr;

    uint8_t  reserved[256 - 248];
} q4_state_desc_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_state_desc_t) == 256, "q4_state_desc_t must be 256 bytes");

/* =========================================================================
 * Hardware Pcycle & Telemetry Profiling Counters (256 bytes)
 * All *_pcycles come from Hexagon hardware UP/PCYCLE counter (Q6_P_pcycle / s31:30).
 * ========================================================================= */

typedef struct q4_prof_s {
    uint64_t total_pcycles;
    uint64_t hc_pcycles;               /* Hyper-Connections pre/post mix + norm + inject */
    uint64_t gdn_proj_pcycles;         /* attn_qkv_gate + ssm_beta_alpha + ssm_out */
    uint64_t gdn_conv_pcycles;         /* Depthwise causal conv1d + SiLU */
    uint64_t gdn_rec_pcycles;          /* DeltaNet recurrence or WY chunked HMX */
    uint64_t gdn_norm_gate_pcycles;    /* L2 norm + gated RMSNorm */
    uint64_t qsa_proj_pcycles;         /* attn_q/k/v/output + QK norm + IMRoPE */
    uint64_t qsa_idx_pcycles;          /* R=4 block indexer compress + score + top-512 */
    uint64_t qsa_attn_pcycles;         /* Sparse GQA attention + output gate */
    uint64_t ple_pcycles;              /* Layer-1 Engram key/val + signed-sqrt gate + conv1d */
    uint64_t moe_router_pcycles;       /* Router matmul + softmax + top-8 + grouping */
    uint64_t moe_shared_pcycles;       /* Shared expert + sigmoid gate */
    uint64_t moe_routed_hit_pcycles;   /* Compute on cached hit routed experts */
    uint64_t moe_miss_wait_pcycles;    /* Idle spin waiting for host O_DIRECT misses */
    uint64_t moe_routed_miss_pcycles;  /* Compute on freshly loaded miss experts */
    uint64_t lm_head_pcycles;          /* output_hc + 248320-row lm_head */
    uint64_t mtp_pcycles;              /* blk.40 catch-up or draft */
    uint64_t dflash2_pcycles;          /* DFlash2 context or 8-token draft block */
    uint64_t dma_wait_pcycles;         /* Time blocked in Q6_R_dmwait() */
    uint64_t fwht_pcycles;             /* On-the-fly activation FWHT-64/128 transforms */
    uint64_t hmx_pcycles;              /* Active HMX croton dispatch time */
    uint64_t ddr_bytes_read;           /* Estimated weight + state + KV bytes read */
    uint64_t ufs_bytes_read;           /* Reported miss expert bytes read from UFS */
    uint32_t exp_hits;                 /* Unique expert cache hits in this step */
    uint32_t exp_misses;               /* Unique expert cache misses in this step */
    uint32_t exp_sme_offloaded;        /* Experts computed by CPU SME */
    uint32_t exp_unique_total;         /* Sum of unique routed experts across 40 layers */
    uint32_t dsp_clk_mhz;              /* Active cDSP clock snapshot */
    uint32_t vtcm_used_kib;            /* Peak VTCM KiB used */
    uint32_t dcvs_corner;              /* Active HAP_DCVS_VCORNER_* */
    uint32_t active_threads;           /* Active worker threads during this call */
    uint32_t scalar_fallbacks;         /* offset 216: non-ref scalar GEMM fallbacks (was reserved[0]) */
    uint32_t tile32_scalar_fallbacks;  /* offset 220: non-ref TILE32 scalar fallbacks (was reserved[1]) */
    uint32_t reserved[8];              /* offset 224..255 */
} q4_prof_t;

typedef q4_prof_t q4_prof_counters_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_prof_t) == 256, "q4_prof_t must be 256 bytes");

/* =========================================================================
 * Command Slot (256 bytes) & Completion Slot (384 bytes)
 * ========================================================================= */

typedef struct q4_cmd_s {
    /* [0..63] Control & dimensions */
    uint64_t seq;                  /* Monotonic command sequence number */
    uint32_t opcode;               /* q4_op_t */
    uint32_t flags;                /* Q4_STEP_FLAG_* */
    uint32_t batch_k;              /* 1..64 tokens (1=decode, 8=DFlash2 verify, 64=prefill) */
    uint32_t pos_start;            /* Starting logical sequence position */
    uint32_t n_keep;               /* For Q4_OP_COMMIT_STATE: 1..pending_verify_k */
    uint32_t draft_steps;          /* For MTP_DRAFT (1..4) or DFLASH2_DRAFT (1..7) */
    uint32_t layer_id;             /* For DEBUG_DUMP_TENSOR / STOP_AFTER_LAYER */
    uint32_t debug_point;          /* q4_debug_point_t or kernel_id for BENCH_KERNEL */
    uint32_t accel_mask;           /* Q4_ACCEL_* */
    uint32_t checkpoint_slot;      /* For STATE_SAVE / STATE_RESTORE */
    uint32_t anchor_token_id;      /* For DFLASH2_DRAFT / MTP_DRAFT */
    uint32_t mrope_mode;           /* @52: 0=1D text (t=h=w=pos), 1=3D pos_3d_vaddr [K,3] (Q4_STEP_FLAG_MROPE_3D) */
    uint32_t region_id;            /* For REGISTER_MEM */
    uint32_t power_mode;           /* For SET_POWER_MODE (0=idle, 1=turbo) */

    /* [64..159] DSP virtual addresses of I/O buffers (12 x uint64_t = 96 B) */
    uint64_t tokens_vaddr;         /* @64: uint32_t[batch_k] input token IDs (keep 248056 for PLE) */
    uint64_t embd_in_vaddr;        /* @72: [batch_k, 2048] BF16/F32 (FP32 when Q4_STEP_FLAG_EMBD_OVERRIDE) */
    uint64_t pos_3d_vaddr;         /* @80: Optional int32_t[batch_k, 3] interleaved M-RoPE (t, h, w) */
    uint64_t ple_emb_vaddr;        /* [batch_k, 2048] BF16/F32 gathered Engram rows */
    uint64_t hidden_out_vaddr;     /* [batch_k, 2048] FP32 final hidden (for GPU lm_head!) */
    uint64_t logits_out_vaddr;     /* [out_rows, vocab] FP32 output logits */
    uint64_t top16_ids_vaddr;      /* uint32_t[batch_k, 16] (DFlash2 selector input) */
    uint64_t top16_vals_vaddr;     /* float[batch_k, 16]    (DFlash2 selector input) */
    uint64_t out_tokens_vaddr;     /* uint32_t[batch_k or draft_steps] argmax/drafted IDs */
    uint64_t dump_vaddr;           /* Destination buffer for DEBUG_DUMP_TENSOR */
    uint64_t dump_max_bytes;       /* Capacity of dump_vaddr */
    uint64_t aux_vaddr;            /* Extra op-specific buffer (e.g. bench weights) */

    /* [160..223] Generic op arguments (8 x uint64_t = 64 B) */
    uint64_t arg[8];               /* e.g. BENCH_KERNEL: [qtype, M, N, K, iters, layout, fwht, flags] */

    /* [224..255] Sampling / layer-slice / MoE top-k calibration / reserved (32 B) */
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint32_t rng_seed;
    uint16_t start_layer;          /* offset 240: half-open [start_layer, end_layer) when LAYER_RANGE set */
    uint16_t end_layer;            /* offset 242: exclusive end (0 -> n_layers; 1..n_layers) */
    uint8_t  moe_top_k;            /* offset 244: 0 => model default (8); 1..16 => active test-time r */
    uint8_t  moe_norm_cal;         /* offset 245: Q4_MOE_CAL_OFF (0) | Q4_MOE_CAL_TOKEN_ALPHA (1) */
    uint8_t  moe_k_train;          /* offset 246: 0 => model default (8); 1..16 => training k_train */
    uint8_t  prefill_gpu_pct;      /* offset 247: Wave-10 V5: 0=off, 1..80 => % of K>=16 T2 dma40 FITQ experts peeled to GPU */
    uint64_t grammar_mask_vaddr;   /* offset 248..255: EG-A5 optional DSP VA of uint64_t[ceil(V/64)] valid-token bitmask (0=off) */
} q4_cmd_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_cmd_t) == 256, "q4_cmd_t must be 256 bytes");

typedef struct q4_cpl_s {
    /* [0..127] Result metadata (128 B) */
    uint64_t seq;                  /* Matches q4_cmd_t.seq */
    uint32_t opcode;               /* Matches q4_cmd_t.opcode */
    int32_t  status;               /* q4_status_t (0 = Q4_OK) */
    int32_t  hw_err_code;          /* QuRT / HAP / uDMA raw code if status < 0 */
    uint32_t n_out;                /* Count of output tokens / bytes written to dump */
    uint64_t dsp_time_us;          /* Wall microseconds via qurt_sysclock_get_hw_ticks */
    uint64_t out_val[4];           /* e.g. state hash, pcycles/iter, vtcm_bytes, argmax */
    uint32_t out_seq_len;          /* Resulting committed seq_len */
    uint32_t out_mtp_seq_len;
    uint32_t out_df_ctx_len;
    uint32_t flags;                /* Q4_CPL_FLAG_* */
    uint32_t greedy_toks[8];       /* @80..111: inline argmax token IDs (Q4_CPL_FLAG_GREEDY_INLINE) */
    uint16_t greedy_top1_f16[8];   /* @112..127: inline top-1 FP16 logits (Q4_CPL_FLAG_GREEDY_INLINE) */

    /* [128..383] Embedded hardware profiling counters (256 B) */
    q4_prof_t prof;
} q4_cpl_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_cpl_t) == 384, "q4_cpl_t must be 384 bytes");

/* =========================================================================
 * Top-Level Persistent SPSC Ring Buffer (fits inside 64 KiB uncached RPCMEM!)
 *
 * Total size:
 *   header(128) + host_ctrl(128) + dsp_ctrl(128) + regions(32*64 = 2048)
 *   + state(256) + miss_mb(8448) + cmds(64*256 = 16384) + cpls(64*384 = 24576)
 *   = 52,096 bytes (~50.88 KiB; allocate 65,536 B / 64 KiB RPCMEM page-aligned!)
 * ========================================================================= */

typedef struct q4_ipc_ring_s {
    /* [0..127] Static ring header (written once by host before launching DSP loop) */
    Q4_IPC_ALIGNAS(128) uint32_t magic;        /* Q4_IPC_MAGIC ("4IPC") */
    uint32_t abi_version;                      /* Q4_IPC_ABI_VERSION */
    uint32_t ring_bytes;                       /* sizeof(q4_ipc_ring_t) = 52096 */
    uint32_t ring_cap;                         /* Q4_IPC_RING_CAP (64) */
    uint32_t doorbell_mode;                    /* q4_doorbell_mode_t */
    uint32_t spin_iters_before_yield;          /* e.g. 50000 */
    uint32_t requested_threads;                /* 0 = auto (all available HVX threads) */
    uint32_t n_regions;                        /* Active entries in regions[] */
    uint64_t dspqueue_id;                      /* Exported dspqueue ID if DOORBELL_DSPQUEUE */
    uint64_t watchdog_max_pcycles;             /* Max pcycles per spin-wait (0=DSP default <1s) */
    uint32_t fastrpc_qos_mode;                 /* offset 48: Q4_FASTRPC_QOS_* */
    uint32_t fastrpc_qos_us;                   /* offset 52: poll latency us (<= Q4_FASTRPC_QOS_MAX_US) */
    uint8_t  pad_hdr[128 - 56];

    /* [128..255] Host-owned atomic cacheline (written ONLY by ARM64 host) */
    Q4_IPC_ALIGNAS(128) uint64_t cmd_head;     /* Next slot host will publish (monotonic) */
    uint64_t cpl_tail;                         /* Next completion slot host will consume */
    uint32_t host_flags;                       /* Bit 0: active burst; Bit 1: log_verbose */
    uint32_t shutdown_req;                     /* Non-zero requests immediate exit */
    uint32_t abort_miss_wait;                  /* Emergency escape out of miss-wait spin */
    uint32_t pad_h0;
    uint8_t  pad_host_ctrl[128 - 32];

    /* [256..383] DSP-owned atomic cacheline (written ONLY by Hexagon v81 cDSP) */
    Q4_IPC_ALIGNAS(128) uint64_t cmd_tail;     /* Next command slot DSP will consume */
    uint64_t cpl_head;                         /* Next completion slot DSP will publish */
    uint32_t dsp_state;                        /* q4_dsp_state_t */
    uint32_t dsp_arch_rev;                     /* e.g. 0x81 or 0x0000cc81 */
    uint32_t dsp_clk_mhz;                      /* Measured/voted clock MHz */
    uint32_t vtcm_bytes;                       /* Acquired usable VTCM bytes */
    uint32_t hvx_threads;                      /* Active worker threads in DSP pool */
    uint32_t hmx_available;                    /* 1 if HMX locked & verified, else 0 */
    int32_t  last_error;                       /* Last q4_status_t error */
    uint32_t active_layer;                     /* Live progress heartbeat (0..40) */
    uint64_t heartbeat_pcycles;                /* Updated periodically for hang watchdogs */
    uint8_t  pad_dsp_ctrl[128 - 56];

    /* [384..2431] Multi-fd RPCMEM region table (32 * 64 B = 2,048 B) */
    q4_mem_region_t regions[Q4_MAX_MEM_REGIONS];

    /* [2432..2687] Runtime state descriptors (256 B) */
    q4_state_desc_t state;

    /* [2688..11135] Per-layer MoE miss-wait mailbox (8,448 B) */
    q4_miss_mailbox_t miss_mb;

    /* [11136..27519] Host -> DSP command slots (64 * 256 B = 16,384 B) */
    q4_cmd_t cmds[Q4_IPC_RING_CAP];

    /* [27520..52095] DSP -> Host completion slots (64 * 384 B = 24,576 B) */
    q4_cpl_t cpls[Q4_IPC_RING_CAP];
} q4_ipc_ring_t;

Q4_IPC_STATIC_ASSERT(sizeof(q4_ipc_ring_t) == 52096, "q4_ipc_ring_t must be 52096 bytes");
Q4_IPC_STATIC_ASSERT(sizeof(q4_ipc_ring_t) <= 65536, "q4_ipc_ring_t must fit inside 64 KiB");

/* =========================================================================
 * Inline Helpers
 * ========================================================================= */

static inline uint32_t q4_pack_expert_key(uint16_t layer_id, uint16_t expert_id) {
    return ((uint32_t)layer_id << 16) | (uint32_t)expert_id;
}

static inline uint16_t q4_unpack_expert_layer(uint32_t packed_key) {
    return (uint16_t)(packed_key >> 16);
}

static inline uint16_t q4_unpack_expert_id(uint32_t packed_key) {
    return (uint16_t)(packed_key & 0xFFFFu);
}

static inline uint32_t q4_va_is_ext40(uint64_t dsp_vaddr) {
    return ((dsp_vaddr >> 32) != 0ULL) ? 1u : 0u;
}

static inline uint64_t q4_pack_u8x8(const uint8_t v[8]) {
    uint64_t out = 0ULL;
    for (uint32_t i = 0u; i < 8u; i++) {
        out |= ((uint64_t)v[i]) << (8u * i);
    }
    return out;
}

static inline void q4_unpack_u8x8(uint64_t packed, uint8_t out[8]) {
    for (uint32_t i = 0u; i < 8u; i++) {
        out[i] = (uint8_t)((packed >> (8u * i)) & 0xFFu);
    }
}

#undef Q4_IPC_STATIC_ASSERT
#undef Q4_IPC_ALIGNAS

#ifdef __cplusplus
}
#endif

#endif /* Q4_IPC_H */

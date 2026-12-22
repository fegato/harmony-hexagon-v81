/*
 * tier2_gpu_internal.h - Internal vtable & shared helpers for Tier-2 GPU backends
 *                        (Vulkan 1.4 primary + OpenCL 3.0 fallback behind q4_tier2_gpu_t)
 *
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 */
#ifndef Q4_TIER2_GPU_INTERNAL_H
#define Q4_TIER2_GPU_INTERNAL_H

#include "q4_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_tier2_gpu_ops {
    const char *backend_name; /* "vulkan-1.4" | "opencl-3.0" */
    void     (*destroy)(void *impl);
    uint32_t (*register_chunks)(void *impl,
                                const q4_rpc_chunk_desc_t *chunks,
                                uint32_t num_chunks,
                                bool verbose);
    bool     (*is_iocoherent)(const void *impl);
    bool     (*supports_expert)(const void *impl,
                                const q4_expert_desc_t *ed,
                                const uint8_t *weights_ptr,
                                uint32_t inter_dim);
    int      (*submit_async)(void *impl,
                             const float *x_in,
                             const float *weights_in,
                             uint32_t batch_k,
                             const q4_tier2_job_t *jobs,
                             uint32_t n_jobs);
    int      (*wait_and_accum)(void *impl, float *y_out, uint32_t batch_k);
    void     (*set_idle)(void *impl);
    void     (*set_active)(void *impl);
    void     (*get_stats)(const void *impl, q4_tier2_gpu_stats_t *out);
    /* Engine v1.2.0 (#916): Pass B Vulkan CoopMat FP16 co-executor hooks (NULL on OpenCL) */
    bool     (*supports_coop_pass_b)(const void *impl);
    int      (*bind_pass_b_buffers)(void *impl,
                                    int32_t arena_dmabuf_fd,
                                    size_t  arena_size_bytes,
                                    size_t  x_moe_byte_off,
                                    int32_t ygpu_dmabuf_fd,
                                    size_t  ygpu_byte_off,
                                    size_t  ygpu_size_bytes,
                                    bool    verbose);
    int      (*submit_pass_b_async)(void *impl,
                                    uint32_t s_tok,
                                    const q4_pass_b_gpu_expert_t *experts,
                                    uint32_t n_experts,
                                    const uint16_t *csr_tok,
                                    const float *csr_w);
    /* v2.0 C6 (#1225/#1227): Offset-sliced Pass B launch for 2x1024 Ping-Pong Pass A || GPU Pass B */
    int      (*submit_pass_b_async_ex)(void *impl,
                                       uint32_t s_tok,
                                       uint32_t x_moe_tok_off,
                                       size_t   ygpu_byte_off,
                                       const q4_pass_b_gpu_expert_t *experts,
                                       uint32_t n_experts,
                                       const uint16_t *csr_tok,
                                       const float *csr_w);
    int      (*wait_pass_b)(void *impl);
    int      (*audit_pass_b_ex)(void *impl,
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
                                const float *csr_w);
    void     (*get_pass_b_prof)(const void *impl, q4_pass_b_gpu_prof_t *out);
    void     (*reset_pass_b_prof)(void *impl);
    /* #1718 EG-B11: Adreno 840 VK_QCOM_tile_memory_heap On-Chip GMEM QSA FlashAttention (NULL on OpenCL) */
    bool     (*supports_qsa_tile)(const void *impl, bool *out_tile_heap_active);
    int      (*run_qsa_attn)(void *impl,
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
                             bool *out_tile_heap_active);
} q4_tier2_gpu_ops_t;

struct q4_tier2_gpu {
    const q4_tier2_gpu_ops_t *ops;
    void                     *impl;
    bool                      auto_fallback_cl; /* HARMONY_GPU_BACKEND=auto selected Vulkan */
    uint32_t                  inter_dim;
    bool                      verbose;
};

/* OpenCL backend factory (implemented in src/tier2_gpu_cl.c) */
void *q4_tier2_gpu_cl_create_impl(uint32_t inter_dim,
                                  const char *opencl_so_path,
                                  bool verbose,
                                  const q4_tier2_gpu_ops_t **out_ops);

/* Vulkan 1.4 backend factory (implemented in src/tier2_gpu_vk.c) */
void *q4_tier2_gpu_vk_create_impl(uint32_t inter_dim,
                                  bool verbose,
                                  const q4_tier2_gpu_ops_t **out_ops);

uint32_t q4_tier2_gpu_vk_max_chunks(void);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TIER2_GPU_INTERNAL_H */

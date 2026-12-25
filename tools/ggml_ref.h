/* SPDX-License-Identifier: MIT */
/* Standalone exact GGML quantization / dequantization + FP32 GEMM reference library.
 * Used by pack_qwen4.c (bit-exact round-trip verification), pack_dflash2.py, and extract_golden.py.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define Q4_API __declspec(dllexport)
#else
#define Q4_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum ggml_qtype_id {
    GGML_T_F32     = 0,
    GGML_T_F16     = 1,
    GGML_T_Q4_0    = 2,
    GGML_T_Q8_0    = 8,
    GGML_T_Q2_K    = 10,
    GGML_T_Q3_K    = 11,
    GGML_T_Q4_K    = 12,
    GGML_T_Q5_K    = 13,
    GGML_T_Q6_K    = 14,
    GGML_T_IQ2_XXS = 16,
    GGML_T_IQ2_XS  = 17,
    GGML_T_IQ3_XXS = 18,
    GGML_T_IQ1_S   = 19,
    GGML_T_IQ4_NL  = 20,
    GGML_T_IQ3_S   = 21,
    GGML_T_IQ2_S   = 22,
    GGML_T_IQ4_XS  = 23,
    GGML_T_IQ1_M   = 29,
    GGML_T_BF16    = 30,
};

Q4_API int    ggml_ref_block_size(int qtype);
Q4_API int    ggml_ref_type_size(int qtype);
Q4_API size_t ggml_ref_row_bytes(int qtype, int64_t ne0);
Q4_API const char* ggml_ref_type_name(int qtype);

/* Exact FP16/BF16 bit conversions (IEEE-754 round-to-nearest-even). */
Q4_API float    ggml_ref_fp16_to_fp32(uint16_t h);
Q4_API uint16_t ggml_ref_fp32_to_fp16(float f);
Q4_API float    ggml_ref_bf16_to_fp32(uint16_t b);

/* Dequantize n_rows rows of length ne0 elements into float32 y[n_rows * ne0]. Returns 0 on success. */
Q4_API int ggml_ref_dequant_rows(int qtype, const void* src, float* dst, int64_t ne0, int64_t n_rows);

/* Exact FP32 matmul: Y[M, N] = X[M, K] @ W[N, K]^T where W is quantized in qtype (row-major N rows of K).
 * Multi-threaded via pthreads when n_threads > 1. Uses double accumulation per dot product for reference precision?
 * No, standard FP32 accumulation (with option use_fp64=1 for ultra-tight reference check). */
Q4_API int ggml_ref_matmul_f32(int qtype, const void* W, const float* X, float* Y,
                               int64_t M, int64_t N, int64_t K, int n_threads, int use_fp64);

/* Quantize float32 [n_rows, ne0] (or BF16 [n_rows, ne0]) to Q8_0 / Q4_0 / IQ4_NL. */
Q4_API int ggml_ref_quantize_f32(int dst_qtype, const float* src, void* dst, int64_t ne0, int64_t n_rows, int n_threads);
Q4_API int ggml_ref_quantize_bf16(int dst_qtype, const uint16_t* src, void* dst, int64_t ne0, int64_t n_rows, int n_threads);

#ifdef __cplusplus
}
#endif

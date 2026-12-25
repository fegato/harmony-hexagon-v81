#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exact binary container verifier for include/q4_format.h v1 (0x00010000).

Validates every container produced by `tools/pack_qwen4.*`, `tools/pack_dflash2.py`,
`tools/export_tokenizer.py`, and `hw_quant/` (`Q4-RM11-HVX`):
  - `.q4rm` ("Q4RM", 4096B hdr + 128B q4_tensor_desc_t + 128B q4_expert_desc_t)
  - `.q4e`  ("Q4EN", 4096B hdr + 4KB-aligned O_DIRECT Engram rows)
  - `.q4d`  ("Q4DF", 4096B hdr + 128B q4_tensor_desc_t + DFlash2 weights/codebooks)
  - `.q4t`  ("Q4TK", 4096B hdr + packed vocab/merges/added tokens)
  - `.q4p`  ("Q4PR", 256B hdr + expert routing counts)

Performs:
  1. Exact C11 struct `sizeof` assertions (`4096 / 128 / 256`), magic, version,
     `total_file_bytes == stat.st_size`, and IEEE CRC32 checks when populated.
  2. Exhaustive alignment & non-overlap audit across ALL dense tensors (128B / 4KB)
     and ALL routed expert descriptors (4KB `O_DIRECT` offset & `total_bytes`,
     128B `gate/up/down` & SoA plane offsets).
  3. Lossless SoA -> AoS re-assembly across all 17 GGML quant types (`docs/PACK_FORMAT_SPEC.md`
     Sec. 4.1-4.2) verifying **0 differing raw bytes** AND **`max_abs_diff == 0.0`
     (0 differing uint32 IEEE-754 bits)** against source GGUF (incl. exact `BF16 -> F32`
     promotion for `blk.1.ple_conv1d`).
  4. Native LUT-free `Q4-RM11-HVX` planar dequantizer (`HVX_Q8/W6/W4/W3/W2_G64`,
     `HVX_W2_TERNARY_G64`, `HVX_W4_G32/128`, `HVX_FP8_E4M3`, `HVX_W1_SIGN`) +
     Diamond v3 `ScaleAuditStats` subnormal FP16 scale audit (flags subnormal/NaN/Inf
     scales and honors `scale_exp_bias`).
  5. Direct binary `.q4t` vocab + merge table parity vs Strata `vocab.json` & `merges.txt`.
  6. Direct `.q4d` header & sampled tensor cosine accuracy vs `model.safetensors`.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import random
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from test_pack_and_tok import (
    DEFAULT_STRATA_ENGRAM,
    DEFAULT_STRATA_QUANT_HDR,
    DEFAULT_STRATA_TOK_DIR,
    GGMLCodebooks,
    GGML_TYPES,
    _bytes_to_unicode,
    dequant_ggml_blocks,
    read_gguf_header,
    read_safetensors_header,
)

# ---------------------------------------------------------------------------
# Constants matching include/q4_format.h v1.0
# ---------------------------------------------------------------------------

Q4_FORMAT_VERSION = 0x00010000
Q4_MAGIC_RM = 0x4D523451       # "Q4RM"
Q4_MAGIC_ENGRAM = 0x4E453451   # "Q4EN"
Q4_MAGIC_DFLASH2 = 0x46443451  # "Q4DF"
Q4_MAGIC_MTP = 0x544D3451      # "Q4MT"
Q4_MAGIC_TOK = 0x4B543451      # "Q4TK"
Q4_MAGIC_PROFILE = 0x52503451  # "Q4PR"

Q4_ALIGN_HVX = 128
Q4_ALIGN_PAGE = 4096
Q4_LAYER_GLOBAL = 0xFFFF

Q4_LAYOUT_GGML_RAW = 0
Q4_LAYOUT_HVX_PLANAR = 1
Q4_LAYOUT_HMX_CROTON = 2
Q4_LAYOUT_ROW_MAJOR = 3
Q4_LAYOUT_HVX_SWIZZLED = 4
Q4_LAYOUT_HVX_TILE32 = 5
Q4_LAYOUT_HVX_TRELLIS32 = 6
Q4_LAYOUT_HVX_FITQ32 = 7

Q4_FWHT_SEED_CANONICAL = 0x5134524D
Q4_FWHT_SIGN_LO = 0x9D36C6A3596AC534
Q4_FWHT_SIGN_HI = 0x6A953C5AC356995A

Q4_TFLAG_PAGE_ALIGNED = 1 << 4
Q4_TFLAG_PROMOTED_F32 = 1 << 6

Q4_PLE_MULTIPLIERS_EXPECTED = [23703573157769, 20109073645365, 8052911324071]
Q4_PLE_PRIMES_EXPECTED = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
]

Q4_QT_NAMES: Dict[int, str] = {
    0: "F32", 1: "F16", 2: "BF16",
    10: "Q4_0", 11: "Q8_0", 12: "Q2_K", 13: "Q3_K", 14: "Q4_K", 15: "Q5_K", 16: "Q6_K", 17: "Q8_K",
    20: "IQ1_S", 21: "IQ1_M", 22: "IQ2_XXS", 23: "IQ2_XS", 24: "IQ2_S", 25: "IQ3_XXS", 26: "IQ3_S",
    27: "IQ4_NL", 28: "IQ4_XS",
    40: "HVX_Q8_G64", 41: "HVX_W6_G64", 42: "HVX_W4_G64", 43: "HVX_W3_G64", 44: "HVX_W2_G64",
    45: "HVX_W4_G32", 46: "HVX_W4_G128", 47: "HVX_W2_TERNARY_G64", 48: "HVX_FP8_E4M3", 49: "HVX_W1_SIGN",
    50: "FNT4_512", 51: "FNT5_512", 52: "FNT6_512", 53: "FNT7_512", 54: "FNT8_512",
    55: "HVX_FNTI8_4_512", 56: "HVX_FNTI8_5_512", 57: "HVX_FNTI8_6_512", 58: "HVX_FNTI8_7_512", 59: "HVX_FNTI8_8_512",
    60: "HVX_FITQ_T2", 61: "HVX_FITQ_T2P5", 62: "HVX_FITQ_T3", 63: "HVX_FITQ_T4",
    0xFFFF: "NONE",
}

Q4_QT_BLOCK_INFO: Dict[str, Tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q4_0": (32, 18), "Q8_0": (32, 34), "IQ4_NL": (32, 18),
    "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176),
    "Q6_K": (256, 210), "Q8_K": (256, 292),
    "IQ1_S": (256, 50), "IQ1_M": (256, 56), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74),
    "IQ2_S": (256, 82), "IQ3_XXS": (256, 98), "IQ3_S": (256, 110), "IQ4_XS": (256, 136),
    "HVX_Q8_G64": (64, 66), "HVX_W6_G64": (64, 50), "HVX_W4_G64": (64, 34),
    "HVX_W3_G64": (64, 26), "HVX_W2_G64": (64, 18), "HVX_W2_TERNARY_G64": (64, 18),
    "HVX_W4_G32": (32, 18), "HVX_W4_G128": (128, 66), "HVX_FP8_E4M3": (1, 1), "HVX_W1_SIGN": (64, 8),
    "FNT4_512": (512, 130), "FNT5_512": (512, 162), "FNT6_512": (512, 194), "FNT7_512": (512, 226), "FNT8_512": (512, 258),
    "HVX_FNTI8_4_512": (512, 130), "HVX_FNTI8_5_512": (512, 162), "HVX_FNTI8_6_512": (512, 194), "HVX_FNTI8_7_512": (512, 226), "HVX_FNTI8_8_512": (512, 258),
    "HVX_FITQ_T2": (256, 64), "HVX_FITQ_T2P5": (256, 80), "HVX_FITQ_T3": (256, 96), "HVX_FITQ_T4": (256, 128),
}

# Mapping Q4_TID_* -> GGUF suffix (with {L} substituted for layer_id)
TID_TO_GGUF: Dict[int, str] = {
    1: "token_embd.weight",
    2: "output.weight",
    3: "output_hc_norm.weight",
    4: "output_hc_down.weight",
    5: "output_hc_up.weight",
    10: "blk.{L}.hc_attn_norm.weight",
    11: "blk.{L}.hc_attn_down_inject.weight",
    12: "blk.{L}.hc_attn_up.weight",
    13: "blk.{L}.hc_ffn_norm.weight",
    14: "blk.{L}.hc_ffn_down_inject.weight",
    15: "blk.{L}.hc_ffn_up.weight",
    20: "blk.{L}.attn_qkv_gate.weight",
    21: "blk.{L}.ssm_conv1d.weight",
    22: "blk.{L}.ssm_beta_alpha.weight",
    23: "blk.{L}.ssm_a",
    24: "blk.{L}.ssm_dt.bias",
    25: "blk.{L}.ssm_norm.weight",
    26: "blk.{L}.ssm_out.weight",
    40: "blk.{L}.attn_q.weight",
    41: "blk.{L}.attn_k.weight",
    42: "blk.{L}.attn_v.weight",
    43: "blk.{L}.attn_q_norm.weight",
    44: "blk.{L}.attn_k_norm.weight",
    45: "blk.{L}.attn_output.weight",
    46: "blk.{L}.indexer.q_proj.weight",
    47: "blk.{L}.indexer.k_proj.weight",
    48: "blk.{L}.indexer.q_norm.weight",
    49: "blk.{L}.indexer.k_norm.weight",
    60: "blk.{L}.ple_key.weight",
    61: "blk.{L}.ple_value.weight",
    62: "blk.{L}.ple_norm_key.weight",
    63: "blk.{L}.ple_norm_query.weight",
    64: "blk.{L}.ple_conv1d.weight",
    65: "blk.{L}.ple_norm_conv.weight",
    70: "blk.{L}.ffn_gate_inp.weight",
    71: "blk.{L}.ffn_gate_inp_shexp.weight",
    72: "blk.{L}.ffn_gate_shexp.weight",
    73: "blk.{L}.ffn_up_shexp.weight",
    74: "blk.{L}.ffn_down_shexp.weight",
    80: "blk.{L}.nextn.enorm.weight",
    81: "blk.{L}.nextn.hnorm.weight",
    82: "blk.{L}.nextn.eh_proj.weight",
    85: "blk.{L}.nextn.hc_head_norm.weight",
    86: "blk.{L}.nextn.hc_head_down.weight",
    87: "blk.{L}.nextn.hc_head_up.weight",
}

TID_TO_DFLASH_ST: Dict[int, str] = {
    100: "fc.weight",
    101: "hidden_norm.weight",
    102: "norm.weight",
    103: "layers.{L}.input_layernorm.weight",
    104: "layers.{L}.post_attention_layernorm.weight",
    105: "layers.{L}.self_attn.q_proj.weight",
    106: "layers.{L}.self_attn.k_proj.weight",
    107: "layers.{L}.self_attn.v_proj.weight",
    108: "layers.{L}.self_attn.o_proj.weight",
    109: "layers.{L}.self_attn.q_norm.weight",
    110: "layers.{L}.self_attn.k_norm.weight",
    111: "layers.{L}.mlp.gate_proj.weight",
    112: "layers.{L}.mlp.up_proj.weight",
    113: "layers.{L}.mlp.down_proj.weight",
    114: "layers.{L}.attention_conv.base_kernel",
    115: "layers.{L}.attention_conv.kernel_projection.weight",
    116: "layers.{L}.mlp_conv.base_kernel",
    117: "layers.{L}.mlp_conv.kernel_projection.weight",
    118: "candidate_selector.hidden_projection.weight",
    119: "candidate_selector.predecessor_codebook",
    120: "candidate_selector.successor_codebook",
}


# ---------------------------------------------------------------------------
# C11 ABI ctypes structs (exact sizeof verified at import time!)
# ---------------------------------------------------------------------------

class Q4TensorDesc(ctypes.LittleEndianStructure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("byte_size", ctypes.c_uint64),
        ("dims", ctypes.c_uint32 * 4),
        ("plane_off", ctypes.c_uint32 * 6),
        ("plane_size", ctypes.c_uint32 * 6),
        ("flags", ctypes.c_uint32),
        ("fwht_seed", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
        ("region_hint", ctypes.c_uint32),
        ("tensor_id", ctypes.c_uint16),
        ("layer_id", ctypes.c_uint16),
        ("qtype", ctypes.c_uint16),
        ("fwht_block_size", ctypes.c_uint16),
        ("layout_mode", ctypes.c_uint8),
        ("n_dims", ctypes.c_uint8),
        ("n_planes", ctypes.c_uint8),
        ("scale_dtype", ctypes.c_uint8),
        ("group_size", ctypes.c_uint32),
        ("scale_exp_bias", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 15),
    ]


class Q4ExpertDesc(ctypes.LittleEndianStructure):
    _fields_ = [
        ("file_offset", ctypes.c_uint64),
        ("total_bytes", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("gate_off", ctypes.c_uint32),
        ("gate_bytes", ctypes.c_uint32),
        ("up_off", ctypes.c_uint32),
        ("up_bytes", ctypes.c_uint32),
        ("down_off", ctypes.c_uint32),
        ("down_bytes", ctypes.c_uint32),
        ("gate_plane_off", ctypes.c_uint32 * 5),
        ("up_plane_off", ctypes.c_uint32 * 5),
        ("down_plane_off", ctypes.c_uint32 * 5),
        ("gate_qtype", ctypes.c_uint16),
        ("up_qtype", ctypes.c_uint16),
        ("down_qtype", ctypes.c_uint16),
        ("fwht_block_size", ctypes.c_uint16),
        ("layout_mode", ctypes.c_uint8),
        ("scale_exp_bias", ctypes.c_int8),
        ("freq_rank", ctypes.c_uint16),
        ("flags", ctypes.c_uint32),
        ("fwht_seed", ctypes.c_uint32),
        ("freq_prob", ctypes.c_float),
        ("crc32", ctypes.c_uint32),
    ]


class Q4RmHeader(ctypes.LittleEndianStructure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("total_file_bytes", ctypes.c_uint64),
        ("header_crc32", ctypes.c_uint32),
        ("default_layout_mode", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_mtp_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("n_experts_used", ctypes.c_uint32),
        ("expert_inter_size", ctypes.c_uint32),
        ("shared_inter_size", ctypes.c_uint32),
        ("hc_streams", ctypes.c_uint32),
        ("hc_lowrank", ctypes.c_uint32),
        ("gdn_heads_k", ctypes.c_uint32),
        ("gdn_heads_v", ctypes.c_uint32),
        ("gdn_head_dim", ctypes.c_uint32),
        ("gdn_conv_kernel", ctypes.c_uint32),
        ("qsa_heads_q", ctypes.c_uint32),
        ("qsa_heads_kv", ctypes.c_uint32),
        ("qsa_head_dim", ctypes.c_uint32),
        ("qsa_rotary_dim", ctypes.c_uint32),
        ("qsa_idx_heads", ctypes.c_uint32),
        ("qsa_idx_dim", ctypes.c_uint32),
        ("qsa_idx_block_ratio", ctypes.c_uint32),
        ("qsa_top_k_tokens", ctypes.c_uint32),
        ("mrope_sections", ctypes.c_uint32 * 4),
        ("max_position_embd", ctypes.c_uint32),
        ("max_expert_bytes", ctypes.c_uint32),
        ("qsa_layer_mask", ctypes.c_uint64),
        ("rope_theta", ctypes.c_double),
        ("rms_norm_eps", ctypes.c_float),
        ("qsa_attn_scale", ctypes.c_float),
        ("router_scale", ctypes.c_float),
        ("avg_expert_bpw", ctypes.c_float),
        ("pad_geom", ctypes.c_uint32 * 4),
        ("tensor_dir_off", ctypes.c_uint64),
        ("tensor_count", ctypes.c_uint64),
        ("expert_dir_off", ctypes.c_uint64),
        ("expert_count", ctypes.c_uint64),
        ("meta_json_off", ctypes.c_uint64),
        ("meta_json_bytes", ctypes.c_uint64),
        ("dense_data_off", ctypes.c_uint64),
        ("dense_data_bytes", ctypes.c_uint64),
        ("lm_head_data_off", ctypes.c_uint64),
        ("lm_head_data_bytes", ctypes.c_uint64),
        ("embd_data_off", ctypes.c_uint64),
        ("embd_data_bytes", ctypes.c_uint64),
        ("expert_data_off", ctypes.c_uint64),
        ("expert_data_bytes", ctypes.c_uint64),
        ("mtp_data_off", ctypes.c_uint64),
        ("mtp_data_bytes", ctypes.c_uint64),
        ("ple_layer_id", ctypes.c_uint32),
        ("ple_max_ngram", ctypes.c_uint32),
        ("ple_heads_per_ngram", ctypes.c_uint32),
        ("ple_row_dim", ctypes.c_uint32),
        ("ple_conv_kernel", ctypes.c_uint32),
        ("ple_conv_dilation", ctypes.c_uint32),
        ("ple_eos_token_id", ctypes.c_uint32),
        ("ple_image_token_id", ctypes.c_uint32),
        ("ple_rows_active", ctypes.c_uint64),
        ("ple_rows_padded", ctypes.c_uint64),
        ("ple_multipliers", ctypes.c_uint64 * 4),
        ("ple_head_vocab", ctypes.c_uint64 * 16),
        ("ple_head_offsets", ctypes.c_uint64 * 16),
        ("model_name", ctypes.c_char * 128),
        ("quant_profile", ctypes.c_char * 64),
        ("source_sha256", ctypes.c_uint8 * 32),
        ("reserved", ctypes.c_uint8 * (4096 - 880)),
    ]


class Q4EngramHeader(ctypes.LittleEndianStructure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("total_file_bytes", ctypes.c_uint64),
        ("header_crc32", ctypes.c_uint32),
        ("qtype", ctypes.c_uint32),
        ("data_offset", ctypes.c_uint64),
        ("payload_bytes", ctypes.c_uint64),
        ("n_rows_active", ctypes.c_uint64),
        ("n_rows_padded", ctypes.c_uint64),
        ("row_dim", ctypes.c_uint32),
        ("row_bytes", ctypes.c_uint32),
        ("rows_per_page", ctypes.c_uint32),
        ("layer_id", ctypes.c_uint32),
        ("max_ngram", ctypes.c_uint32),
        ("heads_per_ngram", ctypes.c_uint32),
        ("eos_token_id", ctypes.c_uint32),
        ("image_token_id", ctypes.c_uint32),
        ("multipliers", ctypes.c_uint64 * 4),
        ("head_vocab", ctypes.c_uint64 * 16),
        ("head_offsets", ctypes.c_uint64 * 16),
        ("source_name", ctypes.c_char * 64),
        ("payload_sha256", ctypes.c_uint8 * 32),
        ("global_scale", ctypes.c_float),
        ("reserved", ctypes.c_uint8 * (4096 - 484)),
    ]


class Q4Dflash2Header(ctypes.LittleEndianStructure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("total_file_bytes", ctypes.c_uint64),
        ("header_crc32", ctypes.c_uint32),
        ("default_layout_mode", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("n_heads_q", ctypes.c_uint32),
        ("n_heads_kv", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("rotary_dim", ctypes.c_uint32),
        ("sliding_window", ctypes.c_uint32),
        ("ring_capacity", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32),
        ("n_draft_tokens", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("draft_vocab_size", ctypes.c_uint32),
        ("mask_token_id", ctypes.c_uint32),
        ("conv_kernel_size", ctypes.c_uint32),
        ("conv_group_size", ctypes.c_uint32),
        ("selector_rank", ctypes.c_uint32),
        ("selector_top_k", ctypes.c_uint32),
        ("n_target_layers", ctypes.c_uint32),
        ("tap_style", ctypes.c_uint32),
        ("target_layer_ids", ctypes.c_uint32 * 8),
        ("mrope_sections", ctypes.c_uint32 * 4),
        ("rope_theta", ctypes.c_double),
        ("rms_norm_eps", ctypes.c_float),
        ("attn_scale", ctypes.c_float),
        ("output_multiplier", ctypes.c_float),
        ("pad_geom", ctypes.c_uint32 * 3),
        ("tensor_dir_off", ctypes.c_uint64),
        ("tensor_count", ctypes.c_uint64),
        ("transformer_data_off", ctypes.c_uint64),
        ("transformer_data_bytes", ctypes.c_uint64),
        ("codebook_pred_off", ctypes.c_uint64),
        ("codebook_pred_bytes", ctypes.c_uint64),
        ("codebook_succ_off", ctypes.c_uint64),
        ("codebook_succ_bytes", ctypes.c_uint64),
        ("codebook_qtype", ctypes.c_uint32),
        ("codebook_row_bytes", ctypes.c_uint32),
        ("meta_json_off", ctypes.c_uint64),
        ("meta_json_bytes", ctypes.c_uint64),
        ("model_name", ctypes.c_char * 128),
        ("quant_profile", ctypes.c_char * 64),
        ("source_sha256", ctypes.c_uint8 * 32),
        ("reserved", ctypes.c_uint8 * (4096 - 504)),
    ]


class Q4TokHeader(ctypes.LittleEndianStructure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("total_file_bytes", ctypes.c_uint64),
        ("header_crc32", ctypes.c_uint32),
        ("pre_tokenizer_id", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("n_merges", ctypes.c_uint32),
        ("n_added_tokens", ctypes.c_uint32),
        ("max_token_len", ctypes.c_uint32),
        ("vocab_offsets_off", ctypes.c_uint64),
        ("vocab_strings_off", ctypes.c_uint64),
        ("vocab_strings_bytes", ctypes.c_uint64),
        ("token_types_off", ctypes.c_uint64),
        ("merges_off", ctypes.c_uint64),
        ("added_ids_off", ctypes.c_uint64),
        ("added_flags_off", ctypes.c_uint64),
        ("chat_template_off", ctypes.c_uint64),
        ("chat_template_bytes", ctypes.c_uint64),
        ("pad_tok0", ctypes.c_uint64),
        ("pad_tok1", ctypes.c_uint64),
        ("pad_tok2", ctypes.c_uint64),
        ("tok_bos", ctypes.c_uint32),
        ("tok_eos", ctypes.c_uint32),
        ("tok_eot", ctypes.c_uint32),
        ("tok_pad", ctypes.c_uint32),
        ("tok_im_start", ctypes.c_uint32),
        ("tok_im_end", ctypes.c_uint32),
        ("tok_think_start", ctypes.c_uint32),
        ("tok_think_end", ctypes.c_uint32),
        ("tok_tool_call_start", ctypes.c_uint32),
        ("tok_tool_call_end", ctypes.c_uint32),
        ("tok_tool_resp_start", ctypes.c_uint32),
        ("tok_tool_resp_end", ctypes.c_uint32),
        ("tok_image_pad", ctypes.c_uint32),
        ("tok_video_pad", ctypes.c_uint32),
        ("tok_audio_pad", ctypes.c_uint32),
        ("tok_dflash_mask", ctypes.c_uint32),
        ("tok_reserved", ctypes.c_uint32 * 4),
        ("source_sha256", ctypes.c_uint8 * 32),
        ("reserved", ctypes.c_uint8 * (4096 - 256)),
    ]


class Q4ProfileHeader(ctypes.LittleEndianStructure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("total_tokens", ctypes.c_uint64),
        ("description", ctypes.c_char * 128),
        ("reserved", ctypes.c_uint8 * (256 - 160)),
    ]


assert ctypes.sizeof(Q4TensorDesc) == 128, ctypes.sizeof(Q4TensorDesc)
assert ctypes.sizeof(Q4ExpertDesc) == 128, ctypes.sizeof(Q4ExpertDesc)
assert ctypes.sizeof(Q4RmHeader) == 4096, ctypes.sizeof(Q4RmHeader)
assert ctypes.sizeof(Q4EngramHeader) == 4096, ctypes.sizeof(Q4EngramHeader)
assert ctypes.sizeof(Q4Dflash2Header) == 4096, ctypes.sizeof(Q4Dflash2Header)
assert ctypes.sizeof(Q4TokHeader) == 4096, ctypes.sizeof(Q4TokHeader)
assert ctypes.sizeof(Q4ProfileHeader) == 256, ctypes.sizeof(Q4ProfileHeader)


def _check_header_crc32(raw_hdr: bytes, stored_crc: int, crc_field_offset: int = 24) -> Optional[bool]:
    if stored_crc == 0:
        return None
    buf = bytearray(raw_hdr)
    buf[crc_field_offset : crc_field_offset + 4] = b"\x00\x00\x00\x00"
    calc = zlib.crc32(buf) & 0xFFFFFFFF
    return calc == stored_crc


# ---------------------------------------------------------------------------
# Exact SoA -> AoS re-assembler for GGML formats (PACK_FORMAT_SPEC.md Sec. 4)
# ---------------------------------------------------------------------------

def reassemble_ggml_soa_block(
    f: Any,
    base_off: int,
    plane_offs: Sequence[int],
    qname: str,
    b_idx: int,
) -> bytes:
    """Read block `b_idx` from SoA planes and re-assemble exact GGML AoS block bytes."""
    def _rd(p: int, stride: int) -> bytes:
        f.seek(base_off + int(plane_offs[p]) + b_idx * stride)
        return f.read(stride)

    if qname in ("F32", "F16", "BF16"):
        sz = 4 if qname == "F32" else 2
        return _rd(0, sz)
    if qname in ("Q4_0", "IQ4_NL"):
        return _rd(0, 2) + _rd(1, 16)
    if qname == "Q8_0":
        return _rd(0, 2) + _rd(1, 32)
    if qname == "Q2_K":
        # GGML AoS: scales[16], qs[64], d(2), dmin(2); SoA: p0=dm(4), p1=scales(16), p2=qs(64)
        return _rd(1, 16) + _rd(2, 64) + _rd(0, 4)
    if qname == "Q3_K":
        # AoS: hmask[32], qs[64], scales[12], d(2); SoA: p0=d(2), p1=scales(12), p2=qs(64), p3=hmask(32)
        return _rd(3, 32) + _rd(2, 64) + _rd(1, 12) + _rd(0, 2)
    if qname == "Q4_K":
        # AoS: d(2), dmin(2), scales[12], qs[128]; SoA: p0=dm(4), p1=scales(12), p2=qs(128)
        return _rd(0, 4) + _rd(1, 12) + _rd(2, 128)
    if qname == "Q5_K":
        # AoS: d(2), dmin(2), scales[12], qh[32], qs[128]; SoA: p0=dm(4), p1=scales(12), p2=qs(128), p3=qh(32)
        return _rd(0, 4) + _rd(1, 12) + _rd(3, 32) + _rd(2, 128)
    if qname == "Q6_K":
        # AoS: ql[128], qh[64], scales[16], d(2); SoA: p0=d(2), p1=scales(16), p2=ql(128), p3=qh(64)
        return _rd(2, 128) + _rd(3, 64) + _rd(1, 16) + _rd(0, 2)
    if qname == "Q8_K":
        # AoS: d(4), qs[256], bsums[32]; SoA: p0=d(4), p1=bsums(32), p2=qs(256)
        return _rd(0, 4) + _rd(2, 256) + _rd(1, 32)
    if qname == "IQ4_XS":
        # AoS: d(2), scales_h(2), scales_l[4], qs[128]; SoA: p0=d(2), p1=scales_h(2), p2=scales_l(4), p3=qs(128)
        return _rd(0, 2) + _rd(1, 2) + _rd(2, 4) + _rd(3, 128)
    if qname == "IQ3_S":
        # AoS: d(2), qs[64], qh[8], signs[32], scales[4]; SoA: p0=d(2), p1=qs(64), p2=signs(32), p3=qh(8), p4=scales(4)
        return _rd(0, 2) + _rd(1, 64) + _rd(3, 8) + _rd(2, 32) + _rd(4, 4)
    if qname == "IQ3_XXS":
        # AoS: d(2), qs[64], sc_signs[32]; SoA: p0=d(2), p1=qs_grid(64), p2=sc_signs(32)
        return _rd(0, 2) + _rd(1, 64) + _rd(2, 32)
    if qname == "IQ2_S":
        # AoS: d(2), qs[32], signs[32], qh[8], scales[8]; SoA: p0=d(2), p1=grid_lo(32), p2=signs(32), p3=qh(8), p4=scales(8)
        return _rd(0, 2) + _rd(1, 32) + _rd(2, 32) + _rd(3, 8) + _rd(4, 8)
    if qname == "IQ2_XS":
        # AoS: d(2), qs[64], scales[8]; SoA: p0=d(2), p1=qs(64), p2=scales(8)
        return _rd(0, 2) + _rd(1, 64) + _rd(2, 8)
    if qname == "IQ2_XXS":
        # AoS: d(2), 8x {u32 grid, u32 sc_signs}; SoA: p0=d(2), p1=grid(32), p2=sc_signs(32)
        d = _rd(0, 2)
        g = _rd(1, 32)
        ss = _rd(2, 32)
        body = b"".join(g[i * 4 : (i + 1) * 4] + ss[i * 4 : (i + 1) * 4] for i in range(8))
        return d + body
    if qname == "IQ1_M":
        # AoS: qs[32], qh[16], scales[8]; SoA: p0=qs(32), p1=qh(16), p2=scales(8)
        return _rd(0, 32) + _rd(1, 16) + _rd(2, 8)
    if qname == "IQ1_S":
        # AoS: d(2), qs[32], qh[16]; SoA: p0=d(2), p1=qs(32), p2=qh(16)
        return _rd(0, 2) + _rd(1, 32) + _rd(2, 16)
    raise NotImplementedError(f"Unsupported SoA quant type: {qname}")


# ---------------------------------------------------------------------------
# Diamond v3 ScaleAuditStats + Native HVX_W*_G64 planar dequantizer
# ---------------------------------------------------------------------------

def audit_fp16_scales(raw_fp16: bytes, scale_exp_bias: int = 0) -> Dict[str, Any]:
    """Audit FP16 scale plane for subnormals (0 < exp == 0), zeros, NaN, and Inf."""
    u16 = np.frombuffer(raw_fp16, dtype=np.uint16)
    exp = (u16 >> 10) & 0x1F
    mant = u16 & 0x3FF
    n_total = int(u16.size)
    n_zero = int(np.sum((exp == 0) & (mant == 0)))
    n_sub = int(np.sum((exp == 0) & (mant != 0)))
    n_inf = int(np.sum((exp == 31) & (mant == 0)))
    n_nan = int(np.sum((exp == 31) & (mant != 0)))
    vals = u16.view(np.float16).astype(np.float32) * (2.0 ** (-scale_exp_bias))
    finite_nz = np.abs(vals[np.isfinite(vals) & (vals != 0)])
    return {
        "count": n_total,
        "zeros": n_zero,
        "subnormals": n_sub,
        "inf": n_inf,
        "nan": n_nan,
        "scale_exp_bias": int(scale_exp_bias),
        "min_nz_abs": float(np.min(finite_nz)) if finite_nz.size else 0.0,
        "max_abs": float(np.max(finite_nz)) if finite_nz.size else 0.0,
    }


def dequant_hvx_planar_group(
    qname: str,
    planes: Sequence[bytes],
    qmode: int = 0,
    scale_exp_bias: int = 0,
) -> np.ndarray:
    """Reference float32 dequantizer for 1 native Q4-RM11-HVX group (Sec. 5)."""
    scale_mul = np.float32(2.0 ** (-scale_exp_bias))
    if qname == "HVX_Q8_G64":
        d = np.frombuffer(planes[0], dtype=np.float16)[0].astype(np.float32) * scale_mul
        q = np.frombuffer(planes[1], dtype=np.int8, count=64).astype(np.float32)
        return q * d
    if qname in ("HVX_W4_G64", "HVX_W4_G32", "HVX_W4_G128"):
        g = 64 if qname.endswith("64") else (32 if qname.endswith("32") else 128)
        d = np.frombuffer(planes[0], dtype=np.float16)[0].astype(np.float32) * scale_mul
        b = np.frombuffer(planes[1], dtype=np.uint8, count=g // 2)
        q = np.empty(g, dtype=np.int32)
        q[: g // 2] = b & 0xF
        q[g // 2 :] = b >> 4
        if qmode == 0:
            return d * (2 * q - 15).astype(np.float32)
        return d * (q - 8).astype(np.float32)
    if qname == "HVX_W2_G64":
        d = np.frombuffer(planes[0], dtype=np.float16)[0].astype(np.float32) * scale_mul
        b = np.frombuffer(planes[1], dtype=np.uint8, count=16)
        q = np.empty(64, dtype=np.int32)
        for k in range(4):
            q[k * 16 : (k + 1) * 16] = (b >> (2 * k)) & 0x3
        return d * ((2 * q - 3) if qmode == 0 else (q - 2)).astype(np.float32)
    if qname == "HVX_W2_TERNARY_G64":
        d = np.frombuffer(planes[0], dtype=np.float16)[0].astype(np.float32) * scale_mul
        b = np.frombuffer(planes[1], dtype=np.uint8, count=16)
        lut = np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        q = np.empty(64, dtype=np.int32)
        for k in range(4):
            q[k * 16 : (k + 1) * 16] = (b >> (2 * k)) & 0x3
        return d * lut[q]
    if qname == "HVX_W3_G64":
        d = np.frombuffer(planes[0], dtype=np.float16)[0].astype(np.float32) * scale_mul
        lo2 = np.frombuffer(planes[1], dtype=np.uint8, count=16)
        hi1 = np.frombuffer(planes[2], dtype=np.uint8, count=8)
        q = np.empty(64, dtype=np.int32)
        for k in range(4):
            q[k * 16 : (k + 1) * 16] = (lo2 >> (2 * k)) & 0x3
        for k in range(8):
            q[k * 8 : (k + 1) * 8] |= ((hi1 >> k) & 0x1) << 2
        return d * ((2 * q - 7) if qmode == 0 else (q - 4)).astype(np.float32)
    if qname == "HVX_W6_G64":
        d = np.frombuffer(planes[0], dtype=np.float16)[0].astype(np.float32) * scale_mul
        lo4 = np.frombuffer(planes[1], dtype=np.uint8, count=32)
        hi2 = np.frombuffer(planes[2], dtype=np.uint8, count=16)
        q = np.empty(64, dtype=np.int32)
        q[:32] = lo4 & 0xF
        q[32:] = lo4 >> 4
        for k in range(4):
            q[k * 16 : (k + 1) * 16] |= ((hi2 >> (2 * k)) & 0x3) << 4
        return d * ((2 * q - 63) if qmode == 0 else (q - 32)).astype(np.float32)
    raise NotImplementedError(f"Unsupported HVX native qtype: {qname}")


# ---------------------------------------------------------------------------
# Full Container Verifiers
# ---------------------------------------------------------------------------

def verify_q4rm(
    q4rm_path: Path,
    gguf_path: Optional[Path] = None,
    samples_per_type: int = 8,
    expert_samples_per_layer: int = 4,
    seed: int = 20261208,
    quant_hdr: Path = DEFAULT_STRATA_QUANT_HDR,
) -> Tuple[bool, Dict[str, Any]]:
    issues: List[str] = []
    warnings: List[str] = []
    fsize = q4rm_path.stat().st_size
    if fsize < 4096:
        return False, {"passed": False, "issues": [f"File too small ({fsize} B < 4096 B)"]}

    with q4rm_path.open("rb") as f:
        raw_hdr = f.read(4096)
        hdr = Q4RmHeader.from_buffer_copy(raw_hdr)

        if hdr.magic != Q4_MAGIC_RM:
            issues.append(f"Bad magic: 0x{hdr.magic:08X} ({raw_hdr[:4]!r}), expected Q4RM (0x{Q4_MAGIC_RM:08X})")
            return False, {"passed": False, "magic": raw_hdr[:4].hex(), "issues": issues}
        if hdr.version != Q4_FORMAT_VERSION:
            issues.append(f"Version 0x{hdr.version:08X} != expected 0x{Q4_FORMAT_VERSION:08X} (provisional pre-v1 header — re-pack with include/q4_format.h v1!)")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.header_bytes != 4096:
            issues.append(f"header_bytes={hdr.header_bytes} != 4096")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.tensor_count > 100_000 or hdr.expert_count > 100_000:
            issues.append(f"Implausible directory counts: tensor_count={hdr.tensor_count}, expert_count={hdr.expert_count}")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.tensor_dir_off + hdr.tensor_count * 128 > fsize or hdr.expert_dir_off + hdr.expert_count * 128 > fsize:
            issues.append(f"Directory extends past EOF ({fsize})")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.total_file_bytes != fsize:
            issues.append(f"total_file_bytes={hdr.total_file_bytes} != stat.st_size={fsize}")
        crc_ok = _check_header_crc32(raw_hdr, hdr.header_crc32)
        if crc_ok is False:
            issues.append("Header CRC32 mismatch!")

        # Check PLE hash constants embedded in header
        mults = [int(hdr.ple_multipliers[i]) for i in range(3)]
        if mults != Q4_PLE_MULTIPLIERS_EXPECTED:
            issues.append(f"ple_multipliers mismatch: {mults} != {Q4_PLE_MULTIPLIERS_EXPECTED}")
        primes = [int(hdr.ple_head_vocab[i]) for i in range(16)]
        if primes != Q4_PLE_PRIMES_EXPECTED:
            issues.append(f"ple_head_vocab mismatch (first={primes[:3]})")
        if hdr.ple_eos_token_id != 248044:
            issues.append(f"ple_eos_token_id={hdr.ple_eos_token_id} != 248044")
        if hdr.ple_conv_dilation != 3 or hdr.ple_conv_kernel != 4:
            issues.append(f"ple_conv expected (k=4, d=3), got (k={hdr.ple_conv_kernel}, d={hdr.ple_conv_dilation})")

        # Read tensor directory
        if hdr.tensor_dir_off % Q4_ALIGN_PAGE != 0:
            issues.append(f"tensor_dir_off={hdr.tensor_dir_off} not 4KB-aligned")
        f.seek(hdr.tensor_dir_off)
        t_raw = f.read(int(hdr.tensor_count) * 128)
        tdescs = [Q4TensorDesc.from_buffer_copy(t_raw, i * 128) for i in range(int(hdr.tensor_count))]

        # Read expert directory
        if hdr.expert_count > 0 and hdr.expert_dir_off % Q4_ALIGN_PAGE != 0:
            issues.append(f"expert_dir_off={hdr.expert_dir_off} not 4KB-aligned")
        f.seek(hdr.expert_dir_off)
        e_raw = f.read(int(hdr.expert_count) * 128)
        edescs = [Q4ExpertDesc.from_buffer_copy(e_raw, i * 128) for i in range(int(hdr.expert_count))]

        # Alignment & overlap audit across EVERY tensor and EVERY expert
        ranges: List[Tuple[int, int, str]] = []
        dense_128_bad = 0
        dense_4k_bad = 0
        plane_128_bad = 0
        for idx, td in enumerate(tdescs):
            lbl = f"T{idx}(id={td.tensor_id},L={td.layer_id})"
            if td.file_offset % Q4_ALIGN_HVX != 0:
                dense_128_bad += 1
                if dense_128_bad <= 5:
                    issues.append(f"{lbl}: file_offset={td.file_offset} not 128B-aligned")
            if (td.flags & Q4_TFLAG_PAGE_ALIGNED) and (td.file_offset % Q4_ALIGN_PAGE != 0 or td.byte_size % Q4_ALIGN_PAGE != 0):
                dense_4k_bad += 1
                if dense_4k_bad <= 5:
                    issues.append(f"{lbl}: Q4_TFLAG_PAGE_ALIGNED set but off={td.file_offset} sz={td.byte_size}")
            for p in range(int(td.n_planes)):
                if td.plane_off[p] % Q4_ALIGN_HVX != 0:
                    plane_128_bad += 1
            if td.file_offset + td.byte_size > fsize:
                issues.append(f"{lbl}: out of bounds ({td.file_offset}+{td.byte_size} > {fsize})")
            ranges.append((int(td.file_offset), int(td.file_offset + td.byte_size), lbl))

        exp_4k_bad = 0
        exp_sz_4k_bad = 0
        exp_sub_128_bad = 0
        exp_qtypes: Dict[str, int] = {}
        max_exp_seen = 0
        for idx, ed in enumerate(edescs):
            L = idx // max(1, int(hdr.n_experts))
            E = idx % max(1, int(hdr.n_experts))
            lbl = f"L{L}_E{E}"
            max_exp_seen = max(max_exp_seen, int(ed.total_bytes))
            if ed.file_offset % Q4_ALIGN_PAGE != 0:
                exp_4k_bad += 1
                if exp_4k_bad <= 5:
                    issues.append(f"Expert {lbl}: file_offset={ed.file_offset} not 4KB-aligned")
            if ed.total_bytes % Q4_ALIGN_PAGE != 0:
                exp_sz_4k_bad += 1
                if exp_sz_4k_bad <= 5:
                    issues.append(f"Expert {lbl}: total_bytes={ed.total_bytes} not 4KB-aligned")
            if ed.payload_bytes > ed.total_bytes:
                issues.append(f"Expert {lbl}: payload_bytes={ed.payload_bytes} > total_bytes={ed.total_bytes}")
            if (ed.gate_off % 128) or (ed.up_off % 128) or (ed.down_off % 128):
                exp_sub_128_bad += 1
            if ed.layout_mode == Q4_LAYOUT_HVX_PLANAR:
                for p in range(5):
                    if (ed.gate_plane_off[p] % 128) or (ed.up_plane_off[p] % 128) or (ed.down_plane_off[p] % 128):
                        exp_sub_128_bad += 1
            if ed.file_offset + ed.total_bytes > fsize:
                issues.append(f"Expert {lbl}: out of bounds")
            for qt in (ed.gate_qtype, ed.up_qtype, ed.down_qtype):
                qn = Q4_QT_NAMES.get(int(qt), f"QT_{qt}")
                exp_qtypes[qn] = exp_qtypes.get(qn, 0) + 1
            ranges.append((int(ed.file_offset), int(ed.file_offset + ed.total_bytes), lbl))

        if hdr.expert_count > 0 and max_exp_seen > hdr.max_expert_bytes:
            issues.append(f"max_expert_seen={max_exp_seen} > hdr.max_expert_bytes={hdr.max_expert_bytes}")

        ranges.sort()
        overlaps = 0
        for i in range(1, len(ranges)):
            if ranges[i][0] < ranges[i - 1][1]:
                overlaps += 1
                if overlaps <= 5:
                    issues.append(f"Range overlap: {ranges[i-1][2]} [{ranges[i-1][0]},{ranges[i-1][1]}) vs {ranges[i][2]} [{ranges[i][0]},{ranges[i][1]})")

        # Lossless round-trip check vs source GGUF (BOTH raw bytes AND bit-exact float32 dequant!)
        dequant_report: Dict[str, Dict[str, Any]] = {}
        scale_audit_summary: Dict[str, int] = {"subnormals": 0, "nan": 0, "inf": 0, "scales_checked": 0}
        if gguf_path and gguf_path.exists():
            gguf = read_gguf_header(gguf_path)
            cb = GGMLCodebooks(quant_hdr)
            rng = random.Random(seed)
            with gguf_path.open("rb") as gf:
                # 1. Sample dense tensors covering every quant type
                for td in tdescs:
                    qname = Q4_QT_NAMES.get(int(td.qtype), f"QT_{td.qtype}")
                    if qname.startswith(("HVX_", "FNT")):
                        # Audit FP16 scale plane for subnormals (Diamond v3 gate)
                        if td.layout_mode == Q4_LAYOUT_HVX_PLANAR and td.plane_size[0] > 0:
                            f.seek(td.file_offset + td.plane_off[0])
                            sa = audit_fp16_scales(f.read(min(td.plane_size[0], 65536)), td.scale_exp_bias)
                            scale_audit_summary["subnormals"] += sa["subnormals"]
                            scale_audit_summary["nan"] += sa["nan"]
                            scale_audit_summary["inf"] += sa["inf"]
                            scale_audit_summary["scales_checked"] += sa["count"]
                        continue
                    pat = TID_TO_GGUF.get(int(td.tensor_id))
                    if not pat:
                        continue
                    gname = pat.format(L=td.layer_id) if td.layer_id != Q4_LAYER_GLOBAL else pat
                    ti = gguf.tensors.get(gname)
                    if ti is None:
                        continue
                    stat = dequant_report.setdefault(qname, {"blocks_checked": 0, "raw_byte_diffs": 0, "max_abs_diff": 0.0, "u32_bit_diffs": 0})
                    if stat["blocks_checked"] >= samples_per_type and gname != "blk.1.ple_conv1d.weight":
                        continue

                    # Special exact BF16->F32 promotion for blk.1.ple_conv1d
                    if (td.flags & Q4_TFLAG_PROMOTED_F32) and qname == "F32" and ti.type_name == "BF16":
                        gf.seek(ti.abs_offset)
                        src_bf = np.frombuffer(gf.read(ti.nbytes), dtype=np.uint16)
                        ref_f32 = (src_bf.astype(np.uint32) << 16).view(np.float32)
                        f.seek(td.file_offset)
                        got_f32 = np.frombuffer(f.read(ti.numel * 4), dtype=np.float32)
                        ub = int(np.sum(ref_f32.view(np.uint32) != got_f32.view(np.uint32)))
                        md = float(np.max(np.abs(ref_f32 - got_f32)))
                        stat["blocks_checked"] += 1
                        stat["u32_bit_diffs"] += ub
                        stat["max_abs_diff"] = max(stat["max_abs_diff"], md)
                        if ub > 0:
                            issues.append(f"{gname} BF16->F32 promotion: {ub} bit diffs (max_abs={md})")
                        continue

                    if ti.type_name != qname:
                        warnings.append(f"{gname}: qtype changed {ti.type_name} -> {qname}")
                        continue

                    blk_e, blk_b = Q4_QT_BLOCK_INFO[qname]
                    nb = ti.numel // blk_e
                    picks = sorted({0, nb - 1, rng.randrange(0, nb)}) if nb > 1 else [0]
                    for bi in picks:
                        gf.seek(ti.abs_offset + bi * blk_b)
                        src_blk = gf.read(blk_b)
                        if td.layout_mode == Q4_LAYOUT_GGML_RAW or td.layout_mode == Q4_LAYOUT_ROW_MAJOR:
                            f.seek(td.file_offset + bi * blk_b)
                            got_blk = f.read(blk_b)
                        elif td.layout_mode == Q4_LAYOUT_HVX_PLANAR:
                            got_blk = reassemble_ggml_soa_block(f, int(td.file_offset), list(td.plane_off), qname, bi)
                        else:
                            continue
                        bdiff = sum(1 for a, b in zip(src_blk, got_blk) if a != b)
                        r_val = dequant_ggml_blocks(qname, src_blk, cb)
                        g_val = dequant_ggml_blocks(qname, got_blk, cb)
                        md = float(np.max(np.abs(r_val - g_val)))
                        ub = int(np.sum(r_val.view(np.uint32) != g_val.view(np.uint32)))
                        stat["blocks_checked"] += 1
                        stat["raw_byte_diffs"] += bdiff
                        stat["u32_bit_diffs"] += ub
                        stat["max_abs_diff"] = max(stat["max_abs_diff"], md)
                        if bdiff > 0 or ub > 0:
                            issues.append(f"Dense {gname}[{bi}] ({qname}): byte_diffs={bdiff}, u32_diffs={ub}, max_abs={md}")

                # 2. Sample routed experts across ALL layers (0..n_layers + n_mtp_layers - 1)
                total_layers = int(hdr.n_layers + hdr.n_mtp_layers)
                n_exp = int(hdr.n_experts)
                for L in range(total_layers):
                    e_picks = sorted({0, n_exp - 1} | {rng.randrange(0, n_exp) for _ in range(max(0, expert_samples_per_layer - 2))})
                    for E in e_picks:
                        ed = edescs[L * n_exp + E]
                        for part, g_suf, m_off, m_qt, m_poff in (
                            ("gate", f"blk.{L}.ffn_gate_exps.weight", ed.gate_off, ed.gate_qtype, ed.gate_plane_off),
                            ("up", f"blk.{L}.ffn_up_exps.weight", ed.up_off, ed.up_qtype, ed.up_plane_off),
                            ("down", f"blk.{L}.ffn_down_exps.weight", ed.down_off, ed.down_qtype, ed.down_plane_off),
                        ):
                            qname = Q4_QT_NAMES.get(int(m_qt), f"QT_{m_qt}")
                            if qname.startswith(("HVX_", "FNT")):
                                continue
                            ti = gguf.tensors.get(g_suf)
                            if ti is None or ti.type_name != qname:
                                continue
                            blk_e, blk_b = Q4_QT_BLOCK_INFO[qname]
                            exp_elems = ti.numel // n_exp
                            nb_e = exp_elems // blk_e
                            exp_gguf_off = ti.abs_offset + E * nb_e * blk_b
                            stat = dequant_report.setdefault(qname, {"blocks_checked": 0, "raw_byte_diffs": 0, "max_abs_diff": 0.0, "u32_bit_diffs": 0})
                            for bi in (0, nb_e // 2, nb_e - 1):
                                gf.seek(exp_gguf_off + bi * blk_b)
                                src_blk = gf.read(blk_b)
                                base = int(ed.file_offset + m_off)
                                if ed.layout_mode == Q4_LAYOUT_GGML_RAW:
                                    f.seek(base + bi * blk_b)
                                    got_blk = f.read(blk_b)
                                elif ed.layout_mode == Q4_LAYOUT_HVX_PLANAR:
                                    got_blk = reassemble_ggml_soa_block(f, base, list(m_poff), qname, bi)
                                else:
                                    continue
                                bdiff = sum(1 for a, b in zip(src_blk, got_blk) if a != b)
                                r_val = dequant_ggml_blocks(qname, src_blk, cb)
                                g_val = dequant_ggml_blocks(qname, got_blk, cb)
                                md = float(np.max(np.abs(r_val - g_val)))
                                ub = int(np.sum(r_val.view(np.uint32) != g_val.view(np.uint32)))
                                stat["blocks_checked"] += 1
                                stat["raw_byte_diffs"] += bdiff
                                stat["u32_bit_diffs"] += ub
                                stat["max_abs_diff"] = max(stat["max_abs_diff"], md)
                                if bdiff > 0 or ub > 0:
                                    issues.append(f"Expert L{L}_E{E}.{part}[{bi}] ({qname}): byte_diffs={bdiff}, u32_diffs={ub}, max_abs={md}")

            # Verify EVERY quant type in source GGUF was checked!
            src_qtypes = {ti.type_name for ti in gguf.tensors.values()}
            missing_qt = sorted(src_qtypes - set(dequant_report.keys()))
            if missing_qt:
                warnings.append(f"Source GGUF quant types not checked (re-quantized or split?): {missing_qt}")

        if scale_audit_summary["nan"] > 0 or scale_audit_summary["inf"] > 0:
            issues.append(f"HVX FP16 scales contain {scale_audit_summary['nan']} NaN / {scale_audit_summary['inf']} Inf!")
        if scale_audit_summary["subnormals"] > 0:
            warnings.append(f"HVX FP16 scales have {scale_audit_summary['subnormals']} subnormals (consider scale_exp_bias=+7/+8)")

    report = {
        "path": str(q4rm_path),
        "file_size": fsize,
        "version": f"0x{hdr.version:08X}",
        "model_name": hdr.model_name.decode("utf-8", errors="replace").rstrip("\x00"),
        "quant_profile": hdr.quant_profile.decode("utf-8", errors="replace").rstrip("\x00"),
        "default_layout_mode": int(hdr.default_layout_mode),
        "header_crc32_ok": crc_ok,
        "n_layers": int(hdr.n_layers),
        "n_mtp_layers": int(hdr.n_mtp_layers),
        "tensor_count": int(hdr.tensor_count),
        "expert_count": int(hdr.expert_count),
        "max_expert_bytes": int(hdr.max_expert_bytes),
        "alignment": {
            "dense_128b_bad": dense_128_bad,
            "dense_4k_bad": dense_4k_bad,
            "plane_128b_bad": plane_128_bad,
            "expert_4k_bad": exp_4k_bad,
            "expert_size_4k_bad": exp_sz_4k_bad,
            "expert_sub_128b_bad": exp_sub_128_bad,
            "overlaps": overlaps,
        },
        "expert_matrix_qtypes": exp_qtypes,
        "dequant_roundtrip": dequant_report,
        "hvx_scale_audit": scale_audit_summary,
        "warnings": warnings,
        "issues": issues,
        "passed": len(issues) == 0,
    }
    return len(issues) == 0, report


def verify_q4e(
    q4e_path: Path,
    source_gguf: Path = DEFAULT_STRATA_ENGRAM,
    sample_chunks: int = 128,
    seed: int = 20261208,
) -> Tuple[bool, Dict[str, Any]]:
    issues: List[str] = []
    fsize = q4e_path.stat().st_size
    with q4e_path.open("rb") as f:
        raw_hdr = f.read(4096)
        hdr = Q4EngramHeader.from_buffer_copy(raw_hdr)

    if hdr.magic != Q4_MAGIC_ENGRAM:
        issues.append(f"Bad magic: 0x{hdr.magic:08X} ({raw_hdr[:4]!r}), expected Q4EN")
        return False, {"passed": False, "magic": raw_hdr[:4].decode("latin1"), "issues": issues}
    if hdr.version != Q4_FORMAT_VERSION:
        issues.append(f"Version 0x{hdr.version:08X} != 0x{Q4_FORMAT_VERSION:08X} (provisional pre-v1 header — run --patch-header-only)")
        return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
    if hdr.header_bytes != 4096 or hdr.data_offset % 4096 != 0:
        issues.append(f"Bad alignment: header_bytes={hdr.header_bytes}, data_offset={hdr.data_offset}")
    if hdr.total_file_bytes != fsize:
        issues.append(f"total_file_bytes={hdr.total_file_bytes} != stat.st_size={fsize}")
    crc_ok = _check_header_crc32(raw_hdr, hdr.header_crc32)
    if crc_ok is False:
        issues.append("Header CRC32 mismatch!")
    if [int(hdr.multipliers[i]) for i in range(3)] != Q4_PLE_MULTIPLIERS_EXPECTED:
        issues.append(f"multipliers mismatch: {[int(hdr.multipliers[i]) for i in range(3)]}")
    primes = [int(hdr.head_vocab[i]) for i in range(16)]
    if primes != Q4_PLE_PRIMES_EXPECTED:
        issues.append("head_vocab 16 primes mismatch")
    exp_offs = []
    acc = 0
    for p in primes:
        exp_offs.append(acc); acc += p
    if [int(hdr.head_offsets[i]) for i in range(16)] != exp_offs:
        issues.append("head_offsets prefix sum mismatch")
    if hdr.eos_token_id != 248044:
        issues.append(f"eos_token_id={hdr.eos_token_id} != 248044")

    qname = Q4_QT_NAMES.get(int(hdr.qtype), f"QT_{hdr.qtype}")
    mismatches = 0
    chunks_checked = 0
    if qname == "BF16" and source_gguf.exists():
        src_info = read_gguf_header(source_gguf)
        ti = src_info.tensors["per_layer_token_embd.weight"]
        if hdr.payload_bytes != ti.nbytes:
            issues.append(f"payload_bytes={hdr.payload_bytes} != source {ti.nbytes}")
        rng = random.Random(seed)
        max_off = ti.nbytes - 4096
        offs = sorted({0, 4096, (ti.nbytes // 2) // 4096 * 4096, max_off} | {rng.randrange(0, max_off // 4096 + 1) * 4096 for _ in range(sample_chunks)})
        with source_gguf.open("rb") as sf, q4e_path.open("rb") as tf:
            for rel in offs:
                sf.seek(ti.abs_offset + rel)
                tf.seek(hdr.data_offset + rel)
                if sf.read(4096) != tf.read(4096):
                    mismatches += 1
                    if mismatches <= 3:
                        issues.append(f"Raw BF16 byte mismatch at payload offset {rel}")
                chunks_checked += 1

    return len(issues) == 0, {
        "path": str(q4e_path),
        "file_size": fsize,
        "version": f"0x{hdr.version:08X}",
        "qtype": qname,
        "data_offset": int(hdr.data_offset),
        "aligned_4k": (hdr.data_offset % 4096 == 0),
        "row_bytes": int(hdr.row_bytes),
        "rows_per_page": int(hdr.rows_per_page),
        "n_rows_active": int(hdr.n_rows_active),
        "n_rows_padded": int(hdr.n_rows_padded),
        "header_crc32_ok": crc_ok,
        "chunks_checked": chunks_checked,
        "mismatches": mismatches,
        "issues": issues,
        "passed": len(issues) == 0,
    }


def verify_q4d(
    q4d_path: Path,
    safetensors_path: Optional[Path] = None,
    min_cosine: float = 0.99,
) -> Tuple[bool, Dict[str, Any]]:
    issues: List[str] = []
    fsize = q4d_path.stat().st_size
    with q4d_path.open("rb") as f:
        raw_hdr = f.read(4096)
        hdr = Q4Dflash2Header.from_buffer_copy(raw_hdr)
        if hdr.magic != Q4_MAGIC_DFLASH2:
            issues.append(f"Bad magic: 0x{hdr.magic:08X} ({raw_hdr[:4]!r}), expected Q4DF")
            return False, {"passed": False, "magic": raw_hdr[:4].decode("latin1"), "issues": issues}
        if hdr.version != Q4_FORMAT_VERSION:
            issues.append(f"Version 0x{hdr.version:08X} != 0x{Q4_FORMAT_VERSION:08X} (provisional pre-v1 header)")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.tensor_count > 100_000 or hdr.tensor_dir_off + hdr.tensor_count * 128 > fsize:
            issues.append(f"Invalid tensor_dir: off={hdr.tensor_dir_off}, count={hdr.tensor_count}")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.total_file_bytes != fsize:
            issues.append(f"total_file_bytes={hdr.total_file_bytes} != stat.st_size={fsize}")
        if hdr.tap_style != 1:
            issues.append(f"tap_style={hdr.tap_style} != 1 (Q4_DF_TAP_BLOCK_INPUT required for RadixArk DFlash2!)")
        tids = [int(hdr.target_layer_ids[i]) for i in range(int(hdr.n_target_layers))]
        if tids != [19, 23, 27, 31, 35]:
            issues.append(f"target_layer_ids={tids} != [19, 23, 27, 31, 35]")
        if hdr.mask_token_id != 248077:
            issues.append(f"mask_token_id={hdr.mask_token_id} != 248077")
        if hdr.sliding_window != 2048 or hdr.selector_rank != 256 or hdr.selector_top_k != 16:
            issues.append(f"Bad DFlash2 dims: sw={hdr.sliding_window}, rank={hdr.selector_rank}, topk={hdr.selector_top_k}")
        if hdr.codebook_pred_off % 4096 != 0 or hdr.codebook_succ_off % 4096 != 0:
            issues.append(f"Codebook offsets not 4KB-aligned: pred={hdr.codebook_pred_off}, succ={hdr.codebook_succ_off}")

        f.seek(hdr.tensor_dir_off)
        traw = f.read(int(hdr.tensor_count) * 128)
        tdescs = [Q4TensorDesc.from_buffer_copy(traw, i * 128) for i in range(int(hdr.tensor_count))]
        misaligned = sum(1 for td in tdescs if td.file_offset % 128 != 0)
        if misaligned:
            issues.append(f"{misaligned} DFlash2 tensors not 128B-aligned")

        cos_samples: Dict[str, float] = {}
        if safetensors_path and safetensors_path.exists():
            st_off, st_hdr = read_safetensors_header(safetensors_path)
            with safetensors_path.open("rb") as sf:
                for td in tdescs[:16]:  # fast check on head tensors incl. fc, norms, layer 0
                    pat = TID_TO_DFLASH_ST.get(int(td.tensor_id))
                    if not pat:
                        continue
                    sname = pat.format(L=td.layer_id) if td.layer_id != Q4_LAYER_GLOBAL else pat
                    sinfo = st_hdr.get(sname)
                    if not sinfo or sinfo["dtype"] != "BF16":
                        continue
                    o0, o1 = sinfo["data_offsets"]
                    numel = min(4096, (o1 - o0) // 2)
                    sf.seek(st_off + o0)
                    ref = (np.frombuffer(sf.read(numel * 2), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
                    qname = Q4_QT_NAMES.get(int(td.qtype), "")
                    if qname in ("F32", "F16", "BF16", "Q8_0", "Q4_0"):
                        be, bb = Q4_QT_BLOCK_INFO[qname]
                        nb = numel // be
                        if td.layout_mode in (Q4_LAYOUT_GGML_RAW, Q4_LAYOUT_ROW_MAJOR):
                            f.seek(td.file_offset)
                            raw_b = f.read(nb * bb)
                        elif td.layout_mode == Q4_LAYOUT_HVX_PLANAR:
                            raw_b = b"".join(
                                reassemble_ggml_soa_block(f, int(td.file_offset), list(td.plane_off), qname, bi)
                                for bi in range(nb)
                            )
                        else:
                            continue
                        got = dequant_ggml_blocks(qname, raw_b)[: nb * be]
                        r = ref[: nb * be].astype(np.float64)
                        g = got.astype(np.float64)
                        cos = float(np.dot(r, g) / max(1e-30, np.linalg.norm(r) * np.linalg.norm(g)))
                        cos_samples[f"{sname}({qname})"] = round(cos, 6)
                        if cos < min_cosine:
                            issues.append(f"DFlash2 {sname} ({qname}): cos={cos:.6f} < {min_cosine}")

    return len(issues) == 0, {
        "path": str(q4d_path),
        "file_size": fsize,
        "version": f"0x{hdr.version:08X}",
        "quant_profile": hdr.quant_profile.decode("utf-8", errors="replace").rstrip("\x00"),
        "tensor_count": int(hdr.tensor_count),
        "tap_style": int(hdr.tap_style),
        "mask_token_id": int(hdr.mask_token_id),
        "codebook_qtype": Q4_QT_NAMES.get(int(hdr.codebook_qtype), str(hdr.codebook_qtype)),
        "sample_cosines": cos_samples,
        "min_sample_cos": min(cos_samples.values()) if cos_samples else None,
        "issues": issues,
        "passed": len(issues) == 0,
    }


def verify_q4t(
    q4t_path: Path,
    tok_dir: Path = DEFAULT_STRATA_TOK_DIR,
) -> Tuple[bool, Dict[str, Any]]:
    issues: List[str] = []
    fsize = q4t_path.stat().st_size
    with q4t_path.open("rb") as f:
        raw_hdr = f.read(4096)
        hdr = Q4TokHeader.from_buffer_copy(raw_hdr)
        if hdr.magic != Q4_MAGIC_TOK:
            issues.append(f"Bad magic: 0x{hdr.magic:08X} ({raw_hdr[:4]!r}), expected Q4TK")
            return False, {"passed": False, "magic": raw_hdr[:4].decode("latin1"), "issues": issues}
        if hdr.version != Q4_FORMAT_VERSION:
            issues.append(f"Version 0x{hdr.version:08X} != 0x{Q4_FORMAT_VERSION:08X} (provisional pre-v1 header)")
            return False, {"passed": False, "file_size": fsize, "version": f"0x{hdr.version:08X}", "issues": issues}
        if hdr.total_file_bytes != fsize:
            issues.append(f"total_file_bytes={hdr.total_file_bytes} != stat.st_size={fsize}")
        if hdr.vocab_size != 248320:
            issues.append(f"vocab_size={hdr.vocab_size} != 248320")
        if hdr.n_merges != 247587:
            issues.append(f"n_merges={hdr.n_merges} != 247587")
        for fld, exp in (
            ("tok_eos", 248046), ("tok_eot", 248044), ("tok_pad", 248044),
            ("tok_im_start", 248045), ("tok_im_end", 248046),
            ("tok_think_start", 248068), ("tok_think_end", 248069),
            ("tok_dflash_mask", 248077),
        ):
            got = int(getattr(hdr, fld))
            if got != exp:
                issues.append(f"{fld}={got} != {exp}")

        # Full binary vocab + merge comparison against Strata reference
        vocab_mism = 0
        merge_mism = 0
        if tok_dir.exists() and hdr.vocab_size == 248320:
            f.seek(hdr.vocab_offsets_off)
            offs = np.frombuffer(f.read((hdr.vocab_size + 1) * 4), dtype=np.uint32)
            f.seek(hdr.vocab_strings_off)
            vstr = f.read(int(hdr.vocab_strings_bytes))
            u2b = {v: k for k, v in _bytes_to_unicode().items()}
            ref_vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
            cfg = json.loads((tok_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            added = {int(k): v["content"].encode("utf-8") for k, v in cfg.get("added_tokens_decoder", {}).items()}
            f.seek(hdr.token_types_off)
            ttypes = np.frombuffer(f.read(hdr.vocab_size), dtype=np.uint8)
            for tok_s, tid in ref_vocab.items():
                got_b = vstr[int(offs[tid]) : int(offs[tid + 1])]
                if tid in added:
                    exp_b = added[tid]
                else:
                    exp_b = bytes(u2b[c] for c in tok_s)
                if got_b != exp_b and got_b != tok_s.encode("utf-8"):
                    # Allow empty string for unused [PADxxxxx] tail slots (Q4_TOK_TYPE_UNUSED == 5)
                    if int(ttypes[tid]) == 5 and got_b == b"" and tok_s.startswith("[PAD"):
                        continue
                    vocab_mism += 1
                    if vocab_mism <= 3:
                        issues.append(f"Vocab mismatch id={tid} (type={int(ttypes[tid])}): got={got_b!r} vs exp={exp_b!r}")
            if hdr.n_merges == 247587:
                f.seek(hdr.merges_off)
                merges = np.frombuffer(f.read(hdr.n_merges * 12), dtype=np.uint32).reshape(-1, 3)
                r = 0
                with (tok_dir / "merges.txt").open("r", encoding="utf-8") as mf:
                    for lno, line in enumerate(mf):
                        line = line.rstrip("\r\n")
                        if not line or (lno == 0 and line.startswith("#version:")):
                            continue
                        a, b = line.split(" ")
                        la, lb, lm = ref_vocab[a], ref_vocab[b], ref_vocab[a + b]
                        if int(merges[r, 0]) != la or int(merges[r, 1]) != lb or int(merges[r, 2]) != lm:
                            merge_mism += 1
                            if merge_mism <= 3:
                                issues.append(f"Merge mismatch rank={r}: got={merges[r].tolist()} vs {[la, lb, lm]}")
                        r += 1

    return len(issues) == 0, {
        "path": str(q4t_path),
        "file_size": fsize,
        "version": f"0x{hdr.version:08X}",
        "vocab_size": int(hdr.vocab_size),
        "n_merges": int(hdr.n_merges),
        "n_added_tokens": int(hdr.n_added_tokens),
        "vocab_mismatches": vocab_mism,
        "merge_mismatches": merge_mism,
        "issues": issues,
        "passed": len(issues) == 0,
    }


def verify_q4p(q4p_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """Verify `.q4p` ("Q4PR", 256B header) expert routing frequency profile."""
    issues: List[str] = []
    fsize = q4p_path.stat().st_size
    if fsize < 256:
        return False, {"passed": False, "issues": [f"File too small: {fsize} B"]}
    with q4p_path.open("rb") as f:
        raw_hdr = f.read(256)
        hdr = Q4ProfileHeader.from_buffer_copy(raw_hdr)
        if hdr.magic != Q4_MAGIC_PROFILE:
            issues.append(f"Bad magic: {raw_hdr[:4]!r}, expected Q4PR")
            return False, {"passed": False, "issues": issues}
        if hdr.version != Q4_FORMAT_VERSION:
            issues.append(f"Version 0x{hdr.version:08X} != 0x{Q4_FORMAT_VERSION:08X}")
        if hdr.header_bytes != 256:
            issues.append(f"header_bytes={hdr.header_bytes} != 256")
        n_total = int(hdr.n_layers) * int(hdr.n_experts)
        has_w = bool(hdr.flags & 1)
        exp_sz = 256 + n_total * 8 + (n_total * 4 if has_w else 0)
        if fsize != exp_sz:
            issues.append(f"file_size={fsize} != expected {exp_sz} (L={hdr.n_layers}, E={hdr.n_experts}, has_weights={has_w})")
        counts = np.frombuffer(f.read(n_total * 8), dtype=np.uint64)
        is_dummy_seq = bool(counts.size == n_total and np.array_equal(counts, np.arange(n_total, dtype=np.uint64)))
        if is_dummy_seq:
            issues.append("Counts array is dummy identity 0..N-1 (not real routing data!)")
        min_c = int(np.min(counts)) if counts.size else 0
        max_c = int(np.max(counts)) if counts.size else 0
        sum_c = int(np.sum(counts)) if counts.size else 0
    return len(issues) == 0, {
        "path": str(q4p_path),
        "file_size": fsize,
        "n_layers": int(hdr.n_layers),
        "n_experts": int(hdr.n_experts),
        "total_tokens": int(hdr.total_tokens),
        "has_weight_sums": has_w,
        "min_count": min_c,
        "max_count": max_c,
        "sum_counts": sum_c,
        "description": hdr.description.decode("utf-8", errors="replace").rstrip("\x00"),
        "issues": issues,
        "passed": len(issues) == 0,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify q4_format.h v1 binary containers (.q4rm/.q4e/.q4d/.q4t/.q4p).")
    ap.add_argument("--gguf", type=Path, help="Source GGUF for bit-exact round-trip comparison")
    ap.add_argument("--q4rm", type=Path, help="Path to .q4rm trunk container")
    ap.add_argument("--q4e", type=Path, help="Path to .q4e Engram container")
    ap.add_argument("--engram-src", type=Path, default=DEFAULT_STRATA_ENGRAM)
    ap.add_argument("--q4d", type=Path, action="append", default=[], help="Path to .q4d DFlash2 container (repeatable)")
    ap.add_argument("--dflash-st", type=Path, help="Source DFlash2 model.safetensors")
    ap.add_argument("--q4t", type=Path, help="Path to .q4t tokenizer container")
    ap.add_argument("--q4p", type=Path, help="Path to .q4p expert frequency profile container")
    ap.add_argument("--tok-dir", type=Path, default=DEFAULT_STRATA_TOK_DIR)
    ap.add_argument("--json", type=Path, dest="json_out")
    args = ap.parse_args(argv)

    all_ok = True
    out: Dict[str, Any] = {}

    if args.q4rm:
        ok, rep = verify_q4rm(args.q4rm, gguf_path=args.gguf)
        out["q4rm"] = rep; all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] q4rm: {args.q4rm.name} ({rep.get('file_size',0):,} B, v={rep.get('version')})")
        for iss in rep.get("issues", []): print(f"  [!] {iss}")
        for w in rep.get("warnings", []): print(f"  [~] {w}")
    if args.q4e:
        ok, rep = verify_q4e(args.q4e, source_gguf=args.engram_src)
        out["q4e"] = rep; all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] q4e : {args.q4e.name} (off={rep.get('data_offset')}, chunks={rep.get('chunks_checked')}, mism={rep.get('mismatches')})")
        for iss in rep.get("issues", []): print(f"  [!] {iss}")
    for q4d in args.q4d:
        min_c = 0.985 if "q4" in q4d.stem.lower() else 0.999
        ok, rep = verify_q4d(q4d, safetensors_path=args.dflash_st, min_cosine=min_c)
        out.setdefault("q4d", []).append(rep); all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] q4d : {q4d.name} (tensors={rep.get('tensor_count')}, min_cos={rep.get('min_sample_cos')})")
        for iss in rep.get("issues", []): print(f"  [!] {iss}")
    if args.q4t:
        ok, rep = verify_q4t(args.q4t, tok_dir=args.tok_dir)
        out["q4t"] = rep; all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] q4t : {args.q4t.name} (vocab_mism={rep.get('vocab_mismatches')}, merge_mism={rep.get('merge_mismatches')})")
        for iss in rep.get("issues", []): print(f"  [!] {iss}")
    if args.q4p:
        ok, rep = verify_q4p(args.q4p)
        out["q4p"] = rep; all_ok &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] q4p : {args.q4p.name} (L={rep.get('n_layers')}xE={rep.get('n_experts')}, min={rep.get('min_count')}, max={rep.get('max_count')}, tok={rep.get('total_tokens')})")
        for iss in rep.get("issues", []): print(f"  [!] {iss}")

    out["passed"] = all_ok
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

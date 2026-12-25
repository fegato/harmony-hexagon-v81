#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Theoretical ceilings for decode / prefill / KV from a JSON of measured hardware and model sizes.

  python3 ceiling.py model.json

Patched from sybil-solutions/inference-optimisation-skill (MIT, fda968e) with:
  - PR #3/#4/#13/#31/#36 atomic fix: removes stray trailing `* n` AND counts shared draft
    weights once per batched engine step (not `n` times).
  - PR #4/#22/#33 + SM8850 Harmony extensions: recurrent GDN/SSM state R+W (`gdn_state_gb`),
    sparse QSA attention cap (`qsa_top_k`, `idx_k_bytes_per_token`), correlated expert union
    (`corr_factor`), batched 1-pass shortlist (`shortlist_idx_gb`, `shortlist_rerank_gb`),
    DFlash2 (`draft_type="dflash2"`), and UFS/NVMe offload miss roof (`ufs_qd8_gbs`).
"""
import json
import sys


def step_bytes_gb(m, drafts, ctx=0, n=1, corr_factor=1.0, batch_shortlist=True):
    """Total DRAM bytes (decimal GB = 1e9 B) read per decode/verify step across `n` streams."""
    experts_gb = m.get("experts_gb", 0.0)
    if experts_gb:
        p = m["top_k"] / m["n_experts"]
        u_iid = 1.0 - (1.0 - p) ** ((drafts + 1) * n) if (drafts > 0 or n > 1) else p
        u_eff = max(p, u_iid * corr_factor)
    else:
        u_eff = 0.0

    kv_b = m.get("kv_bytes_per_token", 0.0)
    qsa_top_k = m.get("qsa_top_k")
    idx_b = m.get("idx_k_bytes_per_token", 0.0)
    if qsa_top_k:
        kv_tok_gb = (min(ctx, qsa_top_k) * kv_b + ctx * idx_b) / 1e9
    else:
        kv_tok_gb = (ctx * kv_b) / 1e9

    kv_mult = (drafts + 1) if m.get("kv_per_verify_row") else 1
    state_rw_gb = 2.0 * m.get("gdn_state_gb", m.get("recurrent_state_gb", 0.0))

    verify = (
        m["dense_gb"]
        + m["lm_head_gb"]
        + experts_gb * u_eff
        + n * (kv_tok_gb * kv_mult + state_rw_gb)
    )

    # Draft weights are read ONCE per engine step across all `n` concurrent streams (PR #4/#13).
    if drafts <= 0:
        draft = 0.0
    elif m.get("draft_type") == "dflash2":
        sl_idx = m.get("shortlist_idx_gb", 0.0)
        sl_rr = m.get("shortlist_rerank_gb", 0.0)
        if sl_idx > 0:
            head_gb = (sl_idx + drafts * sl_rr) if batch_shortlist else drafts * (sl_idx + sl_rr)
        else:
            head_gb = drafts * m.get("draft_head_gb", m["lm_head_gb"])
        draft = m.get("df2_5l_gb", m.get("draft_layer_gb", 0.0)) + head_gb
    else:
        if m.get("mtp_experts_gb"):
            p = m["top_k"] / m["n_experts"]
            u_mtp = 1.0 - (1.0 - p) ** n
            layer_gb = m.get("mtp_dense_gb", 0.0) + m["mtp_experts_gb"] * u_mtp
        else:
            layer_gb = m.get("draft_layer_gb", 0.0)
        draft = drafts * (layer_gb + m.get("draft_head_gb", m["lm_head_gb"]))

    return verify + draft


def decode_ceiling(m, drafts, accept, ctx=0, n=1, corr_factor=1.0, batch_shortlist=True):
    """Aggregate decode ceiling (tok/s) across `n` concurrent streams (PR #3/#4/#13/#31/#36 fix)."""
    step_gb = step_bytes_gb(m, drafts, ctx=ctx, n=n, corr_factor=corr_factor, batch_shortlist=batch_shortlist)
    return m["bandwidth_gbs"] * (accept * n) / step_gb


def prefill_ceiling(m, L):
    linear = 2.0 * m["active_params_b"] * 1e9
    qsa_top_k = m.get("qsa_top_k")
    eff_pos = min(L / 2.0, float(qsa_top_k)) if qsa_top_k else (L / 2.0)
    attn = 4.0 * m.get("attn_layers", 0) * m.get("attn_heads", 0) * m.get("head_dim", 0) * eff_pos
    idx_flops = 0.0
    if qsa_top_k and m.get("idx_heads", 0) and m.get("idx_dim", 0):
        idx_flops = 2.0 * m.get("attn_layers", 0) * m["idx_heads"] * m["idx_dim"] * (L / 8.0)
    return m["mfu"] * m["peak_tflops"] * 1e12 / (linear + attn + idx_flops + m.get("extra_flops_per_token", 0.0))


def main(path):
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    name = m.get("name", path)
    print(f"{name}: bandwidth {m['bandwidth_gbs']} GB/s, peak {m['peak_tflops']} TFLOPS, MFU {m['mfu']}")
    ctxs = m.get("contexts", [0])
    for n in m.get("concurrency", [1]):
        print(f"\nDecode ceiling, concurrency {n} (aggregate tok/s):")
        print("  drafts accept" + "".join(f"{c // 1024:>8}K" for c in ctxs))
        for s in m.get("spec", [{"drafts": 0, "accept": 1.0}]):
            row = "".join(
                f"{decode_ceiling(m, s['drafts'], s['accept'], c, n):9.1f}" for c in ctxs
            )
            print(f"  {s['drafts']:>6} {s['accept']:>6}{row}")
    print("\nPrefill ceiling (tok/s, practical):")
    for L in m.get("contexts", [4096]):
        print(f"  {L // 1024:>4}K {prefill_ceiling(m, L):8.0f}")
    if m.get("kv_bytes_per_token"):
        kv_256k = m["kv_bytes_per_token"] * 262144 / 1e9
        idx_256k = m.get("idx_k_bytes_per_token", 0) * 262144 / 1e9
        extra = f" (+ {idx_256k:.2f} GB indexer)" if idx_256k else ""
        print(f"\nKV: {kv_256k:.2f} GB{extra} per 256K-token stream")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0 if len(sys.argv) >= 2 else 1)
    main(sys.argv[1])

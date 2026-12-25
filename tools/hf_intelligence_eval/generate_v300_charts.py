#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Generate publication-grade Original-vs-Harmony v3.0.0 intelligence benchmark
charts (PNG + SVG) directly from the public JSON receipts in `eval_results/`.

Reproducible by anyone:
  python3 tools/hf_intelligence_eval/generate_v300_charts.py \
      --eval-dir ./eval_results \
      --out-dir  ./assets/charts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def configure_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#fafbfd",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#d8dee9",
        "axes.linewidth": 0.9,
        "grid.color": "#e5e9f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "text.color": "#1e293b",
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#1e293b",
    })


HALO = dict(facecolor="#ffffff", alpha=0.84, edgecolor="none", pad=0.6)


def save_pair(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p_png = out_dir / f"{stem}.png"
    p_svg = out_dir / f"{stem}.svg"
    fig.savefig(p_png, dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(p_svg, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"SAVED: {p_png} & {p_svg}")


def make_chart_03_llm_benchmarks(data: dict, out_dir: Path) -> None:
    ta = data["track_a_core_llm"]
    by_task = {b["task"]: b for b in ta["benchmarks"]}
    agg = ta["aggregates"]
    mc = ta["math_and_coding_breakdown"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.8, 8.6), gridspec_kw={"width_ratios": [1.18, 1.02]})
    fig.suptitle(
        "Original Qwen4-35B-A3B (~111 GB) vs Shipped Harmony V6-B + Q4E2 (22.74 GB, 4.9× Smaller) — Official lm-evaluation-harness",
        fontsize=14.4, fontweight="bold", y=0.976, color="#0f172a",
    )
    fig.text(
        0.5, 0.938,
        "EleutherAI lm_eval 0.4.13 · 0-shot · 12,063 real English & Arabic questions + full WikiText-2 · Exact SHA-256-verified shipped .q4rm + .q4e2 packs · eval_results/intelligence_benchmark_v300.json",
        ha="center", fontsize=9.3, color="#64748b",
    )

    # Panel A: All 9 benchmarks + 3 macro means
    rows_a = [
        ("MMLU 57-Subj (EN, 2,850 Qs)",         by_task["mmlu"]["original_pct"],                             by_task["mmlu"]["harmony_pct"]),
        ("WinoGrande (EN, full 1,267 Qs)",      by_task["winogrande"]["original_pct"],                       by_task["winogrande"]["harmony_pct"]),
        ("ARC-Challenge (EN, full 1,172 Qs)",   by_task["arc_challenge"]["original_pct"],                    by_task["arc_challenge"]["harmony_pct"]),
        ("TruthfulQA MC2 (EN, full 817 Qs)",    by_task["truthfulqa_mc2"]["original_pct"],                   by_task["truthfulqa_mc2"]["harmony_pct"]),
        ("Arabic ARC-C (AR, full 1,160 Qs)",    by_task["arabic_mt_arc_challenge"]["original_pct"],          by_task["arabic_mt_arc_challenge"]["harmony_pct"]),
        ("AlGhafa MSA (AR, full 895 Qs)",       by_task["arabic_leaderboard_alghafa_meta_ar_msa"]["original_pct"], by_task["arabic_leaderboard_alghafa_meta_ar_msa"]["harmony_pct"]),
        ("INCLUDE-44 Arabic (AR, full 552 Qs)", by_task["include_base_44_arabic"]["original_pct"],           by_task["include_base_44_arabic"]["harmony_pct"]),
        ("AlGhafa Dialects (AR, 500 Qs)",       by_task["arabic_leaderboard_alghafa_meta_ar_dialects"]["original_pct"], by_task["arabic_leaderboard_alghafa_meta_ar_dialects"]["harmony_pct"]),
        ("Arabic-MMLU 57-Subj (AR, 2,850 Qs)",  by_task["arabic_leaderboard_arabic_mmlu"]["original_pct"],   by_task["arabic_leaderboard_arabic_mmlu"]["harmony_pct"]),
        ("English 4-Task Mean",                 agg["english_4_tasks"]["original_mean_pct"],                 agg["english_4_tasks"]["harmony_mean_pct"]),
        ("Arabic 5-Task Mean",                  agg["arabic_5_tasks"]["original_mean_pct"],                  agg["arabic_5_tasks"]["harmony_mean_pct"]),
        ("ALL 9-Task Macro Mean",               agg["all_9_tasks"]["original_mean_pct"],                     agg["all_9_tasks"]["harmony_mean_pct"]),
    ]

    ya = np.arange(len(rows_a))
    bh = 0.36
    orig_a = [r[1] for r in rows_a]
    harm_a = [r[2] for r in rows_a]

    ax1.axhline(8.5, color="#94a3b8", linestyle="-", linewidth=1.1, zorder=1)
    ax1.barh(ya - bh / 2, orig_a, height=bh, color="#64748b", label="Original Untouched Qwen/Qwen4-35B-A3B (~111 GB FP16/BF16)", zorder=3)
    colors_h = ["#2563eb"] * 9 + ["#0d9488", "#0d9488", "#1d4ed8"]
    ax1.barh(ya + bh / 2, harm_a, height=bh, color=colors_h, label="Shipped Harmony V6-B + Q4E2 (22.74 GB, 4.9× Smaller)", zorder=3)

    for yi, (_, o, h) in enumerate(rows_a):
        d = h - o
        ret = (h / o) * 100.0
        fw = "bold" if yi >= 9 else "normal"
        ax1.text(o + 0.55, yi - bh / 2, f"{o:.2f}%", va="center", fontsize=7.8, color="#334155")
        ax1.text(
            h + 0.55, yi + bh / 2,
            f"{h:.2f}%  ({d:+.2f} pp | {ret:.1f}% ret)",
            va="center", fontsize=8.0, fontweight="bold" if yi >= 9 else "semibold",
            color="#0f766e" if d >= 0 else "#1d4ed8",
            bbox=HALO, zorder=5,
        )

    ax1.set_yticks(ya)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=8.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(35, 111.5)
    ax1.set_xlabel("0-Shot Accuracy (%) — Higher is Better", fontsize=10, fontweight="bold")
    ax1.set_title("A. All 9 Official English & Arabic Benchmarks + Macro Retention", fontsize=11.8, fontweight="bold", pad=10)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True, fontsize=8.5, facecolor="#ffffff", edgecolor="#cbd5e1")

    # Panel B: Math & Coding/CS Deep Dive (EN + AR) + WikiText-2 & KL Gate Summary Box
    en_cs_map = {s["subject"]: s for s in mc["en_coding_cs"]["subjects"]}
    en_m_map = {s["subject"]: s for s in mc["en_math"]["subjects"]}
    ar_cs_map = {s["subject"]: s for s in mc["ar_coding_cs"]["subjects"]}

    rows_b = [
        ("EN Coding & CS Mean (4 subj, 200 Qs)",   mc["en_coding_cs"]["original_mean_pct"], mc["en_coding_cs"]["harmony_mean_pct"], True),
        ("  ↳ High School CS (EN)",                 en_cs_map["mmlu_high_school_computer_science"]["original_pct"], en_cs_map["mmlu_high_school_computer_science"]["harmony_pct"], False),
        ("  ↳ Computer Security (EN)",              en_cs_map["mmlu_computer_security"]["original_pct"],            en_cs_map["mmlu_computer_security"]["harmony_pct"], False),
        ("  ↳ College CS (EN)",                     en_cs_map["mmlu_college_computer_science"]["original_pct"],     en_cs_map["mmlu_college_computer_science"]["harmony_pct"], False),
        ("EN Math Mean (6 subj, 300 Qs)",           mc["en_math"]["original_mean_pct"],      mc["en_math"]["harmony_mean_pct"],      True),
        ("  ↳ High School Statistics (EN)",         en_m_map["mmlu_high_school_statistics"]["original_pct"],        en_m_map["mmlu_high_school_statistics"]["harmony_pct"], False),
        ("  ↳ Elementary Math (EN)",                en_m_map["mmlu_elementary_mathematics"]["original_pct"],        en_m_map["mmlu_elementary_mathematics"]["harmony_pct"], False),
        ("  ↳ Abstract Algebra (EN)",               en_m_map["mmlu_abstract_algebra"]["original_pct"],              en_m_map["mmlu_abstract_algebra"]["harmony_pct"], False),
        ("AR Coding & CS Mean (4 subj, 200 Qs)",    mc["ar_coding_cs"]["original_mean_pct"], mc["ar_coding_cs"]["harmony_mean_pct"], True),
        ("  ↳ High School CS (AR)",                 ar_cs_map["arabic_leaderboard_arabic_mmlu_high_school_computer_science"]["original_pct"], ar_cs_map["arabic_leaderboard_arabic_mmlu_high_school_computer_science"]["harmony_pct"], False),
        ("AR Math Mean (6 subj, 300 Qs)",           mc["ar_math"]["original_mean_pct"],      mc["ar_math"]["harmony_mean_pct"],      True),
    ]

    yb = np.arange(len(rows_b))
    bhb = 0.35
    ax2.barh(yb - bhb / 2, [r[1] for r in rows_b], height=bhb, color="#64748b", label="Original Untouched Qwen4-35B-A3B", zorder=3)
    ax2.barh(
        yb + bhb / 2, [r[2] for r in rows_b], height=bhb,
        color=["#7c3aed" if r[3] else "#3b82f6" for r in rows_b],
        label="Shipped Harmony V6-B + Q4E2 (Purple = Category Mean)", zorder=3,
    )

    for yi, (_, o, h, is_mean) in enumerate(rows_b):
        d = h - o
        ret = (h / o) * 100.0
        ax2.text(o + 0.6, yi - bhb / 2, f"{o:.1f}%", va="center", fontsize=7.6, color="#334155")
        ax2.text(
            h + 0.6, yi + bhb / 2,
            f"{h:.1f}% ({d:+.1f} pp | {ret:.1f}%)",
            va="center", fontsize=7.9,
            fontweight="bold" if is_mean else "normal",
            color="#5b21b6" if is_mean else "#1d4ed8",
            bbox=HALO, zorder=5,
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=8.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(20, 122.0)
    ax2.set_xlabel("0-Shot Accuracy (%) — Higher is Better", fontsize=10, fontweight="bold")
    ax2.set_title("B. Math & Coding / CS Retention (English & Arabic MMLU Subsets)", fontsize=11.8, fontweight="bold", pad=10)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=True, fontsize=8.5, facecolor="#ffffff", edgecolor="#cbd5e1")

    wt = by_task["wikitext"]
    klg = ta["bilingual_kl_parity_gate"]
    wt_bpb_o = wt["original_raw"]["bits_per_byte,none"]
    wt_bpb_h = wt["harmony_raw"]["bits_per_byte,none"]
    footer = (
        f"Exact Same-Corpus Parity:  WikiText-2 (Full Test, 62 docs): Original {wt['original_ppl']:.2f} → Harmony {wt['harmony_ppl']:.2f} PPL ({wt['delta_ppl']:+.2f}, bpb {wt_bpb_o:.4f} → {wt_bpb_h:.4f})  |  Footprint: ~111 GB → 22.74 GB (4.9× smaller)\n"
        f"Live Packed .q4rm + .q4e2 Bilingual KL Gate:  EN (8 docs) KL {klg['en_eval']['kl_div']:.4f} / Top-1 {klg['en_eval']['top1_match_pct']:.2f}%   ·   "
        f"AR MSA+Gulf (4 docs) KL {klg['ar_msa_gulf']['kl_div']:.4f} / Top-1 {klg['ar_msa_gulf']['top1_match_pct']:.2f}% (PPL {klg['ar_msa_gulf']['orig_ppl']:.2f} → {klg['ar_msa_gulf']['harm_ppl']:.2f})"
    )
    fig.text(
        0.5, 0.015, footer, ha="center", va="bottom", fontsize=8.3, fontweight="semibold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#eff6ff", edgecolor="#2563eb", linewidth=1.1),
    )

    plt.tight_layout(rect=[0, 0.085, 1, 0.915])
    save_pair(fig, out_dir, "v300_03_llm_intelligence_benchmarks")


def make_chart_04_multimodal_suite(data: dict, out_dir: Path) -> None:
    tb = data["track_b_voice_asr_fleurs"]
    tc = data["track_c_voice_tts_bilingual"]
    td = data["track_d_arabic_ocr_and_f2_guard"]
    te1 = data["track_e1_tier0_reflex"]
    te2 = data["track_e2_vision_27l_vit"]
    tf = data["track_f_image_studio_ming02"]

    fig, axes = plt.subplots(2, 2, figsize=(19.8, 12.2))
    (ax1, ax2), (ax3, ax4) = axes
    fig.suptitle(
        "Harmony v3.0.0 All-In-One Multimodal Suite — Original Upstream vs Shipped Quantized Packs (All 6 Modalities)",
        fontsize=15.0, fontweight="bold", y=0.980, color="#0f172a",
    )
    fig.text(
        0.5, 0.952,
        "100% real-model side-by-side verification on public benchmarks (FLEURS, ArocrBench, lm_eval, real images) · Raw receipts in eval_results/intelligence_benchmark_v300.json",
        ha="center", fontsize=9.5, color="#64748b",
    )

    # ------------------------------------------------------------------
    # Panel A: Voice ASR (FLEURS Full ar_eg 428 + en_us 647) — WER% (Lower = Better)
    # ------------------------------------------------------------------
    nano = tb["cohere_transcribe_2_nano_day1_builtin"]
    p2b = tb["cohere_transcribe_2_2b_optional_16gb_pro"]
    asr_rows = [
        ("Cohere Nano\nEnglish (647 WAVs)\n294 MB (3.6× smaller)", nano["en_us"]["original_fp16"]["wer_norm_pct"], nano["en_us"]["harmony_c11_q4q8"]["wer_norm_pct"]),
        ("Cohere Nano\nArabic (428 WAVs)\n294 MB (3.6× smaller)",  nano["ar_eg"]["original_fp16"]["wer_norm_pct"], nano["ar_eg"]["harmony_c11_q4q8"]["wer_norm_pct"]),
        ("Cohere 2B Pro\nEnglish (647 WAVs)\n1.28 GB (3.2× smaller)", p2b["en_us"]["original_fp16"]["wer_norm_pct"], p2b["en_us"]["harmony_c11_q4q8"]["wer_norm_pct"]),
        ("Cohere 2B Pro\nArabic (428 WAVs)\n1.28 GB (3.2× smaller)",  p2b["ar_eg"]["original_fp16"]["wer_norm_pct"], p2b["ar_eg"]["harmony_c11_q4q8"]["wer_norm_pct"]),
    ]
    y1 = np.arange(len(asr_rows))
    bw = 0.34
    ax1.barh(y1 - bw / 2, [r[1] for r in asr_rows], height=bw, color="#64748b", label="Original Upstream FP16 (PyTorch)", zorder=3)
    ax1.barh(y1 + bw / 2, [r[2] for r in asr_rows], height=bw, color="#2563eb", label="Shipped Harmony C11 Q4/Q8 (.q4aud)", zorder=3)
    for yi, (_, o, h) in enumerate(asr_rows):
        d = h - o
        ax1.text(o + 0.14, yi - bw / 2, f"{o:.2f}%", va="center", fontsize=8.3, color="#334155")
        ax1.text(h + 0.14, yi + bw / 2, f"{h:.2f}% ({d:+.2f} pp)", va="center", fontsize=8.5, fontweight="bold", color="#0f766e" if d <= 0 else "#1d4ed8")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in asr_rows], fontsize=8.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(0, 10.4)
    ax1.set_xlabel("Normalized Word Error Rate — WER % (Lower is Better)", fontsize=9.6, fontweight="bold")
    ax1.set_title("A. Voice ASR (google/fleurs Full Test — 1,075 Real WAVs)", fontsize=11.6, fontweight="bold", pad=8)
    ax1.grid(axis="x", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, fontsize=8.3, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # Panel B: Voice TTS (Audar Bilingual) & Arabic OCR (Waraqa Turath H=96) — Lower Error = Better
    # ------------------------------------------------------------------
    ts_up = tc["summary"]["original_fp16_fp32"]
    ts_c11 = tc["summary"]["harmony_q8_c11"]
    ocr_fp = td["page_metrics_vs_gt"]["original_fp32_onnx_cropped_lines"]
    ocr_q8 = td["page_metrics_vs_gt"]["harmony_q8_c11_full_page_e2e"]
    b_rows = [
        ("Audar TTS — EN WER\n(10 utt, 10/10 exact*)",         ts_up["en"]["wer_norm_pct"],       ts_c11["en"]["wer_norm_pct"]),
        ("Audar TTS — AR Gulf WER\n(10 Saudi/Gulf utt)",        ts_up["ar_gulf"]["wer_norm_pct"],  ts_c11["ar_gulf"]["wer_norm_pct"]),
        ("Audar TTS — AR Gulf CER\n(10 Saudi/Gulf utt)",        ts_up["ar_gulf"]["cer_norm_pct"],  ts_c11["ar_gulf"]["cer_norm_pct"]),
        ("Audar TTS — AR MSA WER\n(10 MSA utt)",                ts_up["ar_msa"]["wer_norm_pct"],   ts_c11["ar_msa"]["wer_norm_pct"]),
        ("Audar TTS — AR MSA CER\n(10 MSA utt)",                ts_up["ar_msa"]["cer_norm_pct"],   ts_c11["ar_msa"]["cer_norm_pct"]),
        ("Waraqa Turath OCR — Base WER\n(50 multi-line pages)", ocr_fp["base_wer_pct"],            ocr_q8["base_wer_pct"]),
        ("Waraqa Turath OCR — Base CER\n(3.8× smaller, 35 MB)", ocr_fp["base_cer_pct"],            ocr_q8["base_cer_pct"]),
    ]
    y2 = np.arange(len(b_rows))
    ax2.axhline(4.5, color="#94a3b8", linestyle="-", linewidth=1.0, zorder=1)
    ax2.barh(y2 - bw / 2, [r[1] for r in b_rows], height=bw, color="#64748b", label="Original Upstream Strict FP32 (PyTorch / ONNX)", zorder=3)
    ax2.barh(y2 + bw / 2, [r[2] for r in b_rows], height=bw, color="#0d9488", label="Shipped Harmony C11 Q8 (.q4aud / .q4ocr)", zorder=3)
    for yi, (_, o, h) in enumerate(b_rows):
        d = h - o
        fmt = "{:.3f}%" if yi >= 5 else "{:.2f}%"
        dfmt = "{:+.3f} pp" if yi >= 5 else "{:+.2f} pp"
        ax2.text(o + 0.16, yi - bw / 2, fmt.format(o), va="center", fontsize=8.0, color="#334155")
        ax2.text(h + 0.16, yi + bw / 2, f"{fmt.format(h)} ({dfmt.format(d)})", va="center", fontsize=8.1, fontweight="bold", color="#0f766e")
    ax2.set_yticks(y2)
    ax2.set_yticklabels([r[0] for r in b_rows], fontsize=8.4, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 12.6)
    ax2.set_xlabel("Error Rate — WER / CER % (Lower is Better; *EN TTS delta = ITN digit formatting)", fontsize=9.1, fontweight="bold")
    ax2.set_title("B. Bilingual Voice TTS (Cohere-2B Oracle) & Arabic OCR (50 Real Pages)", fontsize=11.6, fontweight="bold", pad=8)
    ax2.grid(axis="x", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.3, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # Panel C: Tier-0 Reflex (Qwen3.5-0.8B FP32 vs Shipped 334 MB Q4RF, 5.1× smaller)
    # ------------------------------------------------------------------
    ro = te1["lm_eval_0shot"]["original"]
    rh = te1["lm_eval_0shot"]["harmony_q4rf"]
    ref_spec = [
        ("MMLU (EN, 1,425 Qs)",             "mmlu",                                       "acc,none"),
        ("ARC-Challenge (EN, 1,172 Qs)",    "arc_challenge",                              "acc_norm,none"),
        ("INCLUDE-44 Arabic (AR, 552 Qs)",  "include_base_44_arabic",                     "acc,none"),
        ("Arabic ARC-C (AR, 1,160 Qs)",     "arabic_mt_arc_challenge",                    "acc_norm,none"),
        ("Arabic-MMLU (AR, 1,425 Qs)",      "arabic_leaderboard_arabic_mmlu",             "acc,none"),
        ("AlGhafa MSA (AR, 895 Qs)",        "arabic_leaderboard_alghafa_meta_ar_msa",     "acc_norm,none"),
        ("AlGhafa Dialects (AR, 5,395 Qs)", "arabic_leaderboard_alghafa_meta_ar_dialects","acc_norm,none"),
    ]
    y3 = np.arange(len(ref_spec))
    o3 = [round(ro[t][k] * 100.0, 2) for _, t, k in ref_spec]
    h3 = [round(rh[t][k] * 100.0, 2) for _, t, k in ref_spec]
    ax3.barh(y3 - bw / 2, o3, height=bw, color="#64748b", label="Original Qwen/Qwen3.5-0.8B (FP32 ~1.7 GB, 248K vocab)", zorder=3)
    ax3.barh(y3 + bw / 2, h3, height=bw, color="#7c3aed", label="Shipped Harmony Q4RF (334 MB, 5.1× smaller, 65K AR-pinned vocab)", zorder=3)
    for yi, (o, h) in enumerate(zip(o3, h3)):
        d = h - o
        ax3.text(o + 0.6, yi - bw / 2, f"{o:.2f}%", va="center", fontsize=8.0, color="#334155")
        ax3.text(h + 0.6, yi + bw / 2, f"{h:.2f}% ({d:+.2f} pp)", va="center", fontsize=8.1, fontweight="bold", color="#0f766e" if d >= 0 else "#5b21b6")
    ax3.set_yticks(y3)
    ax3.set_yticklabels([r[0] for r in ref_spec], fontsize=8.6, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_xlim(15, 65.5)
    ax3.set_xlabel("0-Shot Accuracy (%) — Higher is Better (Fast Reflex Router / Fallback)", fontsize=9.6, fontweight="bold")
    ax3.set_title("C. Tier-0 Reflex (Qwen3.5-0.8B): Original FP32 vs Shipped 334 MB Q4RF", fontsize=11.6, fontweight="bold", pad=8)
    ax3.grid(axis="x", zorder=0)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower right", frameon=True, fontsize=8.0, facecolor="#ffffff", edgecolor="#cbd5e1")

    # ------------------------------------------------------------------
    # Panel D: Vision 27L ViT & Image Studio Ming-Image-0.2-Design vs Original BF16
    # ------------------------------------------------------------------
    vs = te2["summary"]
    ms = tf["metrics_vs_bf16"]
    d_rows = [
        ("Vision 27L ViT — Mean Cosine\n(9 real images, 1.86× smaller)",  1.0000, vs["mean_flat_cosine"], "1.0000", f"{vs['mean_flat_cosine']:.5f} (SQNR {vs['mean_sqnr_db']:.1f} dB)"),
        ("Vision 27L ViT — Min Image Cos\n(worst of 9 real images)",      1.0000, vs["min_flat_cosine"],  "1.0000", f"{vs['min_flat_cosine']:.5f} (min tok {vs['min_token_cosine']:.4f})"),
        ("Ming-0.2 Edit — SSIM vs BF16\n(1024×1024, FP8 + TE W4)",        1.0000, ms["instruction_edit_mean_ssim"], "1.0000", f"{ms['instruction_edit_mean_ssim']:.4f} (PSNR {ms['instruction_edit_mean_psnr_db']:.2f} dB)"),
        ("Ming-0.2 Portrait — SSIM\n(1024×1024, FP8 + TE W4)",            1.0000, ms["portrait_p02_ssim"], "1.0000", f"{ms['portrait_p02_ssim']:.4f} (PSNR {ms['portrait_p02_psnr_db']:.2f} dB)"),
        ("Ming-0.2 Glass Physics — SSIM\n(1024×1024, FP8 + TE W4)",       1.0000, ms["glass_physics_s02_ssim"], "1.0000", f"{ms['glass_physics_s02_ssim']:.4f} (PSNR {ms['glass_physics_s02_psnr_db']:.2f} dB)"),
        ("Ming-0.2 Face ID (ArcFace Cos)\n(Real Subject Match)",          ms["instruction_edit_arcface_cos_bf16"], ms["instruction_edit_arcface_cos_harmony_fp8_tew4"], f"{ms['instruction_edit_arcface_cos_bf16']:.4f} (BF16)", f"{ms['instruction_edit_arcface_cos_harmony_fp8_tew4']:.4f} (+0.0001 vs BF16!)"),
    ]
    y4 = np.arange(len(d_rows))
    ax4.axhline(1.5, color="#94a3b8", linestyle="-", linewidth=1.0, zorder=1)
    ax4.barh(y4 - bw / 2, [r[1] for r in d_rows], height=bw, color="#64748b", label="Original Untouched Upstream BF16 Reference", zorder=3)
    ax4.barh(y4 + bw / 2, [r[2] for r in d_rows], height=bw, color="#0284c7", label="Shipped Harmony Quantized Pack (.q4v / .q4img)", zorder=3)
    for yi, (_, o, h, ot, ht) in enumerate(d_rows):
        ax4.text(o + 0.004, yi - bw / 2, ot, va="center", fontsize=7.9, color="#334155")
        ax4.text(h + 0.004, yi + bw / 2, ht, va="center", fontsize=8.0, fontweight="bold", color="#0369a1")
    ax4.set_yticks(y4)
    ax4.set_yticklabels([r[0] for r in d_rows], fontsize=8.4, fontweight="bold")
    ax4.invert_yaxis()
    ax4.set_xlim(0.85, 1.135)
    ax4.set_xlabel("Fidelity Score — Cosine Similarity / SSIM (1.000 = Identical to Original BF16)", fontsize=9.4, fontweight="bold")
    ax4.set_title("D. Vision 27L ViT (.q4v) & Image Studio Ming-Image-0.2-Design (1024×1024)", fontsize=11.6, fontweight="bold", pad=8)
    ax4.grid(axis="x", zorder=0)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    ax4.legend(loc="lower right", frameon=True, fontsize=8.2, facecolor="#ffffff", edgecolor="#cbd5e1")

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    save_pair(fig, out_dir, "v300_04_multimodal_parity_suite")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--v7-lm-eval",
        type=Path,
        nargs="+",
        default=None,
        help="Optional Harmony V7 (FITQ 2.0) eval_qwen4_lm_eval.py JSON receipt(s) for 3-way BF16 vs V6-B vs V7 chart",
    )
    ap.add_argument(
        "--v6b-kld",
        type=Path,
        default=None,
        help="Optional Harmony V6-B KLD JSON receipt (defaults to bilingual_kl_parity_gate inside intelligence_benchmark_v300.json)",
    )
    ap.add_argument(
        "--v7-kld",
        type=Path,
        default=None,
        help="Optional Harmony V7 (FITQ 2.0) KLD JSON receipt for 3-way KLD & Top-1 chart",
    )
    ap.add_argument(
        "--v7-label",
        default="Harmony V7 (FITQ 2.0 + Q4E2)",
        help="Legend label for Harmony V7 series when generating 3-way charts",
    )
    ap.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional output path for verified 3-way comparison summary JSON",
    )
    args = ap.parse_args()

    configure_style()
    master_path = args.eval_dir / "intelligence_benchmark_v300.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    make_chart_03_llm_benchmarks(master, args.out_dir)
    make_chart_04_multimodal_suite(master, args.out_dir)

    if args.v7_lm_eval or args.v7_kld:
        import sys

        this_dir = str(Path(__file__).resolve().parent)
        if this_dir not in sys.path:
            sys.path.insert(0, this_dir)
        from generate_v7_comparison_charts import run_v7_comparison

        run_v7_comparison(
            out_dir=args.out_dir,
            v300_master=master_path,
            v7_lm_eval=args.v7_lm_eval,
            v6b_kld=args.v6b_kld,
            v7_kld=args.v7_kld,
            v7_label=args.v7_label,
            summary_json=args.summary_json,
        )


if __name__ == "__main__":
    main()

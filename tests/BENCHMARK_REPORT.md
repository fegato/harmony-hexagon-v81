# Qwen4-35B-A3B (`55.48B` w/ 0-RAM BF16 Engram) — Redmagic 11 Pro (`SM8850` / Hexagon v81) Independent Verification & Sybil CCC Benchmark Report

**Date:** 2026-12-08  
**Device Under Test:** Redmagic 11 Pro (`NX809J`, Qualcomm SM8850 / `canoe`, Hexagon v81 CDSP @ stock `2,112 MHz`, `8.00 MiB` VTCM, `12` HW threads, `8×128B` HVX, `1` HMX, Adreno 840 GPU, Oryon v3 CPU, `15.23 GiB` total LPDDR5X RAM, Android 16 / SDK 36, Kernel `6.12.38`, stock clocks — zero overclocking).  
**Serial / Connection:** `<DEVICE_SERIAL>` (USB-C preferred, Wireless ADB TLS fallback; `adb kill-server` never invoked).  
**Model Stack:** `Qwen4-35B-A3B` (`40` hybrid Gated DeltaNet + QSA sparse-attention MoE layers, `256` experts/layer top-8 + `1` shared, `10,496` routed experts, native `1,048,576`-token context, `blk.40` Dec 7 2026 MTP head) + `20.48B` BF16 `0-RAM` `O_DIRECT` Engram (`40.96 GB`) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`HVX_TILE32` `w4q8`, `275.7 MB`).  
**License:** Apache-2.0 (clean-room; zero GPL/AGPL/LGPL or CC-BY-NC calibration data in Harmony Quant v2).

---

## 1. Executive Summary & Release Sign-Off

| Deliverable / Gate | Status | Key Verified Evidence |
|---|---|---|
| **Static Hexagon v81 ASM Audit (`tests/check_asm.py`)** | **PASS** | All Stage-4/5 `.so`s verified: `0` inner-loop stack spills, `0 DT_NEEDED`, `0` `NG-ISA-11` (`vror → vadd.qf32` hazards), frame `<= 16,384 B`. Self-test `12/12`; negative test catches `6/6` buggy `#142` kernels. |
| **Live Silicon Self-Tests (`dsp_kbench`)** | **PASS** | `kernel_id=10` (`ng_isa_11_selftest`): **`rc=0, chk=0`** across **8/8** verified skeletons. `kernel_id=11` (`hmx_i8_64c_selftest`, INT8 Deep-HMX): **`rc=0, chk=6.28479`** (`< 25.0`) first-try on real SM8850 silicon! |
| **Sybil CCC Decode Winner (`arm4_dense_bw.so`)** | **ACCEPT** | `W4_max` v1 `dma40` (`pp=4 tg=16 off`, `BATT=32.0°C` flat, `2.112 GHz`): **`3.15 tok/s` write (`1.491 w/GHz`), `9.78–9.86 tok/s` zero-miss (`4.63–4.67 zm/GHz`, `214–216 M pcyc/tok`), `4.06 tok/s` read** (**`3.62×` write / `7.41×` zero-miss vs pre-Stage-4 v1**; **`cos=0.9999802`** vs FP32 ref, `5/5` exact top-5, `rollback_exact=true`). |
| **Long Prefill INT8 Deep-HMX (`arm5_deephmx64c.so`)** | **MIXED / PREFILL WIN** | `pp=128` (`151 tok`, `W4_max_v2`): **`1.7 → 4.4 tok/s` (`2.60×` faster, `89.22 → 34.26 s`)**; `pp=512` (`535 tok`): **`4.1 tok/s` (`131.61 s`)**; `K=1` decode CCC flat/slightly slower (`-2.88%` `-v` REJECT); `seq10` (`batch_k=10`) `cos=0.98734` (`< 0.999`, see §8). |
| **High-RAM Peak (`9.5 GiB`, post-`am kill-all`)** | **PASS** | `A_iq_v2` `hybrid-cpu`: **`5,681` warm experts (`54.1%` of 10,496 resident, `62.2%` hit) → `3.91 tok/s` write (`1.851 w/GHz`) / `5.57 tok/s` read (`2.637 r/GHz`)**, `Avail=1,847 MB`. `W4_max_v2` `dma40`: **`9,725.7 MB` simultaneous live DMA-BUF (`13` 40-bit slabs)**, `4,225` warm experts (`49.7%` hit), `Avail=1,188 MB`. |
| **Adreno 840v2 OpenCL (`--tier2-mode trio`)** | **PARITY PASS / CCC REJECT** | First-try JIT on `QUALCOMM Adreno(TM) 840`, `8/8` ION zero-copy slabs, `fallback=0`, **`cos=0.9999768` (`5/5` exact, `rb=0`)**. CCC vs `hybrid-cpu`: **`-23.1%` (`K=1`) / `-10.0%` (`pp=16`) — keep `hybrid-cpu` default!** |
| **End-to-End `.S` vs `--ref-c` (`pp=1 tg=2`)** | **PASS** | `arm3b_opt` **`687.2 ms`** vs `--ref-c` **`8,592.6 ms`** = **`12.50×` real E2E speedup** (`lm_head 62.3×`, `gdn 40.9×`, `qsa 33.3×`). (`Arm2_gdn`: `950 ms` = `9.04×`.) |
| **Real-Weights Parity, Rollback, 1M-ctx, Engram** | **PASS** | `W4_max_v2` vs FP32 v1 ref: `cos=0.99908`, `5/5` exact `[2614,220,328,3296,1118]`, `rb=0`, **`5/5` live `"Paris"`**. `1M-ctx (1,048,576)` lazy KV = `137.5 MiB`, `0` spill file, **bit-exact** (`max=0`) vs `32K`. Engram RAM = `0.00 MB` (`O_DIRECT`). |
| **4 Preset Prompts (content-only grading)** | **3/4 PASS, 1 TRUNC** | `needle_1780` (**PASS**, exact `COBALT-FALCON-7492` + `Entry #409` in final `content`!), `three_boxes` (**PASS**), `deltanet_engram` (**PASS**, `4/4` concepts), `c11_ring_buffer` (**truncated** at `max_tokens=1024` after 134 clean lines of strict C11 right before `push`/`pop`/`#endif`; see §6). |
| **Live `:8080` HTTP/SSE Server + Termux + UI** | **PASS** | `check-server` **`passed: true, issues: []`** (`/`, `/v1/models`, `/api/stats` 42 keys, SSE `"Hello 🚀 世界\n1, 2, 3"` w/ **`broken_utf8_chars: 0`**, `100%` MTP acc). Tandem `idle ↔ turbo` verified (`5000 ms`). `termux_launch.sh` `sh -n` OK. Live UI screenshot `1216×2688` captured & inspected. |
| **HF Release (`MidhatN/Qwen4-35B-A3B-HexagonV81`)** | **VERIFIED — HELD FOR v3** | **Harmony Quant v2 bundle (`hw_quant/out_v2/`, `hw_quant/hf_stage_v2/`): `APPROVED` technically** (`12/12` `38.9 GB` SHA-256 exact, `q4_format_verifier` PASS, `0` PII/NC leaks, verbatim Apache-2.0 `LICENSE`, live SM8850 silicon parity & `"Paris"` PASS; `A_iq_v2` honestly labeled `FAIL > 0.12`). **Public upload intentionally HELD pending Harmony Quant v3** per board directive `#204`. |

---

## 2. Exact Audited Binary & Container SHA-256 Registry

### Host Executables (ELF64 AArch64 PIE, `BIND_NOW`, `RUNPATH [/vendor/lib64]`, 4 `NEEDED`: `libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`)
| Label | Snapshot Path | Bytes | SHA-256 | Unit Tests |
|---|---|---:|---|---|
| Stage-1 frozen `q4-npu` | `tests/stage1_frozen/q4-npu` | `308,280` | `e1ef22b6a6f5834637de2de87433132968cbf2e8f9bbb715b119bc67a0acfaec` | Legacy baseline |
| Stage-4 `q4-npu` (`#164`) | `tests/stage4_c1/q4-npu` | `350,200` | `8552a24aab351ce8cdc7dbfad29180f35152c5ad3fd3f36eec87013972f28057` | `197/197 PASS` |
| Stage-4 `q4-npu` `trio` (`#199`) | `tests/stage4_trio/q4-npu` | `382,120` | `17a2cc55d725278ea2fafe517c09ec0b72b0dc7fcfd9a14314b423f5ed2818bc` | `204/204 PASS`, 0 new `DT_NEEDED` |

### Hexagon v81 DSP Skeletons (`libq4_dsp_skel.so`, `0 DT_NEEDED`, `0` inner-loop spills, `0` `NG-ISA-11`)
| Arm | Snapshot Path | Bytes | Funcs | `check_asm` | `k10` (`NG-ISA-11`) | SHA-256 |
|---|---|---:|---:|:---:|:---:|---|
| Stage-1 frozen | `tests/stage1_frozen/libq4_dsp_skel.so` | `261,752` | — | legacy | — | `ab97d40f3e68b2de203d348f59dc83027cd509879e709c929cc7b8673ad70ae1` |
| `C1` (`#160`) | `tests/stage4_c1/libq4_dsp_skel.so` | `328,632` | `223` | PASS | `rc=0 chk=0` | `6e46d3889fead22371b150d5fe195df0a7a606ff51f7b21e76294ce265c1143f` |
| `Arm1_hc` (`#169`) | `tests/stage4_c1/libq4_dsp_skel_arm1_hc.so` | `320,856` | `229` | PASS | `rc=0 chk=0` | `1bfa161f760155e18b1fa8250867a9d18cbfa2a6bb3cde737583e55ef1717781` |
| `Arm2_gdn` (`#169`) | `tests/stage4_c1/libq4_dsp_skel_arm2_gdn.so` | `325,272` | `234` | PASS | `rc=0 chk=0` | `1041f99025c43abe21183f5886398893704524bd65c2e3e6f70008a19df78eb9` |
| `Arm3_udma` (`#169`) | `tests/stage4_c1/libq4_dsp_skel_arm3_udma.so` | `325,272` | `234` | PASS | `rc=0 chk=0` | `4fe3b2f6ab92b959a28ec26f4c0b59eb6d6f8a0a9eece1ccb66db490cc474f2a` |
| `arm3b_udma4m` (`#181`) | `tests/stage4_arm3b/libq4_dsp_skel_arm3b_udma4m.so` | `325,272` | `234` | PASS* | `rc=0 chk=0` | `37c996275e0ec6ec8be0dea0a7343041230d1e8cf7218aa9872b2073b56e898f` |
| `arm3c_pool` (`#181`) | `tests/stage4_arm3b/libq4_dsp_skel_arm3c_pool.so` | `325,240` | `233` | PASS* | `rc=0 chk=0` | `ef3173a0c62f9feada2953fab5970458a2528f76b11729b65cfc1c990e284779` |
| `arm3b_opt` (`#181`) | `tests/stage4_arm3b/libq4_dsp_skel_arm3b_opt.so` | `329,432` | `235` | PASS | `rc=0 chk=0` | `866f4821b8adef0109889fb3eae57483de885a55737c47fb6c2f5c959163c415` |
| **`arm4_dense_bw` ★ (`#194`)** | `tests/stage4_arm4/libq4_dsp_skel_arm4_dense_bw.so` | `337,912` | `240` | PASS | `rc=0 chk=0` | `d9fb953b76a1b1d3487e06874dd29b6992c5cf2adc4ea8a6f8188e093bb2d706` |
| `arm5_deephmx64c` (`#197`) | `tests/stage4_arm5/libq4_dsp_skel_arm5_deephmx64c.so` | `363,288` | `254` | PASS | `rc=0 chk=0` (`k11=6.28`) | `c39937b6e62a3b164ba5e68716f062a1650bc25150b813277ebcb4dbd6e7df39` |

*\*Note:* `arm3b_udma4m` and `arm3c_pool` had `0` spills/`NG-ISA-11`/`DT_NEEDED`/frame violations; invoking without `--asm-dir` only flagged the C-only `#34016` branch check on hand-written `.S` `dot_f32_f32`/`sum_sq_f32`.

### Verified Model Containers (`0` mismatches on full host & on-device SHA-256)
| Container | Bytes | Quality (4,096-tok True-BF16 Eval, BF16 PPL `7.9848`) | SHA-256 |
|---|---:|---|---|
| **`qwen4_rm11_W4_max_v2.q4rm` ★** | `21,234,352,128` | `KLD=0.064858`, `PPL=8.0711 (+1.07%)`, `top1=89.67%`, `top5=99.51%`, `sure_flip=7/1437`, **PASS** | `ce50b6f689057e8ad6f868bf41828031628721532fe5afb1ac1bd14fbbbdff91` |
| `qwen4_rm11_A_iq_v2.q4rm` | `16,789,569,536` | `KLD=0.141002`, `PPL=8.2760 (+3.58%)`, `top1=85.67%`, `top5=98.41%`, `sure_flip=17/1437`, **FAIL** (`>0.12`) | `8b08564996f46e5e2dfb00f91d086bc96afe153ff7cb123000576c36b917495d` |
| `kv_v_center_v2.f32` (`32K` tok) | `20,480` | `cos_vs_eval=0.990472`, `max\|mu\|=2.8768` | `76eee5b9ac2356f4b1703ba06d22eeaaa2ae216bbbe282dd61c24da9c02b0146` |
| `qwen4_rm11_W4_max.q4rm` (v1) | `21,142,601,728` | `KLD=0.06774`, `PPL=8.1490 (+2.04%)`, `top1=90.48%`, `top5=99.41%`, **PASS** | `aee4c8df...` (full hash verified `14/14` v1) |
| `qwen4_rm11_A_iq.q4rm` (v1) | `16,613,146,624` | `KLD=0.15994`, `PPL=8.5254`, **FAIL** (`>0.12`) | `507a7fd9...` |
| `qwen4_rm11_B_safe.q4rm` (v1) | `13,661,798,400` | `KLD=0.29768`, **FAIL** (`>0.12`, offline only) | `5cf64c5f...` |
| `dflash2_hvx_w4q8.q4d` | `~275.7 MB` | `W4_max_v2` real-tap `AL(GT)=1.714 / AL(gr)=2.000` (`100%`) | `426ebd610288608533b07dbcfa9aa88aae88de690a2c749ae255742bb4343e47` |
| `expert_freq_40x256.q4p` | `123,136` | Warm-expert preload profile | `80dc8e1d7aab400a3baff0fe03dbc51186e05a4a51f742b17dac24a3361b5e2d` |
| `engram_bf16.q4e` / `tokenizer.q4t` / `qwen4_iq3xxs.q4rm` | `40.96 GB` / `6.07 MB` / `15.53 GB` | `132/132` BF16 chunks exact; `27/27` tok exact; `13/13` qtypes `0` bit diffs | Verified offline (`tests/test_pack_and_tok.py`) |

---

## 3. Stock-Clock Frequency & Thermal-Normalized Sybil CCC Ladder (`W4_max` v1 `dma40`, `pp=4 tg=16 off`)

All runs at **stock Hexagon v81 clock `2.112 GHz`** (`--ram-budget-mb 7168`, `dma_buf=7,142.2 MiB` [`T1=3,494.2 + T2=3,648.0`], `VmRSS=46–53 MB`, `unified=7,188–7,195 MiB`, `engram_ram=0.00 MB`, warm `--expert-profile`, `kv=k8v4`). Normalization: `tok/s/GHz = tok_s / 2.112`, `M pcyc/tok (zm) = 2112.0 / zero_miss_tok_s`. Sybil gate: `margin = max(aa_floor=1.1%, 2.0%) = 2.0%`, drift void `> 3.0%`, thermal void `|ΔT_batt| > 4.0°C`, secondary regress `> 3.0%`.

| CCC Bracket (Log) | Arm (`.so` prefix) | Mode | `T_batt` (`°C`, `ΔT`) | `nsphvx` (`°C`) | `read` | `write` (`w/GHz`) | `zm` (`zm/GHz`) | `M pcyc/tok` (zm) | Drift (`w/zm`) | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Pre-Stage-4 v1 (`_bench_short.log`) | Stage-1 (`ab97d40f`) | unp | `29–33` | — | `1.07` | `0.87` (`0.412`) | `1.33` (`0.630`) | `1,588.0` | — | Historical baseline |
| **Bracket 1** (`_s4_ccc_all4.log`) | `C1 / C2` (`6e46d388`) | unp | `33–34` (`1.0`) | `44.2` | `2.00/2.01` | `1.74/1.74` (`0.824`) | `2.77/2.76` (`1.309`) | `763.8` | `0.00% / 0.36%` | Control |
| ″ | `Arm1_hc` (`1bfa161f`) | unp | `33.0` (`0.0`) | — | **`2.41`** | **`1.98` (`0.938`, +13.8%)** | **`3.48` (`1.648`, +25.9%)** | `606.9` | — | **ACCEPT** |
| ″ | `Arm2_gdn` (`1041f990`) | unp | `33.0` (`0.0`) | — | **`2.62`** | **`2.19` (`1.037`, +25.9%)** | **`4.08` (`1.932`, +47.6%)** | `517.6` | — | **ACCEPT** (`+10.6%` vs Arm1) |
| ″ | `Arm3_udma` (`4fe3b2f6`) | unp | `33.0` (`0.0`) | — | `2.47` (**-5.7%**) | `2.19` (`1.037`, +0.0%) | `4.14` (`1.960`, +1.5%) | `510.1` | — | **REJECT vs Arm2** (`read -5.7%`) |
| **Bracket 2** (`_s4_step3a.log`, eq `7142 MB`) | `Arm2 C1/C2` (`1041f990`) | unp | `31.0` (`0.0`) | `42.6–43.8` | `2.62/2.62` | `2.03/2.04` (`0.964`) | `4.42/4.46` (`2.102`) | `475.7` | `0.49% / 0.91%` | Control |
| ″ | `arm3b_udma4m` (`37c99627`) | unp | `31.0` (`0.0`) | `43.0` | `2.62` | `2.04` (`0.966`, +0.25%) | **`4.58` (`2.169`, +3.15%)** | `461.1` | — | **ACCEPT (zm)**; fixes `NG-PERF-UDMA-SMALL` |
| ″ | `arm3c_pool` (`ef3173a0`) | unp | `31.0` (`0.0`) | `43.8` | `2.60` | `2.02` (`0.956`, -0.74%) | `4.60` (`2.178`, +3.60%) | `459.1` | — | Flat vs `udma4m` |
| ″ | `arm3b_opt` (`866f4821`) | unp | `31.0` (`0.0`) | `43.4` | **`2.68`** | **`2.63` (`1.245`, +29.2%)** | **`9.04` (`4.280`, +103.6%)** | **`233.6`** | — | **ACCEPT** |
| **Bracket 2b** (`_s4_ccc_arm3b.log`, `-v`) | `Arm2 C1/C2` (`1041f990`) | `-v` | `31–33` (`2.0`) | `44.6–46.9` | `2.62/2.60` | `2.00/1.99` (`0.945`) | `4.47/4.50` (`2.124`) | `470.9` | `0.50% / 0.67%` | Control (`c1_unp` VOID: `6182 MB`) |
| ″ | `arm3b_opt` (`866f4821`) | `-v` | `32.0` (`0.0`) | `48.0` | `2.68` | **`3.02` (`1.430`, +51.4%)** | **`8.39` (`3.973`, +87.1%)** | `251.7` | — | **ACCEPT** (`lm_head 4.79×`) |
| **Bracket 3** (`_s4_arm4_and_v2.log`) | `arm3b_opt C1/C2` (`866f4821`) | unp | `32.0` (`0.0`) | `36.5→44.6` | `2.72/2.72` | `2.99/3.03` (`1.425`) | `8.21/8.20` (`3.885`) | `257.4` | `1.34% / 0.12%` | Control |
| ″ | **`arm4_dense_bw` ★ (`d9fb953b`)** | **unp** | **`32.0` (`0.0`)** | `36.9→44.2` | **`4.05`** | **`3.15` (`1.491`, +4.65%)** | **`9.78` (`4.631`, +19.20%)** | **`215.9`** | — | **ACCEPT ★ (Decode Winner)** |
| ″ | `arm3b_opt C1/C2` (`866f4821`) | `-v` | `32.0` (`0.0`) | `36.9→44.6` | `2.72/2.72` | `2.97/2.99` (`1.411`) | `8.30/8.28` (`3.925`) | `254.8` | `0.67% / 0.24%` | Control |
| ″ | **`arm4_dense_bw` ★ (`d9fb953b`)** | **`-v`** | **`32.0` (`0.0`)** | `37.3→44.2` | **`4.06`** | **`3.14` (`1.487`, +5.37%)** | **`9.86` (`4.669`, +18.94%)** | **`214.2`** | — | **ACCEPT ★** (`read +49.3%`) |
| **Bracket 4** (`_s4_arm5_and_trio.log`) | `arm4 C1/C2` (`d9fb953b`) | unp | `32–33` (`1.0`) | `36.9→45.3` | `4.06/4.05` | `3.06/3.16` (`1.473`) | `9.35/9.75` (`4.522`) | `221.2` | `3.27% / 4.28%` | VOID (`>3%` drift) |
| ″ | `arm5_deephmx64c` (`c39937b6`) | unp | `32→33` (`1.0`) | `37.3→44.9` | `4.09` | `3.16` (`1.496`, +1.61%) | `9.43` (`4.465`, -1.26%) | `224.0` | — | VOID (unp) |
| ″ | `arm4 C1/C2` (`d9fb953b`) | `-v` | `32–33` (`1.0`) | `37.6→45.7` | `3.95/4.06` | `3.10/3.14` (`1.477`) | `9.63/9.72` (`4.581`) | `218.3` | `1.29% / 0.94%` | Control |
| ″ | `arm5_deephmx64c` (`c39937b6`) | `-v` | `33.0` (`0.0`) | `38.0→44.6` | **`4.24`** | `3.03` (`1.435`, -2.88%) | `9.42` (`4.460`, -2.64%) | `224.2` | — | **REJECT on `K=1` decode** *(wins `pp>=128` **`2.60×`**!)* |

### `-v dsp_prof` Per-Stage Breakdown (`16` decode cmds, `W4_max` v1 `dma40`, `clk=2,112 MHz`, ms)
| Stage | `C1` | `Arm1_hc` | `Arm2_gdn` | `Arm3_udma` | `arm3b_udma4m` | `arm3b_opt` | `arm4_dense_bw` | `arm5_deephmx64c` | Cumulative Gain (`C1 → best`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hc` | `2,167.8` | `1,189.9` | `1,168.2` | `1,413.5` | `1,167.8` | **`999.9`** | `1,218.5` *(reg)* | `1,184.1` | `2.17×` |
| `gdn` | `2,495.7` | `2,485.8` | `1,639.0` | `1,616.3` | `1,625.6` | `748.2` | **`488.7`** | `520.6` | **`5.11×`** |
| `qsa` | `525.2` | `498.4` | `493.6` | `482.3` | `488.6` | `256.1` | **`179.6`** | `196.9` | **`2.92×`** |
| `shared` | `334.5` | `293.7` | `293.5` | `437.4` | `297.3` | **`223.4`** | `330.6` *(reg)* | `274.8` | `1.50×` |
| `lm_head` | `695.5` | `679.0` | `682.4` | `636.1` | `617.7` | **`142.5`** | `146.9` | `151.8` | **`4.88×`** (`58.9 GB/s`!) |
| `moe_hit` | `272.1` | `299.5` | `236.2` | `229.1` | `237.0` | `228.9` | **`130.4`** | `137.1` | **`2.09×`** |
| `moe_miss` | `3,822.8` | `3,458.2` | `3,607.8` | `3,489.9` | `3,504.3` | `3,503.8` | **`2,384.4`** | `2,411.4` | `1.60×` |
| `total` | `10,770.5` | `9,518.2` | `9,482.3` | `8,816.3` | `8,709.2` | `6,768.3` | **`6,044.7`** | `6,185.9` | **`1.78×`** (`3.0×` excl. miss) |

*Note:* `scalar_fallbacks=0` and `tile32_scalar_fallbacks=0` on every Stage-4/5 run (down from `10,240` prior to `#160`). `K=3` MTP verify (`tg32_mtp2_sl`) improved from `arm3b_opt` `lm_head=1,918.5 / gdn=4,445.0 ms` → `arm4` **`lm_head=386.7 (4.96×) / gdn=1,221.5 ms (3.64×)`**.

---

## 4. End-to-End Benchmarks: Prefill, 5-Pack Matrix, High-RAM, Real-Prompt Decode & Ablations

### 4.1 Long-Context Prefill Scaling (`W4_max_v2` `dma40`, `7.0 GiB`, `engram_ram=0`)
| Target Prompt | Actual Tokens | Skeleton | Chunk / Slice | Wall Read Time | `read tok/s` (`r/GHz`) | `write tok/s` (`zm`) | `UFS` (MB) | `T_batt` / `CDSP` | Coherent / Verified |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `pp=4` (`--bench`) | `4` | `arm4` / `arm5` | `32 / auto` | `0.98 / 0.94 s` | `4.07 / 4.24` (`2.01`) | `3.37 / 3.48` (`9.55/7.21*`) | `10,096` | `33°C / 46.5°C` | Yes |
| `prefill_128.txt` | `151` | `Arm2_gdn` (`v1`) | `32 / auto` | `99.44 s` | `1.5` (`0.71`) | `2.1` (`32 tok`) | `27,436` | `36°C / 49.6°C` | Yes (summary) |
| `prefill_128.txt` | `151` | `arm4_dense_bw` | `32 / auto` | `89.22 s` | `1.7` (`0.80`) | `3.1` (`32 tok`) | `28,093` | `34→35°C / 48.8°C` | Yes (summary) |
| **`prefill_128.txt`** | `151` | **`arm5_deephmx64c`** | `32 / auto` | **`34.26 s`** | **`4.4` (`2.08`, `2.60×`!)** | **`3.2` (`6.2*`)** | `27,580` | `33°C / 47.6°C` | Yes (fluent summary) |
| **`prefill_512.txt`** | `535` | **`arm5_deephmx64c`** | `32 / auto` | **`131.61 s`** | **`4.1` (`1.94`)** | `2.6` (`5.6*`, `16 tok`) | `61,906` | `33°C / 46.1°C` | Yes (fluent summary) |
| **`prefill_1780_needle.txt`** | `1,803` | **`arm5_deephmx64c`** | **`8 / 2`** | **`876.56 s`** | **`2.1` (`0.99`)** | `2.1` (`3.2*`, `46 tok`) | `353,601` | `33→41°C / 53.8°C` | **EXACT `COBALT-FALCON-7492` (`Entry #409`)!** |
| `prefill_4096.txt` | `~4,120` | — | — | *Skipped (time budget)* | *Est. ~16–32 min at 2.1–4.1 t/s* | — | — | — | Deferred pending `arm6` HMX/dedup |

*\*`zero_miss_tok_s` computed with `#199` decode-only fix (earlier `#164` host subtracted full-turn `moe_miss` including prefill from decode `gen_s`, which caused inflated `22.8`/`82.5` readouts on short-decode real prompts; see §8).*  
*(Note: Initial `prefill_1780_needle` attempt at `chunk=32` aborted at `94.47 s` with `rc=-13` `moe_wait=901.1 ms` while screen-locked on battery; that run's spurious `19.1 tok/s` banner is excluded per Sybil rules.)*

### 4.2 5-Pack Live Head-to-Head (`arm4_dense_bw`, `pp=4 tg=16 off`, `7.0 GiB`, `BATT=33–34°C`, `2.112 GHz`)
| Pack | Mode | `read` | `write` (`w/GHz`) | `zm` | `hit%` | `VmRSS` | `DMA-BUF` (`T1+T2`) | Unified RAM | `MemAvail` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W4_max_v2`** | `dma40` | `4.07` | **`3.37`** (`1.596`) | `9.55` | `35.9%` | `46 MB` | `7,165.7 MB` | `7,212 MB` | `1,559 MB` |
| `W4_max_v2` | `hybrid-cpu` | `4.28` | `3.26` (`1.544`) | **`10.23`** | `36.0%` | `1,774 MB` | `3,453.7 MB` | `5,226 MB` | `2,399 MB` |
| `W4_max` v1 | `dma40` | `4.07` | `3.17` (`1.501`) | `9.75` | `30.2%` | `48 MB` | `7,142.2 MB` | `7,189 MB` | `2,799 MB` |
| `W4_max` v1 | `hybrid-cpu` | **`4.55`** | `3.60` (`1.705`) | `9.73` | `45.5%` | `3,673 MB` | `3,494.2 MB` | `7,164 MB` | `2,558 MB` |
| `A_iq_v2` | `dma40` | `3.42` | `3.09` (`1.463`) | `5.82` | `44.0%` | `43 MB` | `7,144.5 MB` | `7,187 MB` | `2,441 MB` |
| `A_iq_v2` | `hybrid-cpu` | `4.42` | `3.43` (`1.624`) | `6.93` | `44.0%` | `3,674 MB` | `3,496.5 MB` | `7,168 MB` | `2,763 MB` |
| `A_iq` v1 | `dma40` | `3.43` | `3.13` (`1.482`) | `6.01` | `41.6%` | `46 MB` | `7,115.0 MB` | `7,158 MB` | `2,716 MB` |
| `A_iq` v1 | `hybrid-cpu` | `4.30` | **`3.82`** (`1.809`) | `7.69` | `53.9%` | `3,575 MB` | `3,467.0 MB` | `7,040 MB` | `2,864 MB` |
| `IQ3_XXS` | `dma40` | `0.76` | `0.55` (`0.260`) | `0.72` | `48.2%` | `40 MB` | `7,156.2 MB` | `7,196 MB` | `2,477 MB` |
| `IQ3_XXS` | `hybrid-cpu` | `1.00` | `0.66` (`0.313`) | `0.91` | `48.5%` | `3,377 MB` | `3,508.2 MB` | `6,885 MB` | `3,099 MB` |

*Harmony `W4_max_v2` is **`6.13×` write / `13.3×` zero-miss faster than legacy `IQ3_XXS`** on `dma40`!*

### 4.3 Stock vs `[T2]` Reversible `am kill-all` High-RAM Scaling (`arm5`, `#199` `q4-npu`, `pp=4 tg=16 off`)
*Honest baseline disclosure:* Stock `MemAvailable` was `7.18–9.37 GiB` idle (`5.02 GiB` immediately after the 1,024-tok preset). Reversible `am kill-all` raised `MemAvailable` from **`5.02 → 10.88–11.30 GiB`** (no root, no reboot).

| Pack / Mode | Budget (`MiB`) | Warm Experts Preloaded | `hit%` | `moe_miss` (ms) | `read` (`r/GHz`) | `write` (`w/GHz`) | `zm*` | Unified RAM (`DMA-BUF`) | `MemAvail` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W4_max_v2` `dma40` | `7,168` | `2,632` (`25.1%`) | `35.94%` | `2,373` | `4.24` (`2.01`) | `3.48` (`1.65`) | `7.21` | `7,212` (`7,166`) MB | `3,573 MB` |
| `W4_max_v2` `dma40` | `auto` (`8,551`) | `3,468` (`33.0%`) | `43.29%` | `2,398` | `4.34` (`2.05`) | `3.44` (`1.63`) | `7.05` | `8,556` (`8,510`) MB | `2,048 MB` |
| `W4_max_v2` `dma40` | **`9,728`** (`13` 40b slabs) | **`4,225` (`40.3%`)** | **`49.69%`** | `2,368` | `4.32` (`2.05`) | `3.48` (`1.65`) | `6.89` | **`9,771` (`9,726`) MB** | `1,188 MB` |
| `A_iq_v2` `hybrid-cpu` | `7,168` | `3,674` (`35.0%`) | `45.11%` | `2,108` | `4.65` (`2.20`) | `3.38` (`1.60`) | `5.95` | `7,167` (`3,497`) MB | `3,814 MB` |
| **`A_iq_v2` `hybrid-cpu`** | **`9,728`** | **`5,681` (`54.1%`)** | **`62.15%`** | **`1,448` (`-31.3%`)** | **`5.57` (`2.64`)** | **`3.91` (`1.85`)** | `6.66` | `9,631` (`3,497`) MB | `1,847 MB` |

### 4.4 Real-Prompt Decode: Favorable & Unfavorable Regimes (`--think off --greedy`, `dma40`, `engram_ram=0`)
**On `arm4_dense_bw` + `W4_max_v2` (`_s4_arm4_and_v2.log`, `_s4_step5.log`):**
| Prompt (Domain, `pp` tok) | Spec Mode (`--draft-n`, `--shortlist`) | `tg` | `write tok/s` | `acc%` | `AL` | `hit%` | `UFS` (GB) | Bytes (Exact Greedy) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `fav_code_spsc` (Coding, `72`) | `off` | `48` | `3.1` (`15.48 s`) | — | `1.00` | `31.9%` | `28.4` | `159 B` |
| `fav_code_spsc` (Coding, `72`) | **`mtp K=1 --shortlist`** | `48` | **`3.3` (`14.34 s`, +6.5%)** | **`96%`** | **`1.92`** | **`58.1%`** | **`18.0` (`-36.6%`)** | **`159 B` (exact)** |
| `fav_code_spsc` (Coding, `72`) | `mtp K=2 --shortlist` | `48` | `3.2` (`15.13 s`) | `85%` | `2.53` | `55.6%` | `18.5` | **`159 B` (exact)** |
| `fav_code_spsc` (Coding, `72`) | `auto --shortlist` (`→ mtp`) | `48` | `3.2` (`14.83 s`) | `92%` | `2.00` | `57.9%` | `18.1` | **`159 B` (exact)** |
| `fav_code_spsc` (Coding, `72`) | `dflash2 K=4 --shortlist` | `32` | `2.1` (`15.54 s`) | **`67%`** | **`3.20`** | `30.5%` | `21.3` | `108 B` |
| `unfav_cold_multidomain` (`102`) | `off` | `48` | `2.9` (`16.80 s`) | — | `1.00` | `32.2%` | `31.9` | `251 B` |
| `unfav_cold_multidomain` (`102`) | `mtp K=1 --shortlist` | `48` | **`2.9` (`16.51 s`)** | `77%` | `1.71` | `60.2%` | **`19.9` (`-37.5%`)** | `236 B` |

**Full 4-Prompt Sweep on `Arm2_gdn` + `W4_max` v1 (`_s4_suite1.log`, `401` thermal rows, `BATT 31–37°C`):**
- `fav_code_spsc` (`72` tok): `off` `2.0` · `mtp K=1 sl` `2.0` (`94%, AL=1.88`) · `mtp K=2 sl` `1.8` (`76%, AL=2.46`) · `mtp K=2 no-sl` `1.9` (`86%, AL=2.46`, `mtp` `2.50 s` vs `3.19 s`/64tok; `#175` `pp4 tg32` proved `--shortlist` cut `mtp` kernel **`2,354.6 → 1,345.0 ms [-42.9%]`** at identical `25.64%` acc!) · `mtp K=3 sl` `1.7` (`70%, AL=2.91`) · `df2 K=4 sl` `1.2` (`53%, AL=2.82`) · `df2 K=7 sl` `1.0` (`37%, AL=2.91`) · `auto sl` `2.0` (`94%, AL=1.88`).
- `fav_math_deriv` (`69` tok): `off` `2.0` (`179 B`) · `mtp K=2 sl` `1.9` (`85%, AL=2.56, UFS 34.4→17.9 GB [-48%], 179 B exact`).
- `unfav_mtbench_humanities` (`69` tok): `off` `2.0` · `mtp K=2 sl` `1.4` (`46%, AL=1.88, UFS 26.3→17.3 GB`).
- `unfav_cold_multidomain` (`102` tok): `off` `1.9` · `mtp K=2 sl` `1.6` (`60%, AL=2.13, UFS 37.5→22.1 GB`) · `df2 K=4 sl` `1.0` (`39%, AL=2.29`).

### 4.5 Interleaved ABBA Ablations (`_s4_suite1.log`, `_s4_step3a.log`, `_s4_arm5_and_trio.log`)
- **Adreno 840v2 OpenCL `--tier2-mode trio` CCC (`#199` `17a2cc55`, `W4_max_v2`, `BATT=34.0°C` flat):**
  - `K=1` (`pp=4 tg=16`): `hybrid-cpu` **`3.44 / 3.40 w`** (`4.79/4.59 r`, drift `1.18%`, NEON `4.3 GB/s`) vs `trio --gpu-t2-share 35` **`2.63 w` (`-23.1%` REJECT)** (`GPU 1.4 GB/s + NEON 2.5 GB/s`, `462` calls) vs `trio --gpu-t2-share 50` **`2.62 w` (`-23.4%` REJECT)** (`GPU 2.1 GB/s + NEON 1.7 GB/s`, `465` calls).
  - `pp=16 tg=8`: `hybrid-cpu` **`3.98 / 4.00 r`** (drift `0.50%`) vs `trio50` **`3.59 r` (`-10.0%` REJECT)** (`GPU 1.4 GB/s + NEON 1.2 GB/s`, `280` calls). Keep `hybrid-cpu` default!
- **`--tier2-mode` ABBA (`Arm2_gdn`, `W4_max` v1, `pp=4 tg=16`, `BATT 31–32°C`):** `dma40` `2.20/2.20 w (2.66/2.63 r)` · `hybrid-cpu` **`2.28/2.33 w (3.08/3.07 r)`** · `copy` `2.15 w (2.54 r, 57.9% hit)`.
- **`--no-dmabuf-sync` ABBA (`Arm2_gdn`, `dma40`, `BATT=32.0°C`):** `sync=on` `2.20/2.19 w (7.28/7.31 s)` vs `sync=off` `2.20/2.20 w (7.28/7.28 s)` — `< 0.2%` difference; keep safe default `dmabuf_sync=on`.
- **End-to-end `.S` vs `--ref-c` (`W4_max` v1 `dma40`, `pp=1 tg=2 --layer-slice 1`):** `--ref-c` `8,592.6 ms` (`0.46 w`) vs `Arm2_gdn` `951.6 / 949.0 ms` (**`9.04×`**) vs `arm3b_opt` **`687.2 ms`** (**`12.50×`**, `lm_head 1,096→17.6 ms [62.3×]`, `gdn 2,362→57.7 ms [40.9×]`, `qsa 616→18.5 ms [33.3×]`).
- **Low-level Silicon Probes (`dsp_kbench` scalar-C VTCM ref — NOT end-to-end `tok/s`!):** `dot_i8_i8` `988×` (`212.5 pcyc`), `dot_u8_i8` `1,003×` (`208.4`), `dot_f32_f32` `398–413×` (`510.7–530.4`), `sum_sq_f32` `267–284×` (`383.0–406.4`), `xnor_popcnt_w1` `192×` (`138.4`), `fwht64_f32` `236×` (`4,114.9`), `stream_read_nt (8KB)` `71.2 GB/s` 1T. *(Note: `dot_f16_f16`/`dot_bf16_bf16` print `chk=-nan` in `dsp_kbench` due to raw FP32 pattern bytes containing FP16 NaN bitfields; `kernel_id=10` exhaustively validates `63,488/63,488` finite FP16 values with `rc=0 chk=0`.)*
- **`dma40_qos_probe` (`tests/results/dma40_qos_probe_live.log`):** `15×512 MiB = 7.5 GiB` simultaneous 40-bit VA (`62.46 GB/s` `srcbypass=1 dmlink-chain` sustained; `71.42 GB/s` 32b Type-9), `RPC_POLL_QOS(1000 µs)` `p50=56.0 µs` (`-40%` vs `93.7 µs`), `10000 µs → rc=0xe` (`NG-HW-16`).

---

## 5. Real-Weights Numerical Parity & Determinism (`vocab=248,320`, `0` NaNs)

| Comparison | Tokens | Cosine Sim | Max Abs Diff | Top-5 Match | Rollback Exact | `nop_perturb` |
|---|---|---:|---:|:---:|:---:|:---:|
| `C1` vs `REF_v1` (FP32) | `760` | `0.9999763183` | `0.124998` | `5/5` exact `[2614,220,328,3296,1118]` | `true (0)` | `bit_exact` |
| `--ref-c` (`dma40`) vs `REF_v1` | `760` | `1.0000000000` | `8.11e-06` | `5/5` exact | `true (0)` | — |
| `Arm1_hc` vs `REF_v1` | `760` | `0.9999842615` | `0.074839` | `5/5` exact | `true (0)` | — |
| `Arm2_gdn` vs `REF_v1` | `760` | `0.9999147788` | `0.203603` | `5/5` exact | `true (0)` | `bit_exact` |
| `Arm3 / u4m / pool` vs `Arm2` | `760` | **`1.0000000000`** | **`0.000000`** | `5/5` exact | `true (0)` | `bit_exact` |
| `arm3b_opt` vs `REF_v1` | `760` | `0.9999065333` | `0.236124` | `5/5` exact | `true (0)` | `bit_exact` |
| **`arm4_dense_bw` vs `REF_v1`** | `760` | **`0.9999802062`** | **`0.106621`** | **`5/5` exact** | **`true (0)`** | **`bit_exact`** |
| `arm4` `--shortlist` target vs `arm4` | `760` | **`1.0000000000`** | **`0.000000`** | `5/5` exact | `true (0)` | — |
| `arm4` `seq4` vs `Arm2` `seq4` | `760,2614,220,328` | `0.9995275348` | `0.292038` | `5/5` exact `[760,4199,3710,32,4993]` | `true (0)` | — |
| `arm5` `tok1` & `seq4` vs `arm4` | `1` & `4` | **`1.0000000000`** | **`0.000000`** | `5/5` exact | `true (0)` | `bit_exact` |
| `arm5` `seq10` vs `arm4` `seq10` | `10` (`batch_k>=8`) | **`0.9873415333`** | `2.188743` | `4/5` (`top1=11` exact) | `true (0)` | — |
| `trio` (Adreno 840) vs `REF_v1` | `760` | **`0.9999768043`** | `0.194880` | **`5/5` exact** | **`true (0)`** | — |
| `hybrid-cpu` (`#199`) vs `REF_v1` | `760` | `0.9999726351` | `0.097155` | `5/5` exact | **`false (0.195)`*** | — |
| **`W4_max_v2` vs `REF_v1`** | `760` | **`0.9990817551`** | `0.867229` | **`5/5` exact `[2614,220,328,3296,1118]`** | **`true (0)`** | — |
| `A_iq_v2` vs `W4_max_v2` | `760` | `0.9951954031` | `1.526041` | `5/5` set (`[220,2614,...]`) | `true (0)` | — |
| `1M-ctx (1,048,576)` vs `32K` | `760` | **`1.0000000000`** | **`0.000000`** | `5/5` exact (`kv=137.5 MiB`) | `true (0)` | — |

*\*`#199` `hybrid-cpu` rollback bug root-caused & reported in `#203`; already fixed offline in `#208` `host-runtime` (`8eb2e8fe...`, awaiting v3 live run).*

**Live `"Paris"` E2E Smoke (`rm_scale_audit: nan=0 inf=0 ovf=0 subnorm=0 zero=0`):**
- `W4_max_v2` (`arm4`): **`5/5` PASS** — `off`, `mtp --shortlist`, `dflash2 --shortlist`, `auto --shortlist` (`--think off` → `Paris`), `mtp --shortlist --think low` → `<think> The user asks for the capital of France, one word only. </think> Paris` (`3.3 w, 90% acc, AL=2.29`).
- `A_iq_v2` (`arm4`): **`2/2` PASS** — `off`, `mtp --shortlist` → `Paris`. `W4_max` v1 (`C1`/`arm3b_opt`): **`7/7` PASS**.

---

## 6. Four Preset Prompts Grading (`tests/verify_presets_and_server.py`, `ccc_gate.py`)

| # | Preset ID | Model / Skel | `degenerate` | Grading Verdict | Details / Output Artifact |
|---:|---|---|---:|:---:|---|
| 1 | **`needle_1780`** | `W4_max_v2` / `arm5` | `false` | **PASS (`RC=0`)** | Exact **`COBALT-FALCON-7492`** + `Entry #409` in final **`content` only** (`in_content=true, in_think_only=false`). (`tests/results/final_retry/preset_needle_1780.txt`) |
| 2 | `c11_ring_buffer` | `W4_max_v2` / `arm4` | `false` | **TRUNC (`RC=1`)** | `134` lines (`4,016 B`) of strict C11 (`<stdatomic.h>`, `atomic_init`, `_Alignas(64)`, power-of-2 rounding); hit `--max-tokens 1024` right after `spsc_ring_destroy()` due to verbose doc comments. NDK r29 `-std=c11 -Wall -Wextra -O2 -c`: **0 syntax/type errors**, only `error: unterminated conditional directive #ifndef SPSC_RING_H`. (`tests/results/step5/preset_c11_ring_buffer_v2.txt`; earlier `512`-tok `arm3b_opt` run in `step3a/` truncated at line 48 `_Alignas(6`.) |
| 3 | **`three_boxes`** | `W4_max` v1 / `arm3b_opt` | `false` | **PASS (`RC=0`)** | `picks_both=True, apple=True, orange=True, logic=True` (`--thinking-budget 96` closed `</think>` cleanly). (`tests/results/step3a/preset_three_boxes.txt`) |
| 4 | **`deltanet_engram`** | `W4_max` v1 / `arm3b_opt` | `false` | **PASS (`RC=0`)** | `concepts=4/4` (`deltanet`, `state`, `sparse_attn`, `engram`), `224` words, `uniq=0.714`. (`tests/results/step3a/preset_deltanet_engram.txt`) |

---

## 7. Live HTTP/SSE Server, Termux Compatibility, Unified Memory & Thermal Accounting

- **Server Verification (`http://127.0.0.1:8080`, `tests/results/server_check.json`, `RC=0`, `passed: true, issues: []`):**
  - `GET /`: `200`, `text/html; charset=utf-8`, `44,901 B`.
  - `GET /v1/models`: `200`, OK. *(Minor polish: `/v1/models` `id` and UI hero subtitle hardcode `iq3xxs` instead of dynamic `quant_profile`.)*
  - `GET /api/stats`: `200`, `42` keys. Verified live Tandem DCVS transition: `"power_mode": "turbo"` (startup) → `"idle"` (after `--idle-power-ms 5000`) → `"turbo"` (post-SSE). Post-SSE: `read_tok_s=3.79`, `write_tok_s=3.01`, `zero_miss_tok_s=5.95`, `spec_accept_pct=100.0% (7/7)`, `spec_al=1.875`, `engram_ram_mb=0.00`, `engram_o_direct=true`, `vm_rss_mb=45.6`, `dma_buf_mb=7,165.7 (T1=3,453.7, T2=3,712.0)`, `mem_avail_mb=2,809.3`. *(Minor polish: pre-first-request `/api/stats` shows `dma_buf_mb=0.0` & `engram_o_direct=false` while `rpcmem_mb=7,165.7`.)*
  - `POST /v1/chat/completions` (SSE streaming): `200`, `14` chunks, `got_done=true`, **`broken_utf8_chars=0`**, `degenerate=false`, `timing_flag="OK"` (`16.514 s`), exact output `"Hello 🚀 世界\n1, 2, 3"`.
- **Phone Screenshot:** Captured via `adb exec-out screencap -p` (`1216×2688`, `433,998 B`, `check-png` `ok: true`, visually inspected; archived at `tests/results/redmagic11_live_ui.png` + conversation artifact directory). Minor UI note: bottom `SPEC` pill clips `DFlash` (`DFla:`) slightly at `1216 px` width.
- **Termux Compatibility:** `termux_launch.sh` passed `sh -n` syntax validation (`TERMUX_SH_SYNTAX=OK`); Termux APK not installed on test unit (documented `/sdcard/Android/data/com.termux/files/qwen4` path note).
- **Full-System Resource & Thermal Curve:**
  - `O_DIRECT` Engram RAM: **`0.00 MB`** verified (`engram_o_direct=true`); OS `Cached` fluctuations (`-257 MB` to `+468 MB`) track Android background reclaim/buffers, never `40.96 GB` Engram mapping.
  - Sustained `suite1` thermal log (`tests/results/suite1/thermal_curve_1.csv`, `401` samples @ 10 s): `T_batt 31.0 → 37.0°C`, peak `nsphvx-0 = 54.6°C`.
  - Sustained `1,780`-tok needle (`922 s`, `353.6 GB` UFS read on battery): `T_batt 33.0 → 41.0°C`, CDSP `53.8°C`, `0` clock drops (`clk=2,112 MHz`), `0` watchdogs.
  - **Device Hygiene:** All temporary logs, scripts, and golden dumps removed from device; `0` lingering `q4-npu`/`q4_recv` processes; `0` active `adb forward` tunnels; active `libq4_dsp_skel.so` left on verified decode winner `arm4_dense_bw.so` (`d9fb953b`).

---

## 8. Empirical SM8850 Errata & Bugs Caught During Verification

1. **`NG-ISA-10` (fixed `#76`/`#78`):** `FASTRPC_MAP_FD` WB-cached in Hexagon non-snooped L1D/L2.
2. **`NG-ODIR-DMABUF` (fixed `#94`):** Android 16 kernel 6.12 `rpcmem_alloc2` `VM_PFNMAP` causes `O_DIRECT` `EFAULT (14)`.
3. **`NG-FASTRPC-10S-WDOG` (fixed `#121`–`#144`):** Exact `10.00 s` `0x8000040d` CDSP watchdog (solved by `Q4_STEP_FLAG_LAYER_RANGE`).
4. **`NG-HW-16` (`#129`):** `RPC_POLL_QOS(10000 µs)` rejected (`rc=0xe`); hard-capped at `5000 µs` (`1000 µs` cuts RTT `93.7 → 56.0 µs`).
5. **`NG-ISA-11` & `NG-ISA-11b` (fixed `#160`, static check `#162`):** `vror → vadd.qf32` produced `0x73000001` (`1.014e31`) on zero vectors; `vmpy(v.hf, 1.0h)` flushed FP16 subnormals (fixed w/ pure-`.sf` tree + 0-ULP integer IEEE-754 decode; `kernel_id=10` `rc=0 chk=0` on `8/8` skeletons).
6. **`NG-PERF-UDMA-SMALL` (`#175` & `#195`):** Dense uDMA thresholds of `64 KiB` (`Arm3_udma`, `read -5.7%`, `hc +16.7%`, `shared +47.8%`) and `512 KiB` (`arm4`, `hc +21.5%`, `shared +46.7%`) regress small matvecs; `4 MiB` threshold (`arm3b_udma4m` / `arm5`) eliminates regression.
7. **`NG-PERF-TRIO-RTT` (`#203`):** Synchronous per-layer OpenCL `--tier2-mode trio` (`280–465` calls, `~100.6 µs` RTT + LPDDR5X contention) slowed `hybrid-cpu` by `-23.1%` (`K=1`) / `-10.0%` (`pp=16`) despite exact parity (`cos=0.9999768`).
8. **Open items tracked for Harmony v3:**
   - **FastRPC `cwd` skel search order (`#172`):** `./libq4_dsp_skel.so` shadows `ADSP_LIBRARY_PATH`; always `cp -f ... && sync`.
   - **Silent `cpu-ref` fallback without `sleep` (`#192`):** Immediate back-to-back runs hit async PD teardown (`failed mapping DENSE_TRUNK`) and fall back to mock `cpu-ref`; `sleep 3–4` avoids it (consider failing hard unless `--cpu-ref` passed).
   - **`arm5` `batch_k=10` (`#203`):** `seq10` `cos=0.98734` (`< 0.999`) + `router 47→435 ms` from `10→32` HMX tile padding (raise threshold to `batch_k >= 16` + tighten `U8×S8` scale precision in `arm6`).
   - **`rc=-13` `900 ms` `MOE_WAIT` timeout on battery screen-off:** `prefill_1780` at `chunk=32` (`moe_wait=901.1 ms`) and `c11_concise` aborted (`mb_err=0`); `chunk=8 --layer-slice 2` completed `1,803` tokens cleanly with `moe_wait=0.0 ms`. Also avoid dividing full `prompt_tokens` by abort elapsed time when `Q4_FINISH_ERROR` fires.
   - **`#199` `hybrid-cpu` `rollback_exact=false` (`0.194878`):** Already fixed offline in `#208` (`8eb2e8fe...`, ready for v3 verification).

---

## 9. Addendum — `arm6_roofline.so` (`#213`) & `q4-npu` v3 (`#208`) Live Audit (`#214`)

**Artifacts Audited (exact SHA-256 match, offline `check_asm.py RC=0`):**
- `tests/stage5_arm6/libq4_dsp_skel_arm6_roofline.so` (`384,568 B`): `3ab87a28050d86ccf6a5d3df34ee0b9e0f38152732cdc585c1328a21583ebde5` (`270` funcs, `0` inner spills, `0 DT_NEEDED`, `0` `NG-ISA-11`).
- `tests/stage5_arm6/q4-npu` (`#208`, `384,168 B`): `8eb2e8fe066118c1acebefdc9914d5550e5d888fce7f42904cbf0d29da652071` (ELF64 AArch64 PIE `BIND_NOW`, `RUNPATH [/vendor/lib64]`, exact 4 `NEEDED`).
- **Live Self-Tests (`dsp_kbench`):** `kernel_id=10` **`rc=0 chk=0` PASS**; `kernel_id=11` **`rc=0 chk=6.28479` PASS**. *(DCVS clock note `#191`: initial cold battery calls started at `clk=1,824 MHz` before stepping to `clk=2,112 MHz` across all CCC & benchmark runs; `status: 3`, battery `72%→67%`, `T_batt 36→39°C`.)*

### 9.1 Stock-Clock Sybil CCC: `arm4` vs `arm6_roofline` (`W4_max_v2` `7G` `dma40`, `pp=4 tg=16 off`, `2.112 GHz`, `BATT=36.0°C` flat `ΔT=0.0°C`, `dma_buf=7,105.3 MiB`, decode-only `zm`)
| Arm | Mode | `nsphvx` (`°C`) | `read` (`r/GHz`) | `write` (`w/GHz`) | `zm` (`zm/GHz`, `M pcyc/tok`) | `hc / gdn / qsa / shared / router / lm_head` (ms) | Speed CCC |
|---|---|---:|---:|---:|---:|---|---|
| `arm4 C1/C2` | unp | `40.3→50.3` | `4.04/4.00` (`1.90`) | `3.47/3.30` (`1.60`) | `7.41/7.34` (`3.49`, `286.4`) | — | Control (`zm` drift `0.95%`; `w` drift `5.15%`) |
| **`arm6`** | unp | `43.4→49.6` | **`5.50` (`2.60`, +36.8%)** | **`3.68` (`1.74`, +8.7%)** | **`11.98` (`5.67`, `176.3`, +62.4%)** | — | **`zm`/`read` ACCEPT** *(parity blocked, §9.3)* |
| `arm4 C1/C2` | `-v` | `42.3→49.9` | `4.04/4.02` (`1.91`) | `3.39/3.25` (`1.57`) | `7.48/7.36` (`3.51`, `284.6`) | `1222.8 / 493.7 / 183.6 / 333.7 / 41.9 / 150.9` | Control (`zm` drift `1.63%`; `w` drift `4.31%`) |
| **`arm6`** | `-v` | `43.0→50.7` | **`5.50` (`2.60`, +36.5%)** | **`3.94` (`1.87`, +18.7%)** | **`11.93` (`5.65`, `177.0`, +60.8%)** | **`248.1 (4.93×!) / 453.2 / 191.3 / 294.7 / 42.1 / 138.2 (60.7 GB/s!)`** | **`zm`/`read` ACCEPT** (`total 5681→4756 ms`) |

*Both `scalar_fallbacks=0` and `tile32_scalar_fallbacks=0` across all runs.*

### 9.2 High-RAM, `chunk=64` Long Prefill & v3 Lossless Spec Showcase (`arm6` + `#208` `q4-npu`)
- **`#208` `borrow_spare_bytes` auto-RAM (`W4_max_v2 dma40`):** `budget=8,249.5 MiB` (`3,269` exp, `38.1%` hit, `Avail=2,129 MB` ≥ `2 GiB` guard) → **`4.08 w / 5.50 r / 11.24 zm`**.
- **`9.5 GiB` high-RAM (post-`am kill-all`, `5.99→10.40 GiB`):**
  - `W4_max_v2 dma40` (`9,728 MiB`, `13` 40b slabs, `4,185` exp, `45.3%` hit): **`4.19 w / 5.59 r / 10.64 zm`** *(caution: `Avail=957.5 MB < 1024 MB` floor!)*.
  - **`A_iq_v2 hybrid-cpu` (`9,633.6 MiB`, `5,584` exp, `61.4%` hit, `Avail=1,686 MB`):** **NEW ALL-TIME PEAK `4.67 tok/s` write (`2.211 w/GHz`) / `7.55 tok/s` read (`3.575 r/GHz`) / `9.98 zm`** (`total=3,928 ms`, CDSP `61.5°C`).
- **Prefill scaling:**
  - `seq32` (`32` tok, `W4_max` v1): `arm4` `40,026 ms` → **`arm6` `12,950 ms` (`3.09×` faster: `hc 8.88×`, `gdn 7.37×`, `shared 5.71×`, `qsa 5.59×`)**.
  - **`pp=512` (`535` tok, `W4_max_v2 dma40`, `--prefill-chunk 64`):** **`6.2 tok/s` (`85.83 s`, `1.51×` faster than `arm5` `4.1 tok/s`, `UFS 61.9→46.3 GB [-25.2%]`, `write 4.4 tok/s [10.4 zm]`, `qsa 17,191→4,317 ms [3.98×]`, coherent summary!)**.
- **Lossless Greedy Speculation (`W4_max_v2` `7G` `dma40`, byte-exact SHA-256 verified!):**
  - Coding (`72` tok, `read 5.4–5.6 tok/s`, `SHA=bd78eb84b601` across all 6 `48`-tok runs): `off` `3.8 w (11.0 zm)` · **`mtp K=3 --shortlist` `3.9 w` (`82% acc, AL=3.20`, UFS `28.6→18.8 GB [-34.3%]`)** · `mtp K=1 --shortlist --ngram-first` `3.8 w` (`74%, AL=2.40`, UFS `19.2 GB`) · **`mtp K=5 --shortlist` `3.2 w` (`65%, AL=4.00`)** · `ngram K=7` `3.2 w` (`48%, AL=1.66`) · **`dflash2 K=4 --shortlist` `2.6 w` (`71%, AL=3.43`)** · `dflash2 K=7 --shortlist` (`32` tok) `2.0 w` (`42%, AL=3.56`).
  - Code-Edit (`351` tok, `read 5.5 tok/s`, `SHA=f03993e55a16` exact): `off` `3.7 w (10.8 zm)` · **`ngram K=7` `3.3 w` (`64%, AL=3.69`, `0` draft weight reads)** · `mtp K=1 --shortlist --ngram-first` reached **`AL=4.10 (73% acc)`** across `82` tok (`3.5 w`) before `rc=-13` at tok 82.

### 9.3 Parity Falsifier Failure & Battery Screen-Off `rc=-13` Defects (Why Active Skel Stays `arm4`)
| Check | Result | Verdict |
|---|---|---|
| `a6_t1_dma40` vs `REF_v1` / `a4_t1` | `cos=0.9998996` / `0.9998869`, `5/5` exact `[2614,220,328,3296,1118]`, `rb=0`, `nop bit_exact` | Pass (tiny `-8e-5` vs `arm4` `0.9999802`) |
| `a6_t1_hyb` vs `REF_v1` | `cos=0.9999777`, `5/5` exact *(aborted `rc=-13` `moe_wait=902.1 ms` during rollback step!)* | Incomplete (`#208` `rb` needs retest post-`MOE_WAIT` fix) |
| **`a6_s10` vs `a4_s10` (`batch_k=10`, pure HVX!)** | **`cos=0.9824912` (`max=2.361`, `3/5` top-5, `top1=11` exact)**; `router` fixed `435→48.4 ms`! | **FAIL `< 0.9999` falsifier!** |
| **`a6_s32_c32` vs `a4_s32_c32` (`batch_k=32`)** | **`cos=0.9123648` (`max=4.707`, `4/5` top-5, `top1=576` exact)** (`c64 == c32` bit-exact `cos=1.0`!) | **FAIL `< 0.9999` falsifier!** |

- **Key diagnostic for `@dsp-kernels` (`arm7`):** Because `arm6` raised HMX thresholds to `batch_k>=16/24`, `seq10` (`batch_k=10`) ran **pure HVX** (`router=48.4 ms`) yet STILL dropped from `arm4` to **`cos=0.98249`** (and `seq32` to `0.91236`) — isolate `q4_hc_read` fused `w_up+hc_mix4`, `qsa_attn_worker` batched `batch_k>=4` dense causal GQA, and `q4_hvx_dot_f16_f32_v81`!
- **`rc=-13` `900 ms` `MOE_WAIT` timeout under battery screen-off:** Aborted `a6_t1_hyb` (rollback phase), `a6_t1_sl`, `a6_s4`, `w4v2_95g_hyb`, `pp128_c32/c64`, `pp512_c32`, `edit_mtp1_ng` (tok 82), and `c11_1536` (`moe_wait=900.3–902.1 ms`, `mb_err=0`, `mb_errno=0`). All spurious abort `read tok/s` banners (`545.3`, `77.3`, `23.6`, `19.2`) excluded. Confirms `#219`'s `MOE_WAIT 900→4000 ms` fix + abort-time fix are mandatory before promoting v3.
- **Active skeleton left on device:** **`arm4_dense_bw.so` (`d9fb953b`)** (`arm6` remains staged in `skel_arm6/`). Temp logs/dirs removed, `PROCS=0`, `0` `adb forward`s, `170G` free.


---

## 10. Addendum — `arm7_tri_fnti8.so` + `q4-npu` v3.1 Live Verification (Tri-Engine `FNT-i8` Ready)

- **Artifacts (snapshotted in `tests/stage6_arm7/`, all SHA-256 verified host & device):**
  - `libq4_dsp_skel_arm7_tri_fnti8.so` (`413,752 B`): `91290b87dd3dbd6cec36f98b2acda069280c3af15ef6e498476f129348fe6449` — `check_asm.py` **PASS (`RC=0`)**: `279` funcs, `0` inner/vec spills, `0 DT_NEEDED`, `0` `NG-ISA-11` (`q4_hvx_gemv_trellis32_fnti8_v81`: `941` pkts, `2.02` insns/pkt, `32 B` frame; `q4_hvx_unpack_trellis32_fnti8_half_s8_v81`: `458` pkts, `16 B` frame).
  - `q4-npu` v3.1 (`400,864 B`, `MOE_WAIT=4000 ms`, NEON `+i8mm` `1.23×` prime-weighted split, OpenCL `fnti8_4mpy_pair`, `prefill_ok` abort guard, dynamic `web/index.html`): `b6592445ddcb8988c0814cad0f4d86991c55e73c95e31fb60a52cbcc1e5022b5` — exact `4` `NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`), `RUNPATH [/vendor/lib64]`, `BIND_NOW`, `NOW PIE`.
  - `tests/q4_format_verifier.py` updated with `Q4_LAYOUT_HVX_TRELLIS32 = 6`, `Q4_QT_FNT{4..8}_512` (`50..54`), and `Q4_QT_HVX_FNTI8_{4..8}_512` (`55..59`) (`41` qtypes total). `q4-npu --info` verified (`tile32=10496 trellis32=0 fwht=10496`).
- **Environment note:** Unplugged battery (`status: 3`, `66% → 54%`, `T_batt 33.0°C → 40.0°C`). All DSP runs executed at `clk=2,112 MHz`. Screen-off Android Doze (`cpu0=384 MHz`, `cpu6=768 MHz` idle snapshots) periodically suspended host threads during longer runs (Secs 4B–4D); raising `MOE_WAIT` `900 → 4000 ms` eliminated **100%** of `rc=-13` aborts across all primary sections (`0` aborts in Secs 0–4D; only the slow scalar `--ref-c` `seq10` check hit FastRPC `0x8000040d` at `mb_layer=30` during Doze sleep).
- **On-Device Kernel Self-Tests (`dsp_kbench`, `2,112 MHz`):** `k10` (`ng_isa_11_selftest`): `rc=0, chk=0` (`344,486 pcyc`); `k11` (`hmx_i8_64c_selftest`): `rc=0, chk=6.28479` (`< 25.0`, `30,754,875 pcyc`).

### 10.1 Exact Numerical Parity vs FP32 `dsp-host-ref` (`W4_max` v1)

| Test | Reference | Cosine | Max Abs Diff | Top-5 Overlap | Top-1 | Rollback (`max`) | Status |
|---|---|---:|---:|---:|---:|---|---|
| `a7_t1_dma40` (`tok1`) | `href_w4max_tok1_full` | `0.9998996` | `0.17507` | `5/5` exact | `2614` | `true (0)` | **PASS** (bit-exact to `arm6`) |
| `a7_t1_hyb` (`hybrid-cpu`) | `href_w4max_tok1_full` | `0.9999777` | `0.11946` | `5/5` exact | `2614` | **`true (0)`** | **PASS** (rollback fix verified!) |
| `a7_t1_trio` (Adreno 840 CL) | `href_w4max_tok1_full` | `0.9998416` | `0.20156` | `5/5` exact | `2614` | **`true (0)`** | **PASS** (OpenCL JIT OK, `8/8` ION, `fallback=0`) |
| `a7_t1_sl` (`--shortlist`) | `href_w4max_tok1_full` | `0.9998996` | `0.17507` | `5/5` exact | `2614` | `true (0)` | **PASS** (bit-exact `fd1fee58b555`) |
| `nop_perturb` (`tok1`) | self (`fast` vs `nop`) | `1.0000000` | `0.00000` | `5/5` exact | `2614` | — | **PASS** (`bit_exact=true`) |
| `arm4_s10` (`seq10`) | `href_w4max_s10` (FP32) | `0.9798477` | `2.71392` | `4/5` | `11` | — | baseline (`dma40_hits=1643`) |
| `arm6_s10` (`seq10`) | `href_w4max_s10` (FP32) | **`0.9885013`** | `1.76948` | `4/5` | `11` | — | beats `arm4` (`dma40_hits=1621`) |
| **`arm7_s10` (`seq10`)** | `href_w4max_s10` (FP32) | **`0.9885013`** | `1.76948` | `4/5` | `11` | `true (0)` | **PASS — beats `arm4` (`+0.00865`, bit-exact to `arm6`)** |
| `arm4_s32` (`seq32`) | `href_w4max_s32` (FP32) | `0.9353610` | `3.99674` | `3/5` | `576` | — | `dma40_hits=2191, dali_skips=0` |
| `arm6_s32` (`seq32`) | `href_w4max_s32` (FP32) | `0.9096073` | `4.19213` | `2/5` | `576` | — | `dma40_hits=2148, dali_skips=0` |
| `arm7_s32_c32` (`chunk=32`) | `href_w4max_s32` (FP32) | `0.8603427` | `4.81862` | `3/5` | `576` | `true (0)` | `dma40_hits=2591, dali_skips=403` |
| `arm7_s32_c64` (`chunk=64`) | `href_w4max_s32` (FP32) | `0.8603427` | `4.81862` | `3/5` | `576` | `true (0)` | bit-exact to `c32` (`dma40_hits=2194, dali_skips=0`) |

- **`seq10` triangle resolved:** Against exact FP32 `dsp-host-ref`, `arm6`/`arm7` (`0.98850`) are **strictly closer to FP32** than `arm4` (`0.97985`, `-34.8%` max abs diff). Intermediate `ple_emb.f32` and `token_embd.f32` match `href` bit-for-bit (`cos=1.0, max=0.0`) on both `seq10` and `seq32`.
- **`seq32` observation:** All 4 implementations agree on `top1=576`; `arm7` dropped from `0.90961` (`arm6`) to `0.86034` following the `[-32511, +32511]` `W8A16` activation clamp (and reported `dali_skips=403` at `chunk=32` vs `0` at `chunk=64`, though output logits were bit-exact `cos=1.0`). Worth single-layer verification against `W8A8`.

### 10.2 Stock-Clock Freq/Temp-Normalized Sybil CCC (`arm4 → arm7 → arm4`, `W4_max_v2 7G dma40`, `pp4 tg16 off`, `2.112 GHz`, `BATT=34.0°C` flat `ΔT=0.0°C`)

| Mode | Metric | `arm4` C1 / C2 | `arm7` | Δ vs Mid | Drift | Norm @ `2.112 GHz` | `M pcyc/tok` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `unp` | `write_tok_s` | `2.77 / 2.78` | **`3.02`** | **`+8.83%`** | `0.36%` | `1.43 / GHz` | `699.3` | **ACCEPT** |
| `unp` | `zero_miss_tok_s` | `7.55 / 7.55` | **`11.30`** | **`+49.67%`** | `0.00%` | **`5.35 / GHz`** | **`186.9`** | **ACCEPT** |
| `unp` | `read_tok_s` | `3.81 / 3.68` | `4.89` | `+30.57%` | `3.53%` | `2.32 / GHz` | `431.9` | VOID (`>3.0%`) |
| `-v` | `write_tok_s` | `2.73 / 2.71` | **`3.18`** | **`+16.91%`** | `0.74%` | `1.51 / GHz` | `664.2` | **ACCEPT** |
| `-v` | `zero_miss_tok_s` | `7.49 / 7.35` | **`11.41`** | **`+53.77%`** | `1.91%` | **`5.40 / GHz`** | **`185.1`** | **ACCEPT** |
| `-v` | `read_tok_s` | `3.72 / 3.79` | **`5.08`** | **`+35.29%`** | `1.88%` | `2.41 / GHz` | `415.7` | **ACCEPT** |

- **`-v dsp_prof` (`16` cmds, `2,112 MHz`):** `arm4` avg (`6,911.5 ms`, `hc=1,230.5`, `gdn=512.7`, `shared=333.9`, `lm_head=152.3`, `qsa=183.1`) vs `arm7` (`5,777.5 ms`, `hc=298.1 [4.13×]`, `gdn=464.9`, `shared=294.9`, `lm_head=141.2`, `qsa=193.3`, `moe_wait=0.0`, `scalar_fallbacks=0`, `tile32_scalar_fallbacks=0`). **Regression vs `arm6`:** `hc` rose `248.1 → 298.1 ms` (`+50.0 ms / +20.2%`) after adding `hc_read` transient `hn/u` staging in VTCM `y_moe`.

### 10.3 High-RAM, Long Prefill, Lossless Spec, `c11_ring_buffer` (`1,536` tok) & Server Check

- **High-RAM (post-`am kill-all`, `2.112 GHz`, `0` `scalar_fallback`, battery screen-off):**
  - `A_iq_v2 9.5G hybrid-cpu` (`5,681` exp, `63.69%` hit, `VmRSS=2,627.6 MB`, `dma_buf=3,500.0 MB`, `Avail=2,054.7 MB`): `4.52 w (2.14/GHz) / 5.62 r / 10.65 zm` (`tier2_neon 1.9 GB/s`, `8,733 fast_tile32`; Doze throttled CPU vs `arm6`'s `2.7 GB/s`).
  - `W4_max_v2 9.5G hybrid-cpu` (`4,174` exp, `48.82%` hit, `VmRSS=6,238.9 MB`, `dma_buf=3,457.3 MB`, `Avail=2,226.4 MB`): `3.51 w / 6.15 r / 11.37 zm` (`tier2_neon 2.5 GB/s`, `7,398 fast_tile32`).
  - `W4_max_v2 auto dma40` (`9,920.7 MiB`, `4,304` exp, `45.85%` hit, `dma_buf=9,857.3 MB`, `Avail=1,682.5 MB`): `3.94 w / 5.42 r / 11.23 zm`.
  - `W4_max_v2 9.5G dma40` (`4,185` exp, `45.27%` hit, `Avail=1,973.9 MB`): `1.78 w / 2.62 r / 5.39 zm` (Doze stall `dsp_prof total=34.5s`; inner kernel sum identical to `auto`).
- **Long Prefill (`W4_max_v2 7G dma40 chunk=64`, `0` `rc=-13`):**
  - `pp=128` (`151` tok): **`5.6 tok/s`** (`26.77 s`), `write 3.6 (11.0 zm)`, `UFS 19.5 GB`, coherent.
  - `pp=512` (`535` tok): **`5.4 tok/s`** (`98.74 s`, `WALL=174 s` w/ Doze), `write 3.6 (10.7 zm)`, `UFS 46.3 GB`, `qsa=4,329.1 ms`, coherent.
- **Lossless Greedy Spec (`W4_max_v2 7G dma40`, note Doze inflated wall `gen_s`):**
  - Coding (`72` tok, all 4 `48`-tok runs bit-exact `159 B SHA=bd78eb84b601`): `off` `1.4 w` · `mtp K=3 sl` `2.2 w` (**`92% acc, AL=3.43`**, UFS `18.5 vs 28.6 GB [-35.2%]`) · `df2 K=4 sl` `1.4 w` (`71%, AL=3.43`, `df2=5,334.8 ms` [14 blks = `381 ms/blk`]) · `df2 K=7 sl` `1.3 w` (**`48%, AL=4.00`**, `df2=5,257.8 ms` [12 blks = `438 ms/blk`, `109.5 ms/tok` vs `arm6 116.4 ms/tok (-5.9%)`, `+15%/blk` vs `K=4` for `1.75×` draft tokens]).
  - Code-Edit (`351` tok, both `96`-tok runs bit-exact `258 B SHA=f03993e55a16`): `off` `1.6 w` (`59.42 s`) · `mtp K=1 sl --ngram-first` **`3.5 w (7.8 zm)`** (`27.11 s`, **`76% acc, AL=4.36`**, UFS `69.0 vs 77.0 GB [-10.5%]`).
- **`c11_ring_buffer` (`max_tokens=1536`, `mtp K=1 sl --ngram-first`):** Completed `1,536` tok (`RC=0`, `6,340 B`, `157` lines, `read 5.1`, `write 1.5 [2.3 zm]` w/ Doze, `cache 71.3%`, `qsa=31,028.6 ms` = `20.2 ms/tok` avg up to `1,647` ctx). NDK r29 `-std=c11 -Wall -Wextra -O2 -c`: `0` syntax/type errors inside generated lines; truncated mid-`spsc_ring_pop()` at `1,536` tok (`#ifndef` unterminated, expected `}` at line 157, unused param `dest`). Semantic note: model wrote `& ((unsigned)rb->capacity)` on lines 104/150 instead of `& rb->mask`.
- **Live Server & UI (`check-server RC=0`, `issues: []`):** `/` `45,369 B` verified dynamic `quantProfile` + `modelId` + `flex-wrap: wrap` + zero hardcoded `IQ3_XXS` in HTML; SSE streaming returned `18` chunks, `0` broken UTF-8 chars (`"Hello 🚀 世界! 1, 2, 3! 🎉"`). Remaining backend C polish: `/v1/models` still returns hardcoded `"id":"qwen4-35b-a3b-iq3xxs"` on `W4_max_v2`, and pre-turn `/api/stats` reports `dma_buf_mb=0.0, engram_o_direct=false` (while `rpcmem_mb=7105.3` and `quant_profile="Q4-RM11-HVX-W4_max_v2"` are populated).
- **Active Deployment State:** Promoted `./libq4_dsp_skel.so` to **`arm7_tri_fnti8.so` (`91290b87`)** + `./q4-npu` v3.1 (`b6592445`). Device cleaned (`0` background procs, `0` port forwards, `170G` free, `BATT=40.0°C`). HuggingFace upload remains **HELD pending Harmony v3**.


---

## 11. Addendum — First Live Tri-Engine `FNT-i8` (`TRELLIS32`) Bring-Up (`V3_bal_11g.q4rm`)

- **Artifact:** `qwen4_rm11_V3_bal_11g.q4rm` (`14,290,419,712 B` / `14.29 GB`, `2.559 bpw`, SHA-256 `1750174ea365b8c05603302f9546a80bb07140a583da0ddc63382d7eb7af2319` verified on host & device). Tested on `arm7_tri_fnti8.so` (`91290b87`) + `q4-npu` v3.1 (`b6592445`).
- **A100 true-BF16 4,096-tok offline eval (`hw_quant/out_v3/v3_eval_bal11g_q8.json`):** `KLD=0.17727` (`-40.5%` vs `B_safe` v1; `>0.12` strict gate), `PPL=8.2822`, `sure_flips=0.84% (12/1437)`, `code KLD=0.04129`, `math KLD=0.08552`.
- **Container `--info` (`RC=0`):** `rm_scale_audit: nan=0 inf=0 ovf=0 subnorm=0 zero=0 range=[1.609e-05, 2.003e-02] non_ftz=yes`; `experts (10496): min=844 KiB avg=998.4 KiB max=1704 KiB tile32=256 (MTP) trellis32=10240 fwht=10496`; `gate_qtypes: HVX_W4_G64=256, HVX_FNTI8_4_512=3072, HVX_FNTI8_5_512=7168`; `down_qtypes: HVX_Q8_G64=64 (outlier), HVX_W4_G64=256, HVX_FNTI8_5_512=3072, HVX_FNTI8_6_512=7104`.
- **Battery & Environment:** Unplugged (`status: 3`), `54% → 50%` across `58 min` wireless ADB push (`4.1 MB/s`), `50% → 47%` across full live suite (`T_batt 29.0 → 35.0°C`, ending `34.0°C`, `clk=2,112 MHz`). **Zero** `rc=-13` aborts, **zero** `scalar_fallbacks`, **zero** `tile32_scalar_fallbacks`, **zero** OpenCL fallbacks.

### 11.1 First-Try Tri-Engine `FNT-i8` Numerical Parity (`tok1=760`, `rollback_exact=true, max=0` on all 3)

| Pair | Final Logits Cos | Max Abs | Top-5 | Top-1 | MTP Logits Cos (`top1=279`) |
|---|---:|---:|---|---:|---|
| `dma40` (Hexagon v81 HVX `.S`) vs `href_v3` (FP32) | **`0.9999343`** | `0.17243` | `4/5` | `2614` | `0.9999032` (`5/5` ex) |
| `hybrid-cpu` (Oryon v3 NEON/+i8mm) vs `href_v3` (FP32) | **`0.9999336`** | `0.16472` | `4/5` | `2614` | `0.9999021` (`5/5` ex) |
| `trio` (Adreno 840v2 OpenCL `fnti8_4mpy_pair`) vs `href_v3` | **`0.9999704`** | `0.10465` | `4/5` | `2614` | `0.9999037` (`5/5` set) |
| **`dma40` (HVX) vs `hybrid-cpu` (NEON/+i8mm)** | **`0.9998999`** | `0.20139` | **`5/5` exact** | `2614` | — |
| **`dma40` (HVX) vs `trio` (Adreno 840 OpenCL)** | **`0.9999349`** | `0.20036` | **`5/5` exact** | `2614` | — |
| **`hybrid-cpu` (NEON/+i8mm) vs `trio` (OpenCL)** | **`0.9999087`** | `0.21778` | **`5/5` exact** | `2614` | — |
| Cross-pack: `href_v3` / `dma40_v3` vs `W4_max` v1 FP32 | `0.99303` / `0.99261` | `1.62` / `1.67` | `3/5` | `2614` | — |

- Shared top-5 across all 3 silicon engines: `[2614, 220, 328, 1324, 5289]`. Coherence PASS: Paris → `"The capital of France is **Paris**."` (`68.9%` hit, `2.4 r / 1.9 w`); `pp=128 chunk=64` (`Deep-HMX 64C` `FNT-i8` unpack) coherent.

### 11.2 High-RAM Residency, UFS Drop & `FNT-i8` Throughput Bottleneck (`post am kill-all`, `pp4 tg16 off`, `2.112 GHz`)

| Config | Preloaded Exp | Hit % | `write` (`w/GHz`, `M pcyc`) | `zm` (`zm/GHz`) | `read` | `moe_hit` / `moe_miss` ms | UFS MB | `VmRSS` / `DMA-BUF` / `Avail` MB |
|---|---:|---:|---|---|---:|---|---:|---|
| `dma40 7G -v` | `4,130` | `62.00%` | `1.47` (`0.70`, `1,437M`) | `2.23` (`1.06`) | `1.71` | `697.2 / 4,932.2` | `6,016.6` | `42.8 / 7,105.3 / 4,178.6` |
| `dma40 9.5G unp` | `6,670` | **`85.49%`** | `1.43` (`0.68`, `1,477M`) | `1.72` (`0.81`) | `2.71` | — | `7,191.5` | `30.7 / 9,665.3 / 1,840.7` |
| `dma40 9.5G -v` | `6,670` | **`85.49%`** | `1.41` (`0.67`, `1,498M`) | `2.10` (`0.99`) | `1.76` | `704.8 / 4,919.2` (`4,193` hits, `84` dali) | `7,191.5` | `43.0 / 9,665.3 / 1,819.8` |
| `dma40 auto -v` | **`6,734`** | `84.08%` | `1.37` (`0.65`, `1,542M`) | `1.73` (`0.82`) | `1.81` | `703.1 / 4,920.1` (`4,118` hits) | `7,314.5` | `43.3 / 9,729.3 / 1,800.3` |
| `hyb 9.5G unp` | `6,667` | `71.02%` | `0.90` (`0.43`, `2,347M`) | `8.44` (`4.00`) | `1.03` | — | `7,958.7` | `2,796.0 / 3,457.3 / 2,189.3` |
| `hyb 9.5G -v` | `6,667` | `71.02%` | `0.60` (`0.28`, `3,520M`) | `9.29` (`4.40`) | `0.86` | `498.1 / 1,530.1` (`NEON 28.6s = 0.12 GB/s`) | `7,958.7` | `5,933.3 / 3,457.3 / 2,611.1` |
| `trio 9.5G -v` | `5,591` | `70.71%` | `0.61` (`0.29`, `3,462M`) | `6.94` (`3.29`) | `1.05` | `588.4 / 1,522.7` (`CL 19.1s = 0.06 GB/s`, `10/10` ION) | `6,940.9` | `93.1 / 8,577.3 / 3,143.9` |

- **Long Prefill & Coding (`dma40`, `2.112 GHz`):**
  - `pp=128 chunk=64` (`151` tok, `7G`): `2.5 r` (`60.46 s`), `1.6 w (2.2 zm)`, `58.5%` hit, **`UFS 10.25 GB` (`-47.4%` vs `W4_max_v2 19.50 GB`!)**, `moe_hit=6,026.2 ms` (`3.70×` vs `W4_max_v2`), `moe_miss=37,817.0 ms` (`2.15×`).
  - Coding (`72` tok, `48` gen, greedy): `9.5G off` `2.3 r / 1.3 w (1.7 zm)` (**`85.0%` hit, `UFS 9.67 GB` = `-66.2%` vs `W4_max_v2 28.56 GB`!**) `SHA=a3de78c38d11`; `9.5G mtp K=3 sl` `2.4 r / 1.1 w (1.3 zm)` (`57%, AL=2.53`, `82.1%` hit, `UFS 10.50 GB`) `SHA=b4a28d6b3da8`; `7G mtp K=3 sl` `2.7 r / 1.1 w (1.5 zm)` (`57%, AL=2.53`, `53.9%` hit, `UFS 14.30 GB`) `SHA=b4a28d6b3da8`. *(Note `95g_mtp3 == 7g_mtp3` exact; diverged from `off` after identical 26-token markdown header at a table row-1 near-tie: `| Probing |` vs `| Hash function |` under `batch_k=4` MTP verify vs `batch_k=1` decode.)*
- **Key Bottleneck Finding (Real-Silicon Cost Accounting):** Residency & UFS reduction goals succeeded (`85.5%` hit, `-66%` UFS on coding), **but all 3 `FNT-i8` kernels are severely compute/memory-access bound** on `k=5/6` (`~70%` of `V3_bal_11g` matrices):
  - **HVX `dma40`:** `moe_hit` rose `4.75×` (`148 → 705 ms`) and `moe_miss` rose `2.10×` (`2,340 → 4,919 ms`, identical between `62%` hit `7G` and `85.5%` hit `9.5G` → **`~1.1 GB/s` effective vs `27.7 GB/s` 1T sim projection, a ~25× gap!**). Suspect scalar `Q4_FNT_OR_HIBITS_STEP` hi-bit loads (`+10.9 pkt/128w` per bit plane) + DDR uncached/cacheline-stall `vmemu` or thread-split / `q4_quantize_q8_g512_pack` overhead.
  - **NEON/+i8mm (`hybrid-cpu`):** `3,397 MiB` in `28.6 s` (`0.12 GB/s`, `~21×` slower than `W4_max_v2` `2.5 GB/s`).
  - **Adreno 840 OpenCL (`trio`):** `1,109 MiB` in `19.1 s` (`0.06 GB/s`, `~13×` slower than `W4_max_v2` `0.8 GB/s`).
- **Device State:** Cleaned temp logs (`PROCS=0`, `0` forwards, `157G` free, `BATT=47%`, `34.0°C`). **`qwen4_rm11_V3_bal_11g.q4rm` (`14,290,419,712 B`) retained on device.** Active binary remains `arm7_tri_fnti8.so` (`91290b87`) + `q4-npu` v3.1 (`b6592445`).


---

## 12. Addendum — `arm8_fnti8_fast.so` + `q4-npu` v3.2 Live Showdown (`5.07×` `FNT-i8` Speedup & `5.1 tok/s` Peak!)

- **Artifacts (snapshotted in `tests/stage7_arm8/`, SHA-256 verified host & device):**
  - `libq4_dsp_skel_arm8_fnti8_fast.so` (`409,816 B`, `-3,936 B` vs `arm7`): `766c15fa21ea8ca15d11c2c6314612ef708825bb3558d1cab0991f429466711f` — `check_asm.py` **PASS** (`282` funcs, `0` inner/vec spills, `0 DT_NEEDED`, `0` `NG-ISA-11`). Replaces `~794M` serialized scalar-VTCM `memuh` loads with pure-HVX `Q4_FNT_OR_HIBITS_4STEPS` (`0` scalar VTCM loads), adds `Q4_FNT_I8_DUAL_UNPACK`, pre-quantizes `x_in` once per layer (`-93.75%` FWHT+quant), fuses `gate+up` (`-320` 8T barriers/tok), reverts `hc_read` VTCM staging, and restores `W8A16` clamp `32767`.
  - `q4-npu` v3.2 (`423,776 B`, vectorized NEON `sli/tbl/vzip/sdot` `FNT-i8`, OpenCL `fnti8_4mpy_pair2`, dynamic `/v1/models`, pre-turn `/api/stats`): `e8a528b6cb0cda6aceed8877c032ecf342b96c9cce5a6788c22238c61afc8ec3` — exact `4` `NEEDED`, `RUNPATH [/vendor/lib64]`, `BIND_NOW`, `NOW PIE`.
- **Self-Tests (`dsp_kbench`, `2,112 MHz`):** `k10=0` (`344,451 pcyc`), `k11=6.28479` (`< 25.0`, `30,755,005 pcyc`), `sum_sq 267.17×`, `dot_f32 397.78×`, `fwht64 235.79×`.
- **Battery & Environment:** Unplugged (`status: 3`), `46% → 43%` (`T_batt 34.0 → 42.0°C`, ending `41.0°C`), `clk=2,112 MHz`, `0` `rc=-13`, `0` `scalar_fallbacks`, `0` `tile32_scalar_fallbacks`, `0` OpenCL fallbacks. Screen-off Android Doze remained active during the suite (throttling host CPU threads by `~4.5×` vs awake baseline, see `A_iq_v2` reference below).

### 12.1 Tri-Engine `V3_bal_11g` (`tok1=760`) & `W4_max` v1 `seq32` Parity

| Pair | Cos | Max Abs | Top-5 | Top-1 | Rollback (`max`) |
|---|---:|---:|---|---:|---|
| `a8 dma40` (HVX `.S`) vs `href_v3` (FP32) | **`0.9999343`** | `0.17243` | `4/5` | `2614` | `true (0)` |
| `a8 hybrid-cpu` (NEON `sli/tbl/sdot`) vs `href_v3` | **`0.9999290`** | `0.17484` | **`5/5` exact** | `2614` | `true (0)` |
| `a8 trio` (Adreno 840 CL `pair2`) vs `href_v3` | **`0.9999317`** | `0.17543` | **`5/5` exact** | `2614` | `true (0)` |
| `a8 HVX` vs `a7 HVX` (`0-ULP` check) | **`1.0000000`** | **`0.00000`** | **`5/5` exact** | `2614` | — |
| `a8 HVX ↔ NEON` / `HVX ↔ CL` / `NEON ↔ CL` | **`0.9999646` / `0.9999707` / `0.9999752`** | `0.116–0.147` | `4–5/5` | `2614` | — |
| `W4_max` v1 `a8_s32` vs `href_s32` (FP32) | **`0.9096073`** (`1.0` vs `arm6`!) | `4.19213` | `2/5` | `576` | `true (0)` |

### 12.2 `arm7 → arm8` Live Speedup on `V3_bal_11g.q4rm` (`2.112 GHz`, `post am kill-all`)

| Benchmark (`pp4 tg16 off` unless noted) | `arm7` (#233) | **`arm8` + v3.2** | Speedup | Key Internal Counter (`arm7 → arm8`) | UFS MB |
|---|---|---|---|---|---:|
| **`dma40 9.5G unp`** (`85.5%` hit, `6,670` exp) | `1.43 w` (`1.72 zm`, `2.71 r`) | **`4.93 w` (`2.33/GHz`, `428M`) · `6.49 zm` · `4.32 r`** | **`3.45× w`** | **NEW ALL-TIME `pp4 tg16` WRITE RECORD!** | `7,191` |
| `dma40 9.5G -v` (`85.5%` hit, `4,193` hits) | `1.41 w` (`2.10 zm`, `1.76 r`) | **`3.36 w` · `5.24 zm` · `4.19 r`** | `2.38× w` | **`moe_hit 704.8→139.5 ms (5.05×)`, `moe_miss 4,919.2→969.2 ms (5.08×)`** | `7,191` |
| `dma40 7G -v` (`62.0%` hit, `4,130` exp) | `1.47 w` (`2.23 zm`, `1.71 r`) | **`2.54 w` · `4.56 zm` · `4.38 r`** | `1.73× w` | `moe_hit 697.2→138.1 ms (5.05×)`, `moe_miss 4,932.2→1,025.3 ms (4.81×)` | `6,017` |
| `hybrid-cpu 9.5G unp / -v` (`76.2%` hit) | `0.90 / 0.60 w` (`0.12 GB/s`) | **`1.46 / 1.20 w` (`0.27 GB/s` NEON)** | **`2.24×`** (B/s) | `tier2_neon 28,614→13,252 ms` (`3,520 MiB`, `0` fallback; Doze-throttled) | `7,672` |
| `trio 9.5G -v` (`69.5%` hit, `10/10` ION) | `0.61 w` (`0.06 GB/s`) | **`1.08 w` · `2.24 r` (`0.15 GB/s` CL)** | **`2.49×`** (B/s) | `tier2_gpu 19,097→7,484 ms` (`1,083 MiB`, `fallback=0`) | `7,006` |
| **`pp=128 c64` (`7G`, `151` tok, `tg=16`)** | `2.5 r / 1.6 w (2.2 zm)` | **`4.7 r / 5.1 w (9.5 zm)`** (`2.41 w/GHz`) | **`1.88× r / 3.19× w`** | `moe_miss 37,817→15,995 ms (2.36×)` · **`5.1 tok/s` FIRST >5 TOK/S!** | `10,135` |
| Coding `9.5G off` (`72` tok, `48` gen, `84.7%` hit) | `2.3 r / 1.3 w (1.7 zm)` | **`5.3 r / 3.4 w (5.5 zm)`** | **`2.62× w`** | `moe_hit+miss 33,008→10,308 ms (3.20×)` (`SHA=01343556a3c6`) | `9,734` |
| Coding `9.5G mtp3 sl` (`82.4%` hit, `50% AL=2.40`) | `2.4 r / 1.1 w (1.3 zm)` | **`4.4 r / 2.3 w (4.1 zm)`** | **`2.09× w`** | `moe_hit+miss 37,266→11,828 ms (3.15×)` (`SHA=cf524cfc04ab`) | `10,642` |
| **Code-edit `9.5G mtp1+ng` (`351` tok, `96` gen)** | — (`W4_max_v2`: `3.5 w`, `69.0 GB`) | **`5.6 r / 4.5 w (8.6 zm)`** (`76% AL=4.36`) | **`-72.5%` UFS** | **Exact `258 B SHA=f03993e55a16` identical to `W4_max_v2`!** (`79.1%` hit) | **`18,974`** |

- **Doze control note (`A_iq_v2 9.5G hybrid-cpu`):** Scored `1.67 w` (`tier2_neon 0.6 GB/s`) in this screen-off Doze window vs `4.67 w` (`2.7 GB/s`) when awake, confirming `~4.5×` host-CPU Doze throttling during `hybrid-cpu` runs. On DSP `dma40`, summing all active `dsp_prof` buckets on `V3_bal_11g 9.5G` gives **`2,555.7 ms`** (`~6.3+ tok/s` un-Dozed ceiling!).
- **`W4_max_v2` CCC (`arm4 → arm8 → arm4`, `7G dma40 pp4 tg16 off`, `2.112 GHz`):** Wall-clock CCC was **`VOID`** on all 6 metrics due to screen-off Doze host-sleep variance (`arm4` C1/C2 drift `3.65%–17.99%`, `write=1.27/1.37 unp`). **However, DSP-internal cycle counters (`dsp_prof`, `16` cmds) were rock-solid (`0.06–0.16%` control drift!):** `arm4` C1/C2 `hc=1,223.1 / 1,221.7 ms` vs **`arm8` `hc=244.5 ms` (`5.00×` vs `arm4`, `-53.6 ms` vs `arm7 298.1`, `-3.6 ms` vs `arm6 248.1`!)**, `gdn=493.0→440.2 ms (-10.7%)`, `shared=330.0→294.3 ms (-10.8%)`, `lm_head=157.5→136.7 ms (-13.2%)`. Re-run wall-clock CCC plugged-in for a formal non-Doze `ACCEPT` stamp.
- **Live `:8080` Server Check on `V3_bal_11g.q4rm` (`check-server RC=0`, `issues: []`):**
  - `/v1/models` verified dynamic ID: `"qwen4-35b-a3b-q4-rm11-hvx-v3_bal_11g-fnt_i8_4mpy"` (no hardcoded `iq3xxs`).
  - Pre-turn `/api/stats` verified: `dma_buf_mb=7105.3` (`t1=3457.3, t2=3648.0`), `engram_o_direct=true`, `engram_ram_mb=0.0`, `quant_profile="Q4-RM11-HVX-V3_bal_11g-fnt_i8_4mpy"`, `kv_fmt="k8v4"`.
  - SSE streaming: `14` chunks, `got_done=true`, `0` broken UTF-8 (`"Hello 🚀 世界\n\n1, 2, 3"`).
- **Active Deployment State:** Promoted `./libq4_dsp_skel.so = arm8_fnti8_fast.so` (`766c15fa`) + `./q4-npu` v3.2 (`e8a528b6`). `--tier2-mode dma40` is unequivocally optimal for Harmony v3 (`3.4–4.6×` faster than `hybrid-cpu`/`trio`!). Temp logs cleaned, **`qwen4_rm11_V3_bal_11g.q4rm` (`14.29 GB`) retained**, `PROCS=0`, `0` forwards, `157G` free, ending battery **`43%` (`41.0°C`)**.


---

## 13. Addendum — `arm9_beast.so` + `q4-npu` v3.3b Live Showdown (`7.8 tok/s` Write, `11.25 tok/s` Read, `13.85 zm`, `shared 4.5×`!)

- **Artifacts (snapshotted in `tests/stage8_arm9/`, SHA-256 verified host & device):**
  - `libq4_dsp_skel_arm9_beast.so` (`422,848 B`): `0aba493ebae0baff33c3c615e20d3e0829b55b93d7dfe73c226da52a661b67ba` — `check_asm.py` **PASS (`RC=0`)**: `294` funcs, `0` inner/vec spills, `0 DT_NEEDED`, `0` `NG-ISA-11`. Ships `q4_hvx_gemv_t32_q8_k512_32rows_v81`, parallel `q4_hc_inj_worker`, `stage_vtcm=0` dense fixes, persistent `dn_rec_wave_pipe_worker`, shared-decode batched `FNT-i8` (`q4_hvx_dot_fnt_unpacked_tile_v81`), and `dn_wy_hmx_pipe_worker`.
  - `q4-npu` v3.3b (`432,096 B`): `3f06a674e080c644766dc1a335baae59ed44abb9a7dc351ec887b3604d7c72b0` — exact `4` `NEEDED`, `RUNPATH [/vendor/lib64]`, `BIND_NOW`, `NOW PIE`. Ships `O(1)` Blumer Suffix Automaton (`SAM`, `--sam-max-k 15`), `HybridSpec` (`--hybrid-spec`), auto-`dma40` on `TRELLIS32`, `cl_qcom_recordable_queues`, and `--shortlist-k` (default `512`).
- **Self-Tests (`dsp_kbench`, `2,112 MHz`):** `k10=0` (`344,445 pcyc`), `k11=6.28479` (`< 25.0`, `30,755,149 pcyc`), `sum_sq 267.18×`, `dot_f32 397.76×`, `fwht64 235.79×`.
- **Environment:** Started unplugged (`36%`, `status: 3`, `31.0°C`), charger connected mid-suite at `ccc_w4_c1_v` (`status: 2`, charging `35% → 40%`, `36.0°C`, `c0=1.79–2.11 GHz`, **zero Doze!**). `clk=2,112 MHz` throughout, `0` `rc=-13`, `0` `scalar_fallbacks`, `0` `tile32_scalar_fallbacks`, `0` OpenCL fallbacks.
- **Host v3.3b Feature Checks (ALL PASS):**
  - Auto-`dma40`: omitting `--tier2-mode` on `V3_bal_11g.q4rm` logged `TRELLIS32 FNT-i8 pack detected: auto-selecting --tier2-mode dma40` (`shortlist_k=512` shown in features).
  - Adreno 840v2 OpenCL: logged `recordable_q=yes` (`8/8` ION zero-copy, `fallback=0`, `tier2_gpu 0.3 GB/s`, `tier2_neon 0.6 GB/s` on `tok1`!).

### 13.1 Exact Parity Gates (`arm9_beast` + `q4-npu` v3.3b, all `rollback_exact=true, max=0`)

| Test | Reference | Cos | Max Abs | Top-5 | Top-1 | Note |
|---|---|---:|---:|---|---:|---|
| `v3_t1_auto` (`TRELLIS32` auto-`dma40`) | `href_v3` (FP32) | **`0.9999747`** | `0.12999` | `4/5` | `2614` | **Beats `arm8` (`0.9999343`); `5/5` exact vs `arm8` (`0.9999067`)** |
| `v3_t1_trio` (Adreno 840 `recordable_q=yes`) | `href_v3` (FP32) | **`0.9999283`** | `0.18904` | **`5/5` exact** | `2614` | `vs a9 auto = 0.9999102`; `vs a8 trio = 0.9999704 (5/5)` |
| `w4_t1` (`W4_max` v1 `dma40`) | `href_t1_full` (FP32) | **`0.9999804`** | `0.19309` | **`5/5` exact** | `2614` | **Beats `arm7` (`0.9998996`)** |
| `w4_s10` (`seq10`) | `href_s10` (FP32) | **`0.9832815`** | `2.23223` | **`5/5` exact** | `11` | Beats `arm4` (`0.97985`); `vs a7 = 0.98485` |
| `w4_s32` (`seq32`, `chunk=32`) | `href_s32` (FP32) | `0.8931922` | `4.37811` | `2/5` | `576` | `vs a8 = 0.92438 (4/5)`, `dali_skips=0` |

### 13.2 Stock-Clock Sybil CCC: `arm8 → arm9 → arm8` (`pp=4 tg=16 off`, `2.112 GHz`)

| Pack / Mode | Metric | `arm8` C1 / C2 | **`arm9`** | Δ vs Mid | Drift | Norm @ `2.112 GHz` (`M pcyc`) | Verdict |
|---|---|---:|---:|---:|---:|---|---|
| **`V3_bal_11g` 9.5G** (`unp`, `T=44.9–45.3°C`) | `write` | `7.05 / 7.00` | `7.11` | `+1.21%` | `0.71%` | `3.37 / GHz` (`297M`) | REJECT (`<2%`; hit `85.5→79.7%`!) |
| `V3_bal_11g` 9.5G (`unp`) | `zero_miss` | `10.20 / 10.23` | **`12.26`** | **`+20.02%`** | `0.29%` | **`5.80 / GHz` (`172M`)** | **ACCEPT** |
| `V3_bal_11g` 9.5G (`unp`) | `read` | `8.96 / 8.85` | **`10.98`** | **`+23.30%`** | `1.24%` | `5.20 / GHz` (`192M`) | **ACCEPT** |
| **`V3_bal_11g` 9.5G** (`-v`, `T=45.3°C` flat) | `write` | `6.99 / 6.93` | **`7.29`** | **`+4.74%`** | `0.87%` | **`3.45 / GHz` (`290M`)** | **ACCEPT** |
| `V3_bal_11g` 9.5G (`-v`) | `zero_miss` | `10.18 / 10.14` | **`12.40`** | **`+22.05%`** | `0.39%` | **`5.87 / GHz` (`170M`)** | **ACCEPT** |
| `V3_bal_11g` 9.5G (`-v`) | `read` | `8.89 / 8.94` | **`11.25`** | **`+26.19%`** | `0.56%` | **`5.33 / GHz` (`188M`)** | **ACCEPT (NEW READ RECORD!)** |
| **`W4_max_v2` 7G** (`-v`) | `zero_miss` | `12.21 / 12.19` | **`13.85`** | **`+13.53%`** | `0.16%` | **`6.56 / GHz` (`153M`)** | **ACCEPT (ALL-TIME ZM RECORD!)** |
| `W4_max_v2` 7G (`unp` / `-v`) | `write` | `4.17/3.93` · `4.03/3.76` | `4.30` / `4.27` | `+6.2% / +9.6%` | `6.1% / 7.2%` | `2.04 / 2.02 / GHz` | VOID (charger transition `st=3→2`) |

- **`-v dsp_prof` (`16` cmds, `2,112 MHz` — `-321.4 ms / 16t` = `-20.1 ms/tok` saved!):**
  - `V3_bal_11g 9.5G`: **`shared 296.5 → 65.8 ms (4.51×!!)`**, **`hc 253.6 → 166.9 ms (1.52×; 7.37× vs arm4)`**, **`moe_hit 140.5 → 102.9 ms (1.37×)`**, `qsa 195.3 → 191.9 ms`, `gdn 451.6 → 451.0 ms` (flat), `lm_head 142.3 → 141.3 ms`, `total 2,707.8 → 2,513.7 ms`.
  - `W4_max_v2 7G`: **`shared 296.1 → 65.3 ms (4.53×!!)`**, **`hc 245.8 → 165.1 ms (1.49×)`**, `moe_hit 147.6 → 127.0 ms`, **`moe_miss 2,335.0 → 1,728.2 ms (1.35×)`**, `total 4,807.3 → 4,356.8 ms`.

### 13.3 Prefill & Beyond-DDR Speculative Showcase (`arm9_beast` + `q4-npu` v3.3b, `2.112 GHz`, charging `st=2`)

| Workload | `read` | `write` (`zero-miss`) | `spec` (`AL`) | Hit % | UFS MB | Key Notes / SHA-256 |
|---|---:|---|---:|---:|---:|---|
| `pp=128 c64` (`V3_bal_11g 7G`, `151` tok) | **`5.9`** (`25.5s`) | **`7.0` (`13.2 zm`)** | `off` (`1.00`) | `58.4%` | `10,272` | Coherent; `shared=556`, `gdn=3,587` (`+8.8%` vs `arm8 3,296`) |
| **`pp=512 c64` (`W4_max_v2 7G`, `535` tok)** | **`7.0`** (`76.1s`) | **`4.7` (`12.5 zm`)** | `off` (`1.00`) | `35.7%` | `46,416` | **NEW `pp=512` RECORD** (was `6.2`); `gdn=11,073` (`+10.4%` vs `arm7 10,033`) |
| **Coding `off` (`V3_bal_11g 9.5G`, `72` tok, `48` gen)** | **`6.6`** (`10.9s`) | **`7.8` (`9.9 zm`)** | `off` (`1.00`) | **`86.7%`** | **`9,274`** | **ALL-TIME REAL WRITE RECORD (`3.69 w/GHz`, `8.97×` vs Stage-1!)** `c9ae2540cb44` |
| Coding `mtp K=3 --shortlist` | `6.3` | `5.3` (`7.8 zm`) | `59%` (`2.53`) | `84.7%` | `9,811` | `shared 1,470→449 ms (3.27×)`, `moe_miss 10.4→8.6s (-17.5%)`, `3b9efd27a988` |
| Coding `dflash2 K=4 --shortlist` | `6.5` | `3.0` (`3.8 zm`) | `50%` (`2.82`) | `84.5%` | `9,714` | `df2=6,853 ms` overhead, `affbf88d7285` |
| Coding `auto --hybrid-spec --ngram-first --sam-max-k 15` | `6.1` | `2.7` (`3.5 zm`) | `59%` (`2.00`) | `84.0%` | `10,060` | Chose `dflash2` (`df2=8,760 ms`), `fbd37d680140` |
| Code-edit `ngram --sam-max-k 15` (`351` tok, `96` gen) | **`6.6`** | `3.4` (`4.7 zm`) | `48%` (`4.57`) | `77.7%` | `19,393` | `0` draft reads; **exact `258 B SHA=f03993e55a16` vs `W4_max_v2`!** |
| **Code-edit `mtp K=1 sl + SAM K=15`** | `6.4` | `4.0` (`5.9 zm`) | **`66%` (`5.65`!)** | `79.0%` | **`18,634`** | **ALL-TIME `AL=5.65`, `-73.0%` UFS, exact `SHA=f03993e55a16`!** |

- **Follow-up notes:** (1) `gdn` prefill was `+8.8–10.4%` slower on `arm9` (`pp128`: `3,296→3,587 ms`, `pp512`: `10,033→11,073 ms`) and `decode` `gdn` was flat (`451.6→451.0 ms`); inspect whether `dn_wy_hmx` self-probe triggered or added copy overhead. (2) `--spec auto --hybrid-spec` selected `dflash2` (`2.7 w`) on `85%`-hit `V3_bal_11g` where `off` achieved `7.8 w` and `mtp3` `5.3 w` — tune `HybridSpec` draft cost model against high-hit `dma40`. (3) Log `rec_replays` in the `tier2_gpu:` summary line to confirm live replay count.
- **Deployment State:** Promoted `./libq4_dsp_skel.so = arm9_beast.so` (`0aba493e`) + `./q4-npu` v3.3b (`3f06a674`). Cleaned temp logs only (`arm9_res`, `_s9_arm9_beast.*`). **Retained `V3_bal_11g.q4rm` (`14.29 GB`) AND preserved `V3_iq_13g.q4rm.q4tmp` (`16.34 GB`) + `.q4part` (`551 B`) untouched.** `PROCS=0`, `142G` free, `40%` battery (charging `status: 2`, `36.0°C`).

---

## 14. Addendum — `arm10_spec_rocket.so`, `arm11_vision.so` & `q4-npu-v35` Live Suite (`DFlash2` `6.4×–9.3×` Faster, All 4 v3/v3.5 Packs, 27L ViT `cos = 1.0000000000`)

- **Raw logs:** `tests/results/arm10_arm11_res/` (`161+` files, USB-C ADB, AC charging `58% → 80%`, `T_batt = 31.0–36.0°C` pre/post [`32–39°C` peak mid-run], HVX locked `2,112 MHz`, note host Oryon idle clock `c0=384–883 MHz / c6=768 MHz`, `scalar_fallbacks=0`, `tile32_scalar_fallbacks=0`, `rc=-13` count `= 0`).
- **Artifacts verified on silicon:**
  - `skel_arm10/libq4_dsp_skel.so` (`arm10_spec_rocket.so`, `422,744 B`, `c2f1ff3e2a70711391b1630908ebea2ab47393564b475a63d6a4a34d9b18d692`): `dsp_kbench RC=0` (`k10=0`, `k11=6.28479`, `sum_sq 267.18×`, `dot_f32 397.77×`, `fwht64 235.79×`).
  - `skel_arm11/libq4_dsp_skel.so` (`arm11_vision.so`, `426,872 B`, `adf34c99c8130d94d5a501c767df125c1c6a91a6a2eeface3a90761b80ecedca`): `dsp_kbench RC=0` (`k10=0`, `k11=6.28479`, `sum_sq 267.19×`).
  - `q4-npu-v35` (`517,416 B`, `0eee0931ed76779b4863d2970cfd764a90f662ece2a7a901fa10f8779f9edaac`, `302/302` host unit tests PASS, `18/18` `PIL` JPEG torture suite PASS `+26–31 dB` PSNR).
- **Parity & Telemetry:** All 5 verify-golden runs exited `RC=0` with **`rollback_exact=true, rollback_max_abs_diff=0`** (`0` fallbacks):
  - `a11_w4_t1` vs `href_w4max_tok1_full`: **`cos=0.9999804`**, `max=0.19309`, `5/5` exact (`top1=2614`), `tok1 df2=135.1 ms` (vs `arm9 335.3 ms`, `2.48×` faster).
  - `a11_v3_t1_auto` vs `href_v3_bal11g_tok1`: **`cos=0.9999747`**, `max=0.12999`, `4/5` (`top1=2614`), `df2=134.4 ms`.
  - **`a11_v3_t1_auto` vs `a10_v3_t1_auto`:** **`cos=1.0000000`**, `max=0.00000`, `5/5` exact (`SHA=6c8e29923977` — 0-ULP bit-exact text-only output, matching `arm9`).
  - `a11_w4_s10` vs `href_w4max_s10`: **`cos=0.9832815`**, `max=2.23223`, `5/5` exact (`top1=11`).
  - `a11_w4_s32` vs `href_w4max_s32`: **`cos=0.8931922`**, `max=4.37811`, `2/5` (`top1=576`; note stayed `0.8932` vs `arm8 0.9096–0.9244` even with `dn_wy_hmx` disabled — originated in `arm9` `Q8_K512`/`w_sg` rounding across 40L MoE).
  - Adreno 840v2 recordable queues (`--tier2-mode trio -v`, `V3_bal 7G pp4 tg16 off`): **`rec_replays=612` / `612` calls (`100.0%` replay, `8/8` ION zero-copy, `fallback=0`)**, `tier2_gpu 0.3 GB/s` (`949.8 MiB / 3,245.8 ms`), `tier2_neon 0.6 GB/s` (`1,882.3 MiB / 3,294.2 ms`).

### 14.1 `DFlash2` `odd nv32` Kill, Code-Edit `SAM`, Prefill `gdn` & Zero-Overhead Vision CCC (`2,112 MHz`)
- **`DFlash2` `df2` DSP time (falsifier `<= 1,700 ms` — CRUSHED!):**
  - `V3_bal_11g` (`arm9 → arm10`): **`6,829.4 ms → 1,065.1 ms` (`6.41×` faster!)**, `arm11`: `1,069.2 ms` (`6.39×`), `write 3.1 → 4.3 tok/s` (`zm 3.7 → 7.0`).
  - `V35_zipf_12g` (`arm11`): **`733.7 ms` (`9.31×` vs `arm9`!)**, `80%` acc, `AL=3.69`, bit-exact `SHA=bd78eb84b601`.
  - `V3_iq_13g` (`arm11`): **`1,020.2 ms`** (`48%` acc, `AL=2.82`). `V3_max_17g` (`arm11`): **`1,171.9 ms`** (`37%` acc, `AL=2.29`).
- **EMA `--spec auto --hybrid-spec`:** On `arm9`, jumped from `2.7 w` (stuck on slow `dflash2`) to **`6.6 w` (`9.4 zm`, `+2.44×`)** by probing once (`528.8 ms`) and switching to `off`.
- **Code-edit (`V3_bal_11g 9.5G`, `351` tok + `96` gen):**
  - `auto --ngram-first`: **`6.5 w` (`10.3 zm`, `85% AL=4.57`, `gdn=10,100.3 ms`)** — **`+62.5%` w / `+74.6%` zm** vs `arm9` `4.0 w / 5.9 zm` (`gdn −27.4%`!), exact `SHA=f03993e55a16`.
  - `mtp1 --ngram-first`: **`6.9 w` (`10.2 zm`, `86% AL=4.36`, `gdn=10,079.1 ms`, `UFS 18,665 MB`)** — **`+72.5%` w** vs `arm9`!
- **Prefill `gdn` recovery (`arm9 → arm10`):** `pp=128 c64` (`V3_bal 7G`): `gdn 3,662.6 → 3,191.8 ms` (**`−12.9%`**, `5.9 r / 6.0 w / 12.7 zm`). `pp=512 c64` (`W4_v2 7G`): `gdn 11,244.8 → 9,553.2 ms` (**`−15.0%`**, wall `94s → 88s`, `6.7 → 7.0 r / 3.6 → 4.2 w`).
- **Text-only CCC (`arm9 → arm10 → arm9` + `arm11` check, `V3_bal_11g 9.5G`, `pp4 tg16 off`, `T=41.1→49.2°C`, `hit=79.74%` identical):**
  - `-v`: `arm9` C1 `7.00 w / 11.75 zm / 11.02 r` · C2 `6.99 w / 11.76 zm / 11.01 r` (`0.14%` drift!) vs **`arm10` `6.99 w / 12.01 zm (+2.17% ACCEPT!) / 10.94 r`** (`2,612.7 ms` vs `2,614.3 ms`) vs **`arm11` `6.96 w / 11.79 zm / 11.14 r`** (`2,619.3 ms` — **0% text-only Vision regression!**).

### 14.2 All 4 Harmony v3 / v3.5 Packs Head-to-Head (`arm11_vision` + `q4-npu-v35`, `9.5G dma40`, coding `72+48`, `2,112 MHz`)
| Pack (File Size, 4K-tok KLD) | Mode | `read` | `write` (`zm`) | `tok/s/GHz` (`w / zm`) | Spec (`AL`) | Hit % | UFS MB | `moe_hit / miss` (ms) | `df2 / mtp` (ms) |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| **`V35_zipf_12g`** (`14.24 GB`, `0.171`, `code 0.040`) | `off` | `6.7` | `7.0` (**`12.1`**) | `3.31 / 5.73` | `off (1.00)` | `69.6%` | `12,334` | **`688.5`** / `8,534.7` | `—` |
| `V35_zipf_12g` | **`mtp3 sl`** | `6.4` | **`7.2`** (`10.2`) | **`3.41`** / `4.83` | **`92% (3.43)`** | `67.5%` | **`11,737`** | **`670.3`** / `8,195.3` | `915.5` |
| `V35_zipf_12g` | `df2_4 sl` | `6.8` | `6.3` (`9.8`) | `2.98 / 4.64` | **`80% (3.69)`** | `63.4%` | `12,149` | **`667.6`** / `8,437.6` | **`733.7`** |
| **`V3_bal_11g`** (`14.29 GB`, `0.177`) | **`off`** | **`6.8`** | **`7.5`** (`9.4`) | **`3.55`** / `4.45` | `off (1.00)` | **`89.0%`** | **`8,761`** | `1,247.2` / `8,015.2` | `—` |
| `V3_bal_11g` | `mtp3 sl` / `df2_4 sl` | `6.1 / 6.6` | `4.5 (7.2)` / `4.3 (6.5)` | `2.13 / 2.04` | `47% (2.29)` / `45% (2.67)` | `82.7% / 82.1%` | `10,639 / 10,469` | `1,231 / 1,236` | `1,372.5 / 1,069.2` |
| **`V3_iq_13g` ★★** (`16.34 GB`, **`0.111 PASS`**) | `off` | `6.3` | **`5.9`** (`11.0`) | `2.79 / 5.21` | `off (1.00)` | `75.2%` | `12,883` | `990.5` / `8,841.8` | `—` |
| `V3_iq_13g` ★★ | `mtp3 sl` / `df2_4 sl` | `6.0 / 6.3` | `5.5 (8.6)` / `4.4 (7.6)` | `2.60 / 2.08` | `62% (2.67)` / `48% (2.82)` | `73.7% / 68.8%` | `12,873 / 14,192` | `981 / 1,004` | `1,122.7 / 1,020.2` |
| **`V3_max_17g` ★★★** (`20.36 GB`, **`0.054 PASS`**) | `off` | `6.2` | **`4.4`** (**`12.4`**) | `2.08 / 5.87` | `off (1.00)` | `54.9%` | `21,828` | `760.7` / `9,651.9` | `—` |
| `V3_max_17g` ★★★ | `mtp3 sl` / `df2_4 sl` | `5.9 / 6.0` | `4.1 (9.2)` / `3.2 (6.9)` | `1.94 / 1.52` | `57% (2.53)` / `37% (2.29)` | `58.8% / 58.5%` | `20,493 / 21,966` | `773 / 805` | `1,105.8 / 1,171.9` |

*(Key insight: `V35_zipf_12g` achieved **`1.86×` faster `moe_hit`** (`670.3` vs `1,247.2 ms`), **`12.1 zm`** (`+28.7%` vs `V3_bal 9.4`), and bit-exact **`mtp3` `7.2 w > off 7.0 w`**, while its `69.6%` hit shows wide-prefill cache eviction — directly fixed by `arm12`/`v3.6` prefill cold-admission + `H=8` decayed-frequency eviction!)*

### 14.3 Live On-Device 27L ViT Vision Golden Parity & Timing (`224×224 → [49, 2048]` vs BF16-FP32 Oracle)
| Pack / Input | Backend | Encode Time | `flat_cos` | `min_tok_cos` | `max_abs` |
|---|---|---:|---:|---:|---:|
| `qwen4_vision_fp16.q4v` (`golden_224.png`) | **`neon-cpu` (`6T`)** | **`6,926.1 ms`** | **`1.0000000000`** | **`1.0000000`** | **`1.657e-05`** |
| `qwen4_vision_fp16.q4v` (`golden_224.png`) | `opencl` (Adreno 840) | `104,784.3 ms` | **`1.0000000000`** | **`1.0000000`** | **`1.073e-05`** |
| `qwen4_vision_q8.q4v` (`golden_224.png`) | **`neon-cpu` (`6T`)** | **`6,931.1 ms`** | **`0.9998915436`** | **`0.9991971`** | `1.233e-02` |
| `qwen4_vision_q8.q4v` (`golden_224.png`) | `opencl` (Adreno 840) | `116,294.9 ms` | **`0.9998915570`** | **`0.9991967`** | `1.233e-02` |
| `qwen4_vision_q8.q4v` (`golden_224.jpg` 4:2:0)* | `neon-cpu` / `opencl` | `8,763.4 / 116,624.3 ms` | `0.8564026 / 0.8564023` | `0.5654` | `5.422e-01` |

*\*`golden_224.jpg` matches `cpu↔gpu` to 7 digits (`0.8564026` vs `0.8564023`); the gap vs the lossless PNG oracle is `4:2:0` lossy JPEG smoothing on the 1-px `(x^y)&255` XOR blue checkerboard (Section `#270` verified `flat_cos=0.999945` vs `PIL`-decoded JPEG RGB).*
- **Action items caught live (for `host-runtime` / `dsp-kernels`):**
  1. **`--vision-backend auto` picks un-tiled OpenCL (`15.1–70.5×` slower than `neon-cpu`):** On SM8850, Adreno OpenCL 27L ViT takes `104.8 s` (`fp16`) / `116.3 s` (`q8`) on `224×224` vs `6.93 s` on Oryon `neon-cpu` (`15.1–16.8×`), and `227.5 s` on `384×256` vs **`3.23–3.49 s`** (at `7G` budget, `4.1 GB` `MemAvail`) or `11.70 s` (under `9.5G` budget, `643 MB` `MemAvail`) on `neon-cpu`. **Fix:** default `--vision-backend auto` to `cpu` (`neon-cpu`) until tiled FP16 Adreno / Hexagon v81 HMX ViT lands.
  2. **Post-OpenCL DSP `rc=-11` after `227.5 s` GPU encode:** All 3 initial Step 5B runs using `opencl` (`227.5 s` encode) exited with `Q4_OP_FORWARD_TRUNK failed: op=10 rc=-11 cpl_st=0 hw_err=0x0 dsp_state=3` (`mb_layer=5/14/22`, `0.72–2.86 s` into prefill; `prefill_ok` guard exited cleanly with `0.0 tok/s`). Switching strictly to `--vision-backend cpu` (`3.23–11.70 s` encode) yielded **`4/4` `RC=0` PASS** on the exact same binaries and models (`3` CLI + `1` live HTTP `:8080`). Investigate FastRPC idle-session / GPU-NPU thermal-resource state after multi-minute OpenCL workloads.
  3. **Memory headroom guidance with Vision:** At `--ram-budget-mb 9728` (`9.5G`), `DMA-BUF 9,717 MB` left only `643.4 MB` `MemAvailable` during `384×256` ViT encode (slowing CPU ViT from `3.23–3.49 s` to `11.70 s`). Use `--ram-budget-mb 7168–8192` for Vision on 16 GB devices (`MemAvail ≈ 4.1 GB`).

### 14.4 Live End-to-End Multimodal Vision Generation & HTTP `:8080` API (`arm11_vision` + `q4-npu-v35`, `--vision-backend cpu`, `2,112 MHz`)
*Ground truth for `shapes_384x256.{png,jpg}` (`grid 8×12, 96 visual tokens, 2048D`, `--spec off --think off --greedy`): **Red square/rectangle (left), Blue circle (center), Green vertical rectangle/bar (right)**.*

| Run / Interface | Pack (`RAM budget`) | Input | ViT Encode (`neon-cpu`) | `read` tok/s | `write` (`zm`) | `tok/s/GHz` (`w / zm`) | Cache Hit | `VmRSS` / `DMA-BUF` / `Avail` | Output Verdict (3/3 Left→Right) |
|---|---|---|---:|---:|---|---:|---:|---|---|
| CLI `mm_cpu_iq13g_png` (`RC=0`) | `V3_iq_13g` (`9.5G`) | `shapes_384x256.png` | `11,702.5 ms` | `6.7` (`139t, 20.70s`) | **`6.2`** (`10.3`) | `2.94 / 4.88` | `70.9%` | **`24.6 MB`** / `9,717.3` / `643.4 MB` (`53.0°C`) | **PASS 3/3** — `Red Square`, `Blue Circle`, `Green Rectangle` |
| CLI `mm_cpu_iq13g_jpg` (`RC=0`) | `V3_iq_13g` (`7G`) | `shapes_384x256.jpg` | **`3,229.1 ms`** | `6.5` (`139t, 21.36s`) | `5.7` (`12.1`) | `2.70 / 5.73` | `52.6%` | `36.8 MB` / `7,157.3` / `4,100.8 MB` (`49.9°C`) | **PASS 3/3** — `Red Square (Leftmost)`, `Blue Circle (Middle)`, `Green Rectangle (Rightmost)` |
| CLI `mm_cpu_max17g_png` (`RC=0`) | `V3_max_17g` (`7G`) | `shapes_384x256.png` | **`3,494.3 ms`** | `6.3` (`139t, 21.91s`) | `4.1` (**`12.8`**) | `1.94 / 6.06` | `37.3%` | **`24.6 MB`** / `7,157.3` / `4,065.5 MB` (`50.7°C`) | **PASS 3/3** — `Red Square (Leftmost)`, `Blue Circle (Middle)`, `Green Rectangle (Rightmost)` |
| HTTP `:8080` Text-Only (`6.80 s`) | `V3_iq_13g` (`7G`) | `"Reply with only the number 42."` | `—` (`0 ms`) | `4.96` | `6.09` | `2.88 / —` | `—` | `53.2 → 44.4 MB` (**`0 MB` vision delta**), `O_DIRECT=true` | **PASS** — exact `'42'` (`reasoning=None`) |
| HTTP `:8080` Multimodal (`32.09 s` wall) | `V3_iq_13g` (`7G`) | `image_url` base64 PNG (`shapes_384x256.png`) | `neon-cpu` (incl. in `32.09 s`) | **`6.82`** | `5.79` | `2.74 / —` | `—` | `44.4 → 45.1 MB` (**ViT `munmap`'d**), `DMA-BUF 7,157.3 MB` | **PASS 3/3** — `Red square (leftmost)`, `Blue circle (middle)`, `Green rectangle (rightmost)` |

- **Promoted on-device active binaries (`SHA-256` verified):**
  - `/data/local/tmp/q4/libq4_dsp_skel.so` ← `skel_arm11/libq4_dsp_skel.so` (`adf34c99c8130d94d5a501c767df125c1c6a91a6a2eeface3a90761b80ecedca`)
  - `/data/local/tmp/q4/q4-npu` ← `q4-npu-v35` (`0eee0931ed76779b4863d2970cfd764a90f662ece2a7a901fa10f8779f9edaac`)
  - Preserved all prior `skel_arm*`, `q4-npu-v34/v35`, `.q4rm`, `.q4v`, and `vision_golden/` artifacts; all temporary run logs cleaned and `engram_bf16.q4e` `O_DIRECT=true` confirmed. (`/v1/models`: `qwen4-35b-a3b-q4-rm11-hvx-v3_iq_13g-fnt_i8_4mpy`.)


## 15. Addendum — `arm12`/`arm13`/`arm14` & `q4-npu-v36`/`v37` Live Showdown (`10.6 tok/s` Decode, `16.5 tok/s` Zero-Miss, `10.6 tok/s` Prefill, `90.9%` Cache Hit, `2.37×` MoE Speedup)

- **Environment & normalization:** Snapdragon 8 Elite Gen 5 (`SM8850`), stock HVX clock **`2,112 MHz`** (zero overclock), USB-C ADB, AC charging (`80%`), battery `30.0 → 37.0°C` (`ΔT` logged per run), SoC sensor `52.3–58.0°C`, `MemAvailable >= 10.2 GB` drain-wait enforced between runs (eliminates transient 1–2 s Android deferred `dma_buf` pool reclaim), **`scalar_fallbacks=0`**, **`tile32_scalar_fallbacks=0`**, `tokenizer.q4t`, `--tier2-mode dma40 --ram-budget-mb 9728 --think off --greedy`.
- **What landed (0 ABI break):**
  - **`q4-npu-v36` (`9e71ce93ac0b`, `340/340` unit tests PASS):** `EC_MAX_CLASSES 4 → 16` greedy exact min-waste adjacent-pair size bucketing (`+616` warm experts on `V35_zipf_12g`, `+340` on `V3_bal_11g`, `+240` on `V3_iq_13g` at identical `9,673 MiB` `dma_buf`), Zipf-demand-aware Tier-2 slab budgeting seeded via `q4_ecache_load_profile(..., false, 0.70)` prior to `q4_ecache_attach_tier2()`, fixed descending `preload_from_profile()` `prot.tail` inversion with `push_back`, `H=8` multiplicative decayed-frequency eviction, `batch_k >= 32` prefill cold-admission (`--prefill-cold-admit 0|1`), default `64 MiB` bounded PLE/Engram LRU row cache (`--engram-cache-mb` / `--ple-cache-mb`) + 4 KiB mid-file `O_DIRECT` byte-verification self-test, `--vision-backend auto` defaulting to Oryon `neon-cpu`, `--vision-preset <64..1024>`, `GET /health`, `--loop-guard`, adaptive `--ngram-first` cooldown, and `dlopen("libandroid.so")` ADPF `APerformanceHintManager` hint session.
  - **`q4-npu-v37` (`acdb1fe0726c`, `340/340` PASS, exact 4 `NEEDED`):** additive `--layer-major <0|1>` whole-prompt prefill over `Q4_STEP_FLAG_RESIDUAL_IN` (`1<<20`) / `Q4_STEP_FLAG_RESIDUAL_OUT` (`1<<21`) in `include/q4_ipc.h` (`0` struct change).
  - **`arm12_gdn_rocket.so` (`5d30bd00a014`, `0 DT_NEEDED`, `0` spills):** 3 hand-scheduled Hexagon v81 VLIW `.S` kernels (`q4_hvx_copy_64k_v81`, `q4_hvx_gdn_gemm_8x64_f32_v81`, `q4_hvx_gdn_rank8_update_f32_v81` cutting `S` passes `8×`), exact 3-step factored `8×8` WY inverse `(I - N)(I + N^2)(I + N^4)`, `GDN_PAIR` dual-head VTCM residency (`~25×` fewer `expf()`), and fixed `dn_commit_worker` passing scalar `use_ref=1` on speculative accepts.
  - **`arm13_layermajor.so` (`1c7040cfb4d4`, `0 DT_NEEDED`, `0` spills):** `arm12` + `Q4_STEP_FLAG_RESIDUAL_IN/OUT` + fixed `NG-HW-VTCM-SCALAR` trap in `dsp/moe_fused.c` `moe_eval_expert()` (`g_buf`/`u_buf` moved from `vtcm->moe.inter` back to 128B-aligned L1D-cached DDR `ctx->buf_moe_g`/`buf_moe_u`, lifted fused `FNT-i8` gate+up cap to `nt <= ctx->max_batch_k`).
  - **`arm14_silu_rocket.so` (`20d443583c25`, `0 DT_NEEDED`, `0` spills):** `arm13` + 32-wide HVX SwiGLU (`q4_hvx_silu_mul_f32_inplace`, degree-5 minimax `exp2` + magic round + 3-step NR reciprocal, `.qf32` `NG-ISA-11` safe) in routed & shared MoE + single-pass 32-wide HVX `q4_hvx_scale_copy_f32()` for canonical `y_slots` writeback + lowered parallel `FNT-i8` activation packing threshold `ng512_tot 8 → 2`.
- **Golden parity gate (`arm14` + `q4-npu-v37`, `V3_bal_11g`, `tok1_id=760`):**
  - `RC=0`, **`top1_id = 2614`**, **`top5_match = 5/5`**, **`rollback_exact = true`**, **`rollback_max_abs_diff = 0`**, `nan=0`, `inf=0`.
  - vs `href_v3_bal11g_tok1`: **`cos = 0.9999398`**, `max = 0.19448` (`5/5` exact). vs BF16 oracle: `cos = 0.9947722` (`top1=2614` exact).

### 15.1 Live Real-Tokenizer Progression (`2,112 MHz` Stock, `9.5G dma40`, `tokenizer.q4t`)

| Workload / Pack | Engine + Host | `read` (`tok/s` / s) | `write` (`zm`) | `tok/s/GHz` (`w / zm`) | Spec (`AL`) | Preloaded / Hit % | UFS MB | `moe_hit / miss` (ms) | `total` (ms) | Temp (`batt` / SoC) | Output SHA |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---|---|
| C11 palindrome `39+64` (`V35_zipf_12g`) | `arm11 + v35` `off` | `6.0` (`6.54 s`) | `6.9` (`12.6`) | `3.27 / 5.97` | `off (1.00)` | `5,902` / `67.7%` | `13,274` | `777 / 7,251` | `15,684` | `35.0 / 52.6°C` | `87609ab9ab31` |
| C11 palindrome `39+64` (`V35_zipf_12g`) | `arm13 + v37` `off` | `9.4` (`4.13 s`) | `7.2` (`11.1`) | `3.41 / 5.26` | `off (1.00)` | `6,518` / `90.7%` | `8,554` | `570 / 4,207` | `12,864` | `35.0 / 52.6°C` | `93abf3bd08eb` |
| C11 palindrome `39+64` (`V35_zipf_12g`) | **`arm14 + v37` `off`** | **`10.6`** (`3.68 s`) | **`9.8`** (`11.8`) | **`4.64 / 5.59`** | `off (1.00)` | **`6,518` / `90.9%`** | **`8,524`** | **`472 / 3,228`** | `10,111` | `36.0 / 56.5°C` | **`87609ab9ab31`** |
| C11 palindrome `39+64` (`V35_zipf_12g`) | `arm14 + v37` `mtp d=1 sl` | `9.3` (`4.22 s`) | `10.4` (`13.8`) | `4.92 / 6.53` | `88% (1.83)` | `6,518` / `86.0%` | `9,686` | `453 / 3,013` | `9,982` | `36.0 / 56.1°C` | **`87609ab9ab31`** |
| C11 palindrome `39+64` (`V35_zipf_12g`) | **`arm14 + v37` `mtp d=3 sl`** | `9.9` (`3.94 s`) | **`10.6`** (**`15.2`**) | **`5.02 / 7.20`** | `83% (3.37)` | `6,518` / `79.5%` | `10,504` | `431 / 2,782` | **`9,602`** | `36→37 / 56.5°C` | `e42eccbb66ec` |
| C11 palindrome `39+64` (`V35_zipf_12g`) | `arm14 + v37` `mtp d=5 sl` | `9.8` (`3.98 s`) | `9.8` (`14.2`) | `4.64 / 6.72` | `73% (4.27)` | `6,518` / `77.7%` | `10,843` | `435 / 2,832` | `10,170` | `37.0 / 58.0°C` | `e42eccbb66ec` |
| C11 palindrome `39+64` (`V35_zipf_12g`) | `arm14 + v37` `df2 d=4 sl` | `9.6` (`4.05 s`) | `8.6` (`14.9`) | `4.07 / 7.05` | **`86% (4.00)`** | `6,518` / `82.1%` | `9,196` | **`425 / 2,720`** | `11,212` | `37.0 / 55.3°C` | `e42eccbb66ec` |
| C11 palindrome `39+64` (`V3_bal_11g`) | `arm14 + v37` `mtp d=3 sl` | `9.6` (`4.04 s`) | **`10.1`** (**`15.2`**) | `4.78 / 7.20` | `83% (3.37)` | **`7,010`** / `83.6%` | `10,354` | `526 / 2,843` | `9,929` | `37.0 / 54.2°C` | `369054f444a3` |
| C11 palindrome `39+64` (`V3_iq_13g` ★★) | `arm14 + v37` `mtp d=3 sl` | `9.3` (`4.21 s`) | `8.4` (**`16.5`**) | `3.98 / `**`7.81`** | **`87% (3.37)`** | **`5,866`** / `73.7%` | `12,734` | `444 / 3,186` | `11,407` | `37.0 / 53.4°C` | `5f8117a6aeb2` |
| Long prompt `378+32 c64` (`V35_zipf_12g`) | `arm11 + v35` `off` | `5.7` (`66.84 s`) | `6.9` (`11.5`) | `3.27 / 5.45` | `off` | `5,902` / `68.0%` | `16,418` | `2,732 / 47,844` | `71,011` | `36.0 / 55.3°C` | `c9365bb86f23` |
| Long prompt `378+32 c64` (`V35_zipf_12g`) | `arm13 + v37` `off LM=0` | `9.0` (`42.21 s`) | `7.3` (`10.5`) | `3.46 / 4.97` | `off` | `6,518` / `83.2%` | `11,486` | `1,832 / 24,049` | `46,106` | `36→37 / 54.2°C` | `2818a7c2a3a0` |
| Long prompt `378+32 c64` (`V35_zipf_12g`) | `arm13 + v37` `off LM=1` | `8.9` (`42.31 s`) | `7.1` (`10.8`) | `3.36 / 5.11` | `off` | `6,518` / `87.5%` | `10,255` | `3,370 / 22,505` | `46,178` | `37.0 / 56.1°C` | **`2818a7c2a3a0`** |
| Long prompt `378+32 c64` (`V35_zipf_12g`) | **`arm14 + v37` `off LM=0`** | **`9.8`** (`38.52 s`) | **`9.5`** (`12.5`) | **`4.50 / 5.92`** | `off` | `6,518` / `82.0%` | `11,826` | **`1,507 / 19,793`** | **`41,391`** | `37.0 / 56.9°C` | `c1ea2ec66128` |
| Long prompt `378+32 c64` (`V35_zipf_12g`) | `arm14 + v37` `off LM=1` | `9.7` (`38.98 s`) | `6.8` (`12.1`) | `3.22 / 5.73` | `off` | `6,518` / **`87.2%`** | **`10,336`** | `2,756 / 18,428` | `43,031` | `37.0 / 53.8°C` | **`c1ea2ec66128`** |
| Long prompt `378+16 c64` (`V3_max_17g` ★★★) | `arm13 + v37` `off LM=0 / 1` | `8.7 / 8.4` | `5.4 / 5.7` (`13.5 / 13.9`) | `2.56 / 2.70` | `off` | `4,418` / `58.1→`**`67.7%`** | `25,009→`**`20,876`** | `27,341 / 27,493` | `45,808 / 47,255` | `37.0 / 54.9°C` | **`30579f7cca43`** |
| Vision `384×256` (`7G`, `V3_iq_13g`, preset `64`) | `arm13 + v37` **`auto`** | **`8.7`** (`10.37 s`) | `5.7` (`14.0`) | `2.70 / 6.63` | `off` | `3,632` / `44.4%` | `11,620` | `679 / 4,259` | `11,644` | `37.0 / 54.9°C` | **PASS 3/3** (`3.87 s` ViT) |

- **Promoted on-device active binaries (`SHA-256` verified):**
  - `/data/local/tmp/q4/libq4_dsp_skel.so` ← `dsp/build/arm14_silu_rocket.so` (`20d443583c258c24cd2923ad1aea67e6d3cda657dc9d7957e47989c2ee5d786f`, `0 DT_NEEDED`)
  - `/data/local/tmp/q4/q4-npu` ← `src/build/q4-npu-v37` (`acdb1fe0726c1a0b0d392cee615ae2e588ae77aaebf4b52df4c9ba5dcbcfa3eb`, exact 4 `NEEDED`)
  - Offline Quant v4 (`hw_quant/v4/`): clean-room `FITQ SyAv` (`t2/t2p5/t3/t4`) + `FWHT-{64,128,512}` spec (`SPEC_FITQ_V4.md`, mapping `V4_fitq_ram95g = 9.496 GiB` total `dma_buf`, `0%` UFS expert misses), `fitq_ref.h`, `fitq_syav_codecs.py`, and `colab_v4_fitq_pilot.py` verified at `max_u8_diff=0` across `65,536` weights (awaiting GPU runtime capacity for the real-tensor `L00/L15/L24/L36` Rule #1 gate).


### 15.2 `arm15_quant_rocket.so` Live Progression (Pure HVX FWHT-64 XOR Signs + `G=512` `vshuff(-2)` Packer + `G=64` Quantizer, `2,112 MHz` Stock)
- **Binary:** `dsp/build/arm15_quant_rocket.so` (`53f5aa4f7aec98af17b831179ff3217ed65f171763482ed904de966ce81ec706`, `452,352 B`, `0 DT_NEEDED`, `0` inner spills, `59` HW loops across `dsp/asm/*.S`).
- **Golden parity (`V3_bal_11g`, `tok1=760`):** `RC=0`, **`cos = 0.9999411`** vs `href_v3_bal11g_tok1` (`max = 0.15311` — tighter than `arm14`'s `0.9999398 / 0.19448`), `cos = 0.9948603` vs BF16 oracle, **`top1 = 2614`**, **`top5_match = 5/5`**, `nan = 0`, `inf = 0`, **`rollback_exact = true`**, **`rollback_max_abs_diff = 0`**. `G=512` `vshuff(-2)` packer also verified `MISM=0` on `hexagon-sim --mv81`.
- **Promoted on device (`31.0→33.0°C` batt, `51.9–54.6°C` SoC, `9.5G dma40`, `tokenizer.q4t`, `0` fallbacks):**

| Workload / Pack | Mode | `arm14` `write` (`zm`) | **`arm15` `read` / `write` (`zm`)** | `tok/s/GHz` (`w / zm`) | Spec (`AL`) | Hit % | `hc` / `moe` (ms) | `total` (ms) |
|---|---|---:|---|---:|---|---:|---:|---:|
| C11 palindrome `39+64` (`V35_zipf_12g`) | `off` | `9.8` (`11.8`) | `10.2` / `8.9` (`11.9`) | `4.21 / 5.63` | `off (1.00)` | **`90.9%`** | `974 / 3,670` | `10,726` |
| C11 palindrome `39+64` (`V35_zipf_12g`) | `mtp d=1 sl` | `10.4` (`13.8`) | `9.6` / **`10.7`** (`15.0`) | `5.07 / 7.10` | **`97% (1.94)`** | `83.7%` | `917 / 3,347` | `9,601` |
| C11 palindrome `39+64` (`V35_zipf_12g`) | **`mtp d=3 sl`** | `10.6` (`15.2`) | `9.8` / **`11.4`** (**`16.0`**) | **`5.40 / 7.58`** | `87% (3.37)` | `80.8%` | **`864 / 3,164`** | **`9,286`** |
| C11 palindrome `39+64` (`V35_zipf_12g`) | `df2 d=4 sl` | `8.6` (`14.9`) | **`10.3`** / **`9.8`** (**`16.2`**) | `4.64 / 7.67` | **`88% (4.27)`** | `82.0%` | `870 / `**`3,075`** | `10,067` |
| C11 palindrome `39+64` (`V3_bal_11g`) | **`mtp d=3 sl`** | `10.1` (`15.2`) | `9.7` / **`11.3`** (**`15.9`**) | **`5.35 / 7.53`** | `85% (3.37)` | `83.1%` | `860 / 3,249` | `9,344` |
| C11 palindrome `39+64` (`V3_iq_13g` ★★) | **`mtp d=3 sl`** | `8.4` (`16.5`) | `9.6` / **`9.8`** (**`16.9`**) | `4.64 / `**`8.00`** | `87% (3.37)` | `74.7%` | **`854`** / `3,469` | `10,265` |
| C11 palindrome `39+64` (`V3_max_17g` ★★★) | `mtp d=3 sl` | `—` | `9.0` / **`6.8`** (**`14.6`**) | `3.22 / 6.91` | `70% (2.91)` | `65.3%` | `916 / 4,415` | `13,374` |
| Long prompt `378+32 c64` (`V35_zipf_12g`) | `off LM=0` | `9.5` (`12.5`) | **`9.8`** / **`9.5`** (`12.4`) | `4.50 / 5.87` | `off` | `82.8%` | `3,949 / `**`20,998`** | **`41,248`** |


### 15.3 `q4-npu-v38` ARMv8.2-A `sdot` (`vdotq_s32`) 27L ViT Acceleration (`26.0°C` Batt)
- **Binary:** `src/build/q4-npu-v38` (`537,328 B`, `a4a870efc72e9d205f298e07a2ce2a179847e0f90a6fd57d3eef70ffa9a88d16`, promoted to `/data/local/tmp/q4/q4-npu`; `q4-npu-v37` preserved immutable on host and device). Built cleanly with `0` warnings, `340/340` unit tests passed, exact `4 NEEDED`, `RUNPATH=[/vendor/lib64]`, and **`50` `sdot` instructions** in `vision_enc.c.o`.
- **Change (`src/vision_enc.c`):** Added per-call symmetric per-32 `Q8_0` activation quantization (zero-padding tail lanes for `K = 4304 = 134*32 + 16`) + register-resident `4-row × 4-token` `vdotq_s32` micro-kernel (`512` int8 MACs/iter, `21/32` NEON regs, `0` spills, `0 B` persistent RAM, hardware `vcvt_f32_f16` 4-way scale unpack) + `tanhf` GELU.
- **Back-to-back standalone `--vision-dump-emb` A/B (`qwen4_vision_q8.q4v`, warm pagecache, idle screen-off governor `cpu0=384–537 MHz` / `cpu6=768 MHz`, `26.0°C` batt):**

| Image / Preset | Grid (`M` toks) | `v37` (FP32 widen) | `v38` (`4×4` `sdot`) | Speedup | Cosine Parity (`0` NaN/Inf) |
|---|---|---:|---:|---:|---|
| `golden_224.png` (`min_pixels=0`) | `7×7` (`49`) | `7,940.6 ms` | **`2,409.6 ms`** | **`3.30×`** | `0.9985577` vs golden (`0.9987806` vs `v37`) |
| `shapes_384x256.png` `--vision-preset 64` | `6×9` (`54`) | `9,113.1 ms` | **`2,709.3 ms`** | **`3.36×`** | `0.9956947` vs `v37` |
| `shapes_384x256.png` `--vision-preset 128` | `8×12` (`96`) | `16,571.4 ms` | **`6,105.7 ms`** | **`2.71×`** | `0.9993877` vs `v37` |

- **End-to-end multimodal sanity check (`qwen4_rm11_V3_iq_13g.q4rm`, `7 GiB`, `shapes_384x256.png --vision-preset 64`, `--spec off`, `--thinking-budget 1`, `26.0→26.0°C` batt, `42.3°C` SoC, `VmRSS: 25 MB`):** `read: 7.2 tok/s (88 tok, 12.30 s)`, `write: 7.4 tok/s (12.2 zero-miss)` — output: `Red square`, `Blue circle`, `Green rectangle` (**PASS 3/3**).

---

## 16. Addendum — Unified Wave 1 + Wave 2 Release (`arm19b_w2_full_v81.so` + `q4-npu-v42`, `30` Integrated PRs + Issue `#81`, `20.3 tok/s` Zero-Miss, `421 ms` 27L ViT, `4.17×` Wi-Fi Push)

- **Artifacts verified on live `SM8850` silicon (stock `2,112 MHz` HVX, `0` fallbacks):**
  - **DSP Skeleton (`dsp/build/arm19b_w2_full_v81.so`, `599,392 B`, `SHA-256: a280aea748f90874265a2ffad2dca99398de062f2df74b1ded6e12a71aba741f`):** Integrates all `24` DSP PRs (`15` in `arm18` + `9` in `arm19`) plus Issue `#81`'s 2 QSA KV fixes (`v_center` direct streaming + `0x0F0F0F0F` nibble mask). All `6/6` offline gates PASS: `0 DT_NEEDED`, `0` inner spills, `banned_ieee = 0`, `--strict-qf32-phi` PASS, `q4_qsa_layer_forward` stack trimmed **`8,320 B → 512 B` (`16.25×`)**, real Hexagon v81 ISA E2E simulator parity `cos = 1.00000000, mae = 1.05e-7`. Fixes `arm19`'s `cpw = 1366` L1D/HVX coherency race (`cpw` rounded to `128`, unlocking `can_l2 = 1` for `nw = 6`), restores per-row `.sf` normalization across GDN/QSA/conv1d4/PLE, and slices `op=10` `--ref-c` (`slice_us = 1.5 s`, `idle_exit_us = 250 ms`).
  - **Host Binary (`src/build/q4-npu-v42`, `575,128 B`, `SHA-256: f6a79ef1c7e9322d15ffe5907da9d923d46b672bd105a4354b246038b5ce45d0`):** Integrates all `6` Host PRs (`#12, #34, #36, #48, #70[cp], #80[cp]`), **`382/382` unit tests PASS**, exact `4 NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`), `160` ARM64 `smmla` (`i8mm`) instructions, `--draft-temp-scale`, `--draft-reach-min` (`exllamav3#641`), `prefix_cache` `df_ring_tags` persistence, pure condvar `vis_pool_t` (`0` `yield`), and Android 16 `dlopen` ADPF performance hints.

### 16.1 Live `SM8850` Parity, `FITQ 1.0` Silicon Test & Stock-Clock Throughput (`2,112 MHz`)

| Test / Workload | Engine + Host | `read` | `write` (`zero-miss`) | `tok/s/GHz` (`w / zm`) | Spec (`AL`) | Cache Hit / Notes |
|---|---|---:|---:|---:|---|---|
| `--ref-c` Golden (`V3_bal_11g`, `op=10`) | `arm19b` vs `arm17 --ref-c` | — | — | — | — | **`cos = 0.9999991`, `mae = 0.003986`, `5/5` exact top-5** *(op=11 scalar rollback replay still hits 10 s PD watchdog under `--ref-c`; fast mode passes 100%)* |
| Fast Golden (`V3_bal_11g`, `--verify-golden`) | `arm19b + v42` | — | — | — | — | **`[OK]`, `rollback_exact = true (max=0)`**, `cos = 0.99777` vs `arm17_fast`; **only** fast skeleton matching `--ref-c` on both `top1=13` and `top2=1275` |
| `FITQ 1.0` Silicon Harness (`L00`-replicated) | `arm19b + v42` | — | — | — | — | **`FITQ_EXIT = 0`, `dsp_prof = 3,112.2 ms` (`1.21×` vs `arm17` `3,753 ms`, `0` scalar fallbacks)** |
| `V3_bal_11g` (`P=512, D=64`, MTP) | `arm19b + v42` | **`8.82`** (`+37.8%` vs `arm17`) | **`11.32`** (**`14.28`**) | `5.36 / 6.76` | `mtp` (`2.21`) | `hit = 89.8%`, `+28.9% w / +32.2% zm` vs `arm17`, `+6.5% w / +7.4% zm` vs `arm19` |
| `V3_bal_11g` (`P=512, D=64`, DF2 + `LM=1` + `reach=0.1`) | `arm19b + v42` | **`8.92`** | **`9.94`** (**`11.74`**) | `4.71 / 5.56` | `77.8%` (`2.91`) | **`+87.5% w / +94.7% zm`** vs `arm17`, `UFS = 3,694.9 MB` |
| Real C11 Factorial (`V3_bal_11g + engram_bf16.q4e`, `7G`, `48t`, `Dozing`) | `arm19b + v42` `off` | `7.2` | `8.4` (`15.6`) | `3.98 / 7.39` | `off` (`1.00`) | `hit = 73.1%`, `UFS = 4,851.6 MB`, clean C recursive factorial |
| Real C11 Factorial (`V3_bal_11g + engram_bf16.q4e`, `7G`, `48t`, `Dozing`) | **`arm19b + v42` `dflash2`** | `7.1` | **`10.7`** (**`19.6`**) | **`5.07 / 9.28`** | **`80%` (`5.33`)** | `hit = 59.3%`, `UFS = 5,035.1 MB`, token-identical to `reach=0.1` & `mtp3` |
| Real C11 Factorial (`V3_bal_11g + engram_bf16.q4e`, `7G`, `48t`, `Dozing`) | **`arm19b + v42` `df2 + reach=0.1`** | `6.1` | `9.5` (**`20.3`**) | `4.50 / `**`9.61`** | **`80%` (`5.33`)** | **NEW ALL-TIME ZERO-MISS RECORD (`20.3 tok/s`, `9.61 tok/s/GHz`!)** |
| Real C11 Factorial (`V3_bal_11g + engram_bf16.q4e`, `7G`, `48t`, `Dozing`) | `arm19b + v42` `mtp d=3 sl` | `5.4` | `5.9` (`12.2`) | `2.79 / 5.78` | `74%` (`3.00`) | `hit = 66.0%`, `UFS = 5,429.2 MB`, token-identical to `dflash2` |
| E2E Multimodal (`V3_bal_11g + engram_bf16.q4e + shapes_384x256 p64`) | **`arm19b + v42` `mtp`** | **`9.5`** | **`11.0`** (**`18.3`**) | `5.21 / 8.66` | **`100%` (`2.50`)** | **3/3 PASS** (`red square, blue circle, green rectangle`) |

### 16.2 Vision ADPF Acceleration, Wi-Fi Turbo Pusher, Contention Normalization & `ENGRAM_PAGE4K_I8` Ceiling

- **27L `Q8_0` ViT Cold-Start (`q4-npu-v42`, `golden_224.png`):** Adding Android 16 `dlopen("libandroid.so")` ADPF hints alongside ARM64 `i8mm` (`24` `smmla`) + persistent condvar `vis_pool_t` (`#12`) + 4× query-tiled NEON attention (`#36`) cut cold-idle encode time from **`3,796.3 ms → 421.0 ms` (`9.02×` faster)** with **`V42_BIT_EXACT = TRUE`**.
- **Multi-Stream Wi-Fi Pusher (`tools/q4_fastrecv.c` + `tools/q4_fastpush.py`):** Compiled with NDK r29 (`11,320 B`, `libc.so`-only `DT_NEEDED = 1`, `8 MiB` `SO_RCVBUF`/`SO_SNDBUF`, `1 MiB` batched `pwrite`, auto-USB with immediate wireless TCP fallback, `17 ms` `READY` handshake). Live 200 MiB incompressible `urandom` SHA-256-verified Wi-Fi transfer: wireless `adb push` `6.1 MB/s` → `4` streams `16.98 MB/s` → `8` streams `23.22 MB/s` → `12` streams **`25.05 MB/s` (`4.11×`)** → `16` streams **`25.44 MB/s` (`4.17×`)**.
- **Daily-Driver Contention-Aware Normalizer (`tools/q4_bench_norm.py` + `tools/test_q4_bench_norm.py`):** `8/8` unit tests PASS (`0.054 s`); monitors unrooted Android 16 `mWakefulness`, Adreno `gpubusy`, isolated `other_cpu_pct`, per-cluster `cpufreq`, `ΔT`, `MemAvailable` (`lmkd` guard), and `pgmajfault`, classifies `IDLE` vs `CONTENDED`, and runs interleaved ABBA brackets. Live `SM8850` proof (`q4-npu-v42` 27L ViT while `Dozing`): raw clock-drift swing `3,001.5 → 2,606.6 ms` (`15.1%`, `0.71 → 0.85 GHz`) tightened to **`2.5%` normalized (`2,117.9` vs `2,227.1 ms·GHz`)** (`GPU = 0.0%`, `OtherCPU = 14.6%`, `MajFlt = 0`).
- **Hardware-Specific Quantized Engram Ceiling (`hw_quant/engram/engram_page4k_ref.h`, `pack_engram_page4k_i8.py`):** Exact `4,096 B` `Q4E2` super-page (`31 × 128 B` `int8` + `31 × 2 B` FP16 scales = `21.141 GB`, `-48.4%` flash vs `40.96 GB` BF16, `0%` `O_DIRECT` straddle, `1.91×` LRU = `486,296` rows in `64 MiB`). Verified `C11 == Python` (`max_abs = 0.0`, `gcc -std=c11 -Wall -Wextra -Werror` PASS), and real-data ceiling on **100,000 actual `Qwen4-35B-A3B` BF16 Engram rows**: **`mean_cos = 0.99997925` (`min_cos = 0.99993202`), `rel_l2 = 0.6467%`, `SQNR = 43.785 dB`, `0` NaN/Inf, `0` subnormals** (`min_nz = 48×` above `2^-14`). Compact Q4 variant (`10.57 GB`, `3.57×` LRU): `mean_cos = 0.995594, SQNR = 20.549 dB`.

---

## 17. Addendum — Wave 6 Pure-Engine Release (`arm23b_p12_loop_{v81,v79}` + `v50` 16 KB Play JNI / NEON Q4 Engram + Live Android 16 `untrusted_app` APK + 4-Code FITQ & `AlphaCentauri`)

### 17.1 Verified Artifact Manifest (`v0.3.0-arm23b`, Decoupled 3-Pillar Release)

- **Pure Engine Repository (`https://github.com/midhatn/harmony-hexagon-v81`):** `android/` is explicitly excluded and lives in the standalone Jetpack Compose app repository **`https://github.com/midhatn/harmony-android`** (`8599b13`, `Apache-2.0`, `25/25` unit tests PASS, 16 KB `zipalign -c -P 16 4` PASS), decoupled via SHA-256-pinned `ENGINE_VERSION.json` (`v0.3.0-arm23b`). Companion weights hub: **`https://huggingface.co/MidhatN/Qwen4-35B-A3B-HexagonV81`** *(upload held pending maintainer sign-off)*.

| Artifact | Size | SHA-256 | Static / Unit Verification Gate |
| :--- | ---: | :--- | :--- |
| `dsp/build/arm23b_p12_loop_v81.so` | `869,664 B` | `87de7c8076898227c71c21636ccd7f9d7178b481f4b8033530b3380a7a4b6887` | `0 DT_NEEDED`, `0` inner spills (`538` funcs / `182` HW loops), `MAX_ALLOCFRAME = 3,744 B`, `q4_qsa_layer_forward = 416 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS` |
| `dsp/build/arm23b_p12_loop_v79.so` *(Beta)* | `869,824 B` | `89382cf4fd26837485b71f43abf20163cf37f30f57f13055daaf27a790016ffb` | `V79_ELF_FLAGS = 0x79`, `0 DT_NEEDED`, `0` inner spills; offline `hexagon-sim --mv79` `test_kernels_sim_v79` + `test_fitq_sim_v79` `fails = 0`; fixed `v79` `argmax` NaN bug in `vcmp.gt.sf` under `#if __HEXAGON_ARCH__ < 81` (`0`-byte / `0`-cycle `v81` impact — `v81` SHA-256 bit-identical) |
| `src/build/libharmony_engine.so` (`v50` JNI + Sprint B) | `751,568 B` | `1461aee7a74008940aef990ecc0601c58725fffdf151849a832974e782edbc2b` | Play-compliant 16 KB `4/4 LOAD Align 0x4000`, ONLY 5 public NDK `DT_NEEDED` (`0` `libcdsprpc.so`, `0` `RUNPATH`), `EXPORTED_HARMONY_JNI_COUNT = 8` (incl. `nativeProbeNpuFastRpc`), `TOTAL_JNI_SMMLA = 160` isolated *(replaces `v50` pre-Sprint-B `2414b323...` verified in §17.3 APK run)* |
| `src/build/q4-npu` (`v50` CLI + Sprint B) | `765,088 B` | `6ce2ad33f94b6d49911a1604e904f6b33d2b79bc1b86235e1e108cb77ede001b` | Exact `4 NEEDED`, `RUNPATH=[/vendor/lib64]`, **`705/705` host unit tests PASS** (incl. `/v1/chat/completions` `thinking_budget`, `enable_thinking`, `loop_guard`, `vision_max_pixels`/`vision_max_tokens`), `160` ARM64 `smmla` |

### 17.2 Live `SM8850` Silicon (`2,112 MHz` Stock, `V4_fitq_10g_base`, `dma40`, `0` Fallbacks, OceanZ DFlash2)

| Metric / Component | Baseline | Wave-6 Verified (`arm23b` / `arm23a` fix) | Speedup / Delta | Notes / Provenance |
| :--- | ---: | ---: | ---: | :--- |
| **`ple` (Deep-HMX `BF16` & `HVX_P12_BF16`)** | `16,541 ms` | **`481 ms`** | **`34.4×`** | Thread-9 scaled-FP16 Deep-HMX (`arm23b`); offline 1T sim `27.75×` / `22.89×`, `cos = 1.0000000 / 0.9999999` |
| **`router`** | `3,078 ms` | **`722 ms`** | **`4.3×`** | Live `SM8850` (`arm23b`) |
| **`hc` (32-ch L1D/VTCM-tiled fused mHC)** | `8,376 ms` | **`6,196 ms`** | **`−26.0%`** | Eliminates `320 MiB` DRAM bounce per 64-tok chunk (`arm23b`) |
| **`moe_hit` (`V4` vs `V3`, `P=512+2000`)** | `14,966.7 ms` | **`7,813.8 ms`** | **`1.92×`** | `moe_fused.c` FITQ `dma40` / `ref_count` fix (`arm23a`/`arm23b`, `0` `rc=-8`) |
| **`mtp` (`V4` vs `V3`, `P=512+2000`)** | `11,640.5 ms` | **`5,027.2 ms`** | **`2.32×`** | `V4_fitq_10g_base` vs `V3` (`0` `rc=-8`) |
| **UFS Cold Reads (`V4` vs `V3`, `P=512+2000`)** | `25.7 GB` | **`7.4 GB`** | **`3.5×` less** | High RAM residency on `V4_fitq_10g_base` |
| **Prefill `P=512` (OceanZ DFlash2, `arm23b`)** | — | **`66.0 tok/s`** | **`31.25 tok/s/GHz`** | Live `SM8850` stock `2,112 MHz` |
| **Prefill `P=2000` (OceanZ DFlash2, `arm23b`)** | — | **`54.8 tok/s`** | **`25.95 tok/s/GHz`** | Live `SM8850` stock `2,112 MHz` |
| **Negative Result (`NG-PERF-GDN-HMX-SERIAL`)** | `7,882.4 ms` (`arm22a` 8T `bt32_hvx`) | `10,713.1 ms` (`arm23a` 1T HMX queue) | **`+36%` slower (REVERTED)** | Won `1.36×` in 1T sim but regressed `7.88 s → 10.71 s` on live 8T `SM8850` (`V3_bal_11g`; `12,888.4 ms` on `V4`). `arm23b` restored lock-free 8T `bt32_hvx` default (gated HMX queue behind opt-in debug bit `1u << 30`). |

### 17.3 Live Android 16 `untrusted_app` APK Verification (`midhatn/harmony-android` `8599b13`)

- **Test Suite:** Live unrooted Android 16 `untrusted_app` APK instrumentation (`OK 2/2`, `11.6 s`) running `arm23b_p12_loop_v81.so` + `v50` `libharmony_engine.so` + `V4_fitq_10g_base` on `SM8850` (`2,112 MHz` stock):
  - **Prefill (`read`):** **`29.58 tok/s`**
  - **Zero-Miss Decode (`zero_miss`):** **`24.01 tok/s` (`11.37 tok/s/GHz`)**
  - **Speculative Acceptance & Cache Hit:** **`88.9%` MTP accept**, **`90.15%` warm hit**
  - **Physical Memory Guard:** **`mem_total = 15,235 MB`** cleanly isolated from **`12,288 MB`** OEM virtual swap (`SwapTotal`)

### 17.4 Bare-Metal AArch64 NEON `ENGRAM_PAGE4K_Q4` (`src/engram_neon.S`)

- **Format & Symbol:** `Q4_QT_ENGRAM_P4K_Q4_LLOYD = 71` (`10.57 GB`, `62` rows per `4,096 B` super-page, `0%` `O_DIRECT` straddle), `q4_engram_q4_lloyd_row_to_fp32_neon`:
  - **Instruction Profile:** **`67` instructions**, `4` pre-scale `fmul`, **`0` inner `fmul`**, `8` 4-register `tbl`, **`0` stack spills**, `0` callee-save registers.
  - **Accuracy & LRU Capacity:** **`0-ULP` bit-exact** (including non-FTZ subnormal FP16), **`906,876` cached Q4 rows in `64 MiB` (`1.865×` denser** than `486,296` `I8` rows).

### 17.5 Offline GPU Quantization Champions (`A100` 4-Code `{t2, t2p5, t3, t4}` & Blackwell `G4` `AlphaCentauri`)

*Measured strictly offline on real `Qwen4-35B-A3B` BF16 teacher checkpoints (not live silicon numbers):*

| Evaluation | Configuration | Size / Delta | Equal-Domain Macro KL | Pooled KL | Top-1 Agree | Domain / Distillation Breakdown |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`A100` 4-Code Champion** *(pre-AlphaCentauri base)* | `FITQ32` `{t2: 16,141, t2p5: 3,476, t3: 840, t4: 637}` | `10.54 GiB` (`10.28 GiB` w/ `p12`) | **`0.11002`** | **`0.14998`** | **`89.81%`** | **`Code 94.3%`**, **`Agentic 94.4%`**, **`Parallel Tools 97.8%`**, `+1.95%` PPL; beats 3-code `{t2, t4}` base (`0.1152 / 0.1574`) across every metric *(Wave-7 `arm24a` `t2p5`/`t3` HVX ASM in progress)* |
| **Blackwell `G4` `AlphaCentauri` Distillation** | `+0 B` RAM distillation on `V4` | `+0 B` RAM | **`−6.06%` `val_fwd`** | **`−6.78%` `val_rev`** | — | **`−21.6%` `hc_flips`** at zero runtime memory overhead |

---

## 18. Addendum — Wave 7 (`v0.4.0-arm24a` 4-Code FITQ `v81`/`v79` + Real-Data `A100` `16×2048` 40-Layer Engram Ceiling)

### 18.1 Wave-7 4-Code DSP Skeletons (`arm24a_fitq4code_{v81,v79}.so`, Offline Simulator & Static Audit)

- **Standalone Android Companion:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) updated to **`cb71425`** (green CI, `25/25` unit tests PASS, 1-tap `Compact (~21 GB)` Q4 vs `Max Intel (~32 GB)` INT8 Engram onboarding, moving `ENGINE_VERSION.json` to **`v0.4.0-arm24a`**).

| Artifact | Size | SHA-256 | Static / Host-Ref / Offline `hexagon-sim` Gate (NOT Live Silicon) |
| :--- | ---: | :--- | :--- |
| `dsp/build/arm24a_fitq4code_v81.so` | `894,496 B` | `a74b864f695cd678a176bdf8d9feb2b290eeb3663bbc36ed0dc0ab149874df2e` | `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, ELF `0x81`, **`192` HW loops / `0` inner spills / `0` calls / `banned_ieee = 0`**, `MAX_ALLOCFRAME = 3,744 B`, `q4_qsa_layer_forward = 416 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `test_golden_host --unit-only`: `total_fails = 0` (`8T` & `1T`, `worst_cos = 1.0000000`, `max_abs = 0.0`), `hexagon-sim --mv81`: **`fails = 0`** |
| `dsp/build/arm24a_fitq4code_v79.so` *(Beta)* | `894,656 B` | `39ca05a3982b85f4d33760477592782672abbd9abe2d4fe368239dad36f77737` | `0 DT_NEEDED`, ELF `0x79`, **`192` HW loops / `0` inner spills / `0` calls / `banned_ieee = 0`**, `MAX_ALLOCFRAME = 3,744 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `hexagon-sim --mv79`: **`fails = 0`** |

- **Zero Scalar Fallbacks Across ALL 4 FITQ Codes `{t2, t2p5, t3, t4}` (Offline 1T `hexagon-sim`, `mism = 0`):**
  - **`hexagon-sim --mv81`:** `t2p5` (`kS=10`, `2,560 B/FITQ32`): **`10.94 pcyc/128w` (`k1`) / `6.29` (`k2`) / `3.91` (`k4`)**; `t3` (`kS=12`, `3,072 B/FITQ32`): **`10.94` (`k1`) / `6.29` (`k2`) / `3.90` (`k4`)** — **`1.55×` faster than `t4` (`16.98`) at `k1` and `1.28×` faster at `k2/k4`** (ref same run: `t2` `7.94 / 3.15`, `t4` `16.98 / 8.07 / 5.01`; E2E 5 configs × `nt=1,2,4` `cos_fp32 = 0.99988..1.0000000`).
  - **`hexagon-sim --mv79`:** `t2p5` & `t3`: **`14.59 pcyc/128w` (`k1`) / `8.38` (`k2`) / `5.21` (`k4`)**, `mism = 0` (ref same run: `t2` `10.59 / 4.21`, `t4` `22.65 / 10.76 / 6.68`).

### 18.2 Real-Data `A100` `16×2048` 40-Layer Engram Ceiling (`18,809` Scored Tokens, `524K` Active Real Rows)

*Measured offline on real `Qwen4-35B-A3B` BF16 40-layer logits (`16×2048` prompts, `18,809` scored tokens, `524K` active real Engram rows):*

| Engram Format (`Q4E2` 4K Super-Page) | Exact Disk Size | Rel L2 | SQNR | Macro KL | Pooled KL | Top-1 Agree | HC Flips | `64 MiB` CLOCK Cache & Role |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`ENGRAM_PAGE4K_I8`** (`engram_page4k_i8.q4e2`) | `21.14 GB` | **`0.64%`** | **`43.9 dB`** | **`0.0104`** | **`0.0131`** | **`96.02%`** | `4 / 11,573` | `486,296` rows — **Max Intelligence** (`−0.0047` Macro / `−0.0061` Pooled KL, `+0.53 pp` Top-1 over Q4; `~32 GB` total app bundle) |
| **`ENGRAM_PAGE4K_Q4`** (`engram_page4k_q4.q4e2`, empirical `Lloyd-4`) | `10.57 GB` (`10,570,530,816 B`) | `9.32%` | `20.6 dB` | **`0.0151`** | **`0.0192`** | **`95.49%`** | **`3 / 11,573`** | **`906,876` rows (`1.87×` denser)** — **Compact / 2× Faster Download** (`payload_sha256 5e228f88...`, `gcc:PASS max_abs = 0.0`, `~21 GB` total app bundle) |

---

## 19. Addendum — Wave 8 Live `SM8850` Verification (`arm25a_wave8_{v81,v79}.so`) & Published Releases (`v0.4.0-arm24a` / Android `v0.1.0`)

### 19.1 Published GitHub Releases & Verified Wave-8 Artifacts (`0` FastRPC IDL Changes)

- **Published Pure-Engine Release:** [`midhatn/harmony-hexagon-v81`](https://github.com/midhatn/harmony-hexagon-v81) commit **`7e95f09`** / release **`v0.4.0-arm24a`** (all 5 verified binaries live).
- **Published Standalone Android Release:** [`midhatn/harmony-android`](https://github.com/midhatn/harmony-android) commit **`bdaf59c`** / release **`v0.1.0`** (sideload APKs + Play `.aab` verified end-to-end via live zero-SDK GitHub Release fetch against `v0.4.0-arm24a`, `25/25` dual-flavor unit tests, 16 KB `zipalign -c -P 16 4` PASS).
- **Wave-8 Roofline Blueprint:** [`docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md`](../docs/specs/WAVE8_ROOFLINE_CEILING_AUDIT.md) (all 4 `GO (P0/P1)` zero-ABI, zero-extra-RAM optimizations implemented: `mtp` `K=64` batched catchup, unified `hc` overhaul [8T `q4_hc_write`, `k2`/`k4` `w_up`, `super_pairs 4→16`, pure-HVX `fill_i8_bias`], zero-L2-thrash `uDMA srcbypass=1` 3-slot VTCM `q4_deltanet_commit`, and 100% lock-free 8T `gdn` [vectorized `W6`/`W4` scatter + shared `act_crot` + `.qf32` `bt32_hvx` + Split VTCM `wy_scratch`]; all `NO-GO`s untouched).

| Artifact | Size | SHA-256 | Static / Host-Ref / Offline `hexagon-sim` Verification Gate |
| :--- | ---: | :--- | :--- |
| `dsp/build/arm25a_wave8_v81.so` | `915,744 B` | `f568cb3e569395b8981b0a7ce8418dbe6f4c8504e6a0ad24027225e9998e998c` | `e_flags = 0x81`, `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, **`195` HW loops / `0` spills / `0` calls / `banned_ieee = 0`**, `MAX_ALLOCFRAME = 3,744 B`, `q4_qsa_layer_forward = 416 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `test_golden_host fails = 0`, `hexagon-sim --mv81 fails = 0` |
| `dsp/build/arm25a_wave8_v79.so` *(Beta)* | `915,904 B` | `369d99ff1ffd531bf84368295b4ea9d100e0cc98d8c479c37ab0b2dd60c05ba4` | `e_flags = 0x79`, `0 DT_NEEDED`, `SONAME=[libq4_dsp_skel.so]`, **`195` HW loops / `0` spills / `0` calls / `banned_ieee = 0`**, `MAX_ALLOCFRAME = 3,744 B`, `PURE_HMX_AUDIT_6_OF_6 = PASS`, `hexagon-sim --mv79 fails = 0` |

### 19.2 Offline 1T `hexagon-sim --mv81` Kernel A/B (`fails = 0`, `0-bit`/`0-ULP` Parity — NOT Live Silicon)

| Microkernel | Baseline (`pcyc`) | Wave-8 `arm25a` (`pcyc`) | Speedup | Parity / Notes |
| :--- | ---: | ---: | ---: | :--- |
| `fill_i8_bias(32g)` | `9,165` | **`3,003`** | **`3.05×`** | `0-bit` diff (`--mv79`: `12,220 → 4,004`, `3.05×`) |
| `W6_scat` (`q4_hvx_unpack_scatter_w6_s8_32x512_v81`) | `10,230` | **`1,461`** | **`7.00×`** | `0-byte` diff (`--mv79`: `13,640 → 1,948`, `7.00×`) |
| `W4_scat` (`q4_hvx_unpack_scatter_w4_s8_32x256_v81`) | `5,325` | **`540`** | **`9.86×`** | `0-byte` diff (`--mv79`: `7,100 → 720`, `9.86×`) |
| `k256 Q8` (`4×1` vs `k4`) | `3,009` | **`2,364`** (`k2 = 1,248`) | **`1.27×`** | `0-ULP` + `4×` fewer weight/scale loads (`--mv79`: `4,012 → 3,152`) |
| `bt32_hvx .qf32` `gemm8x128` | `24,912` | **`18,636`** | **`1.34×`** | `NG-ISA-11` / `--strict-qf32-phi` PASS (`--mv79`: `33,216 → 24,848`) |
| `bt32_hvx .qf32` `rank8x128` | `40,200` | **`22,425`** | **`1.79×`** | `NG-ISA-11` / `--strict-qf32-phi` PASS (`--mv79`: `53,600 → 29,900`) |

### 19.3 LIVE `SM8850` Paired A/B Silicon Results (`2,112 MHz` Stock, `q4-npu-v52`, `V4_fitq_10g_base.q4rm` + `engram_page4k_i8.q4e2`, `chunk=64`, `0` Scalar Fallbacks, `loop_rc=0x0`)

- **Strict Parity Check:** Exact greedy output `<think> 391 </think> 391` and exact speculative acceptance rate parity across both speculative modes (`76.00%` / `84.78%` for `--spec mtp`; `29.79%` / `37.50%` for OceanZ `--spec dflash2`).

| Spec Mode & Metric | Baseline (`arm23b`/`arm24a`) | **Wave-8 `arm25a_wave8_v81.so`** | Live Speedup / Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`--spec mtp`: `dsp_prof total` (`P=512, 2000`, `D=64`)** | `71,116.1 ms` | **`55,594.7 ms`** | **`1.28×` (`−15.52 s`)** | Exact `76.00%` / `84.78%` MTP accept |
| **`--spec mtp`: `gdn`** | `15,947.7 ms` | **`9,962.2 ms`** | **`1.60×` (`−5.99 s`)** | Lock-free 8T `bt32_hvx` + vectorized scatter + uDMA commit |
| **`--spec mtp`: `mtp` (`blk.40`)** | `7,736.1 ms` | **`3,344.5 ms`** | **`2.31×` (`−4.39 s`)** | `K=64` batched catchup (`161.3 → 10.3 GB` DDR) |
| **`--spec mtp`: `hmx`** | `10,921.4 ms` | **`7,405.3 ms`** | **`1.48×` (`−3.52 s`)** | `super_pairs 4→16` + pure-HVX `fill_i8_bias` + shared `act_crot` |
| **`--spec mtp`: `hc`** | `8,844.0 ms` | **`7,641.0 ms`** | **`1.16×` (`−1.20 s`)** | 8T `q4_hc_write` + `k2`/`k4` `w_up` |
| **`--spec mtp`: `P=512` Prefill (`read`)** | `41.81 tok/s` | **`56.84 tok/s`** | **`+36.0%`** | `26.91 tok/s/GHz` @ stock `2,112 MHz` |
| **`--spec mtp`: `P=2000` Prefill (`read`)** | `42.16 tok/s` | **`53.99 tok/s`** | **`+28.1%` (`−10.40 s`)** | `25.56 tok/s/GHz` @ stock `2,112 MHz` |
| **`--spec mtp`: `P=512` Zero-Miss Decode** | `13.44 tok/s` | **`15.35 tok/s`** | **`+14.2%`** | `7.27 tok/s/GHz` |
| **`--spec mtp`: `P=2000` Zero-Miss / Wall Decode** | `12.52` / `8.94 tok/s` | **`14.61` / `11.55 tok/s`** | **`+16.7%` zm / `+29.2%` wall** | Exact MTP acceptance parity |
| **`--spec dflash2` (OceanZ): `dsp_prof total` (`P=512, 2000`, `D=64`)** | `68,911.1 ms` | **`63,294.0 ms`** | **`1.09×` (`−5.62 s`)** | Exact `29.79%` / `37.50%` DF2 accept |
| **`--spec dflash2`: `gdn` / `hmx`** | `15,394.6` / `10,065.4 ms` | **`11,289.2` / `7,327.8 ms`** | **`1.36×` `gdn` / `1.37×` `hmx`** | Same zero-serialization 8T GDN win |
| **`--spec dflash2`: `P=2000` Prefill (`read`)** | `46.51 tok/s` | **`53.23 tok/s`** | **`+14.4%` (`−5.43 s`)** | `25.20 tok/s/GHz` @ stock `2,112 MHz` |
| **`--spec dflash2`: `38-tok` Smoke Zero-Miss Decode** | `14.3 tok/s` | **`17.1 tok/s`** | **`+19.6%`** | `8.10 tok/s/GHz` |


---

## 20. Wave-11B (`v0.6.0-arm29a`) Live `SM8850` World Record & Full V1.1 Acceptance Suite (`2026-12-14`)

### 20.1 Audited V1.1 Release Binary Registry (`v0.6.0-arm29a`)

| Artifact | Target | Bytes | ELF / ABI Gates | SHA-256 |
|---|---|---:|---|---|
| `arm29a_wave11b_v81.so` | Hexagon `v81` (`SM8850`) | `1,013,696` | `e_flags=0x81`, `0 DT_NEEDED`, `0` inner spills/calls, `qsa=448 B`, `MAX_ALLOCFRAME=3,648 B`, `PURE_HMX 6/6 + BS_S2 2/2 PASS` | `b61d929f30344e988ccd7fd7beccecf71c14578677ad7a48bc48388a6397aaea` |
| `arm29a_wave11b_v79.so` | Hexagon `v79` (`SM8750` Beta) | `1,001,472` | `e_flags=0x79`, `0 DT_NEEDED`, `hexagon-sim --mv79 fails=0`, `PURE_HMX 6/6 + BS_S2 2/2 PASS` | `3844049ad18314a44c021f19cbf30d75d69968095ac9c20f6c96aa5798427816` |
| `libharmony_engine.so` | Android 16 ARM64 Play JNI | `1,165,744` | 4× `LOAD 0x4000` (16 KB), 5 public NDK `NEEDED`, `JNI_EXPORT_COUNT=8`, default `K=128, gpu=55%` | `fe6fc9147cd8a351a04ba2d9e64cb122863661d9a0c40f1951c239b80c1b2506` |
| `q4-npu` | Android / Termux ARM64 CLI | `1,178,624` | 4 `NEEDED` (`0` `libvulkan.so`), `814/814` host unit tests PASS, `0` warnings | `1868d67630bca58dcc7b73e44b55e1e64b80ea4d93654aa901661ca55ddc9635` |

### 20.2 Live `SM8850` Stock-Clock (`2,112 MHz`) Prefill & Decode World Record (`V4_fitq_10g_ac.q4rm` + `engram_page4k_q4.q4e2`, `ram=9600`, `dmabuf_sync=on`, `mWakefulness=Awake`, `0` Scalar Fallbacks)

| Configuration (`arm29a_wave11b` + `q4-npu-v66`) | `P=512` Prefill | `P=2000` Prefill | `dsp_prof total` | `qsa` (`BS-S2`) | `gdn` | `shared` | `hmx` | `moe_hit + wait` | Decode (`write` / `zm`, `AL`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *Prior `v0.5.0-arm27b` (`K=64`, `gpu=55%`, cool)* | *`77.61` (`80.80`)* | *`83.97` (`84.72`)* | *`37,006.5 ms`* | *`7,481.3 ms`* | *`7,579.4 ms`* | *`1,090.5 ms`* | *`4,865.2 ms`* | *`8,437.7 ms`* | *`17.66` / `20.82` (`MTP`)* |
| `K=128`, `gpu=0%` (Solo Hexagon `v81` NPU) | `77.37 tok/s` | **`105.63 tok/s`** (`18.93 s`) | `32,651.4 ms` | `2,521.5 ms` | `7,841.4 ms` | `682.3 ms` | `4,287.0 ms` | `9,538.8 ms` | `16.70` / `18.64` (`MTP 2.56`) |
| `K=64`, `gpu=55%` (Co-Exec Vulkan 1.4) | `81.77 tok/s` | **`106.09 tok/s`** (`18.85 s`) | `31,757.8 ms` | `2,605.4 ms` | `7,727.4 ms` | `777.9 ms` | `5,040.0 ms` | `8,148.6 ms` | `17.90` / `19.39` (`MTP 2.56`) |
| `K=128`, `gpu=45%` (Co-Exec Vulkan 1.4) | `82.33 tok/s` | **`112.53 tok/s`** (`17.77 s`) | `30,883.3 ms` | `2,513.6 ms` | `7,784.0 ms` | `676.7 ms` | `4,304.4 ms` | `7,386.0 ms` | `17.25` / **`20.96`** (`MTP 2.67`) |
| **`K=128`, `gpu=55%` (Co-Exec Vulkan 1.4 — #1 Record)** | **`81.39 tok/s`** | **`114.48 tok/s`** (**`17.47 s`**) | **`30,572.5 ms`** | **`2,522.2 ms` (`2.97×`)** | `7,825.5 ms` | **`680.2 ms` (`1.60×`)** | **`4,306.6 ms`** | **`7,375.4 ms`** | `17.42` / `18.97` (`MTP 2.67, 88.9%`) |
| **`K=128`, `gpu=55%` + `DFlash2` (`draft-n=3`)** | **`83.09 tok/s`** | **`111.90 tok/s`** (`17.87 s`) | `30,712.9 ms` | `2,622.1 ms` | `7,908.6 ms` | `685.4 ms` | `4,284.0 ms` | `7,632.6 ms` | `17.93` / `20.47` (`DF2 AL=4.92`, `0` GPU decode calls) |

### 20.3 Live Functional, Prefix-Cache, Overlay, and Rule #1 Hardware Gates

- **Controlled Logit Parity (`gpu=0%` vs `gpu=55%` & `BS-S2` vs HVX QSA):**
  - `arm29a gpu=0%` vs `arm29a gpu=55%`: **`cos = 1.00000000`, `max_abs = 0.0000e+00`** at both `K=64` and `K=128` (Vulkan GPU peel bit-exact!).
  - `arm29a` `BS-S2` HMX QSA vs `arm27b`/`arm28a` HVX QSA (`248,320` logits after 40 MoE layers): `KL = 0.0109` (`K=64`), `KL = 0.0220` (`K=128`, `5/5` exact top-5 match).
- **Long-Context Dense & Sparse `BS-S2` Needle-in-a-Haystack:**
  - `needle_1780` (`1,802` tok, dense `<=2048`, `95.5 tok/s` cold): exact **`COBALT-FALCON-7492`** + `sam-skip-df2` (`2` skips).
  - `needle_2600` (`2,753` tok, sparse `4KVP` `>2048`, `86.4 tok/s` cold): exact **`Entry #409: COBALT-FALCON-7492`** + `sam-skip-df2` (`2` skips).
- **Live `--serve` In-RAM `Q4PC` Prefix Cache + Sticky L0 System Anchor + OpenAI `logprobs` (`q4-npu-v66`, `ram=9200`):**
  - `T1_COLD` (`549` tok): `ttft = 15,667.0 ms`
  - `T2_RAM_EXACT` (`547/549` matched): **`load_ms = 0.6 ms` + `sync_ms = 11.4 ms`**, **`ttft = 220.4 ms` (`71.1×` faster)**, **`exact = True`** (`0`-byte diff).
  - `T3_L0_SYS_NEW_USER` (`527/555` sticky L0 `system` hit + `"logprobs": true, "top_logprobs": 3`): **`load_ms = 0.7 ms` + `sync_ms = 16.7 ms`**, **`ttft = 588.0 ms` (`26.6×` faster)**, `20/20` SSE logprobs emitted, `MemAvail = 1,416.0 MB`.
- **Runtime `Swift-Qwen4` Overlay (`swift_attn_overlay_v4.q4sc`, `1,088,552,960 B`, `+0 B` RAM):** `130/130` tensors applied in-place, `DFlash2 AL=3.00`, `21.0 tok/s` zm, `0` GPU decode calls, shorter `<think>` chains.
- **Rule #1 Pre-Implementation Hardware Gates Completed (`2026-12-14`):**
  - `BS-S2` (`probe/hmx_bs_s2_s3_sim/GATE_BS_S2_S3_REPORT.md`): **`STRONG GO` (`8.16×` `v81` / `8.20×` `v79`, `cos=0.999998`)** → shipped in `arm29a_wave11b`.
  - `BS-S3` (`G=64` `W8A8` dense): **`NO-GO` (`0.87×–0.89×`)** → rejected.
  - `BS-S5` (`probe/build/vk-df2-gate`, Adreno 840 Vulkan `DFlash2` `K=4`): **`NO-GO` (`6.032 ms` vs `<= 3.3 ms` gate)**; `BS-A3` `VK_QCOM_cooperative_matrix_conversion` = `spec=0`.
  - **`Harmony V5-A` Native `FITQ-t4` Dense + Full-`K` Chained Deep-HMX (`probe/hmx_v5a_dense_sim/GATE_V5A_DENSE_REPORT.md`):** **`STRONG GO` (`v81` & `v79`)** — `0`-transpose bit-exact croton unpack (`0 / 2,097,152` mismatches), **`cos = 1.000000`** under `50×` spikes, **`1.81×–2.15×`** faster dense prefill, **`1.41×–1.56×`** `K=1` decode, **`1.77×–2.16×`** `K=4` decode, **`-376.4 MiB`** Tier-1 RAM reclaimed.

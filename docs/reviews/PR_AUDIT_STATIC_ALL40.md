# Automated Static, Compliance & Symbol-Collision Audit (All 40 Hermes PRs `#2..#80`)
- **Total PRs audited:** 40 (base `1ff9cfc8`)
- **Missing DCO `Signed-off-by:`:** NONE (40/40 pass)
- **PII / local path / secret / disallowed license flags:** NONE (40/40 clean)
- **Governance/build file edits (`ROADMAP.md`, `check_asm.py`, `build_dsp.sh`, etc.):** [(2, ['ROADMAP.md', 'tests/check_asm.py']), (6, ['dsp/build_dsp.sh'])]
- **Large stack arrays (`>= 2048 B`) in `dsp/` (FastRPC `0x8000040d` hazard!):** 2 PRs
  - **PR #30:** s_rm[32 * 32]=2048B@dsp/qsa_attn.c, p_rm[32 * 32]=2048B@dsp/qsa_attn.c, o_rm[32 * 256]=16384B@dsp/qsa_attn.c
  - **PR #52:** vc_tmp[512]=2048B@dsp/qsa_attn.c
- **Large ASM `allocframe >= 1024 B`:** NONE
- **Banned Hexagon op matches (`vgather`, `vmax/vmin.sf`, dual `vmpyi.h`):** 0 PRs
- **Deleted test assertions:** NONE
- **Build/link flag edits:** NONE

## Exact Symbol Collisions (`8` symbols defined/modified in `>= 2` PRs)
| Symbol | PRs |
|---|---|
| `q4_hvx_quant_f32_to_f16_scaled_v81` | #14, #58 |
| `q4_hvx_quant_q8_g512_pack_v81` | #38, #50, #66 |
| `q4_hvx_quant_q8_g64_v81` | #28, #38, #50, #66 |
| `q4_hvx_softmax_f32_v81` | #54, #62 |
| `q4_hvx_swiglu_inplace_f32_v81` | #24, #56 |
| `q4_rope_neox_f32` | #24, #42 |
| `sim_f16_to_f32_exact` | #74, #76 |
| `vis_dot_q8_0_i8mm_4x4` | #12, #64 |

## Per-PR Summary Table
| PR | DCO | Flags | Stack>=2KB | BannedOps | Syms | Stat |
|---:|:---:|---|---:|---:|---:|---|
| #2 | Y | - | 0 | 0 | 5 | 10 files changed, 1049 insertions(+), 199 deletions(-) |
| #4 | Y | - | 0 | 0 | 2 | 4 files changed, 939 insertions(+), 90 deletions(-) |
| #6 | Y | - | 0 | 0 | 1 | 3 files changed, 55 insertions(+), 39 deletions(-) |
| #8 | Y | - | 0 | 0 | 6 | 4 files changed, 1508 insertions(+), 9 deletions(-) |
| #10 | Y | - | 0 | 0 | 2 | 4 files changed, 667 insertions(+), 58 deletions(-) |
| #12 | Y | - | 0 | 0 | 10 | 2 files changed, 497 insertions(+), 58 deletions(-) |
| #14 | Y | - | 0 | 0 | 3 | 4 files changed, 1105 insertions(+), 125 deletions(-) |
| #16 | Y | - | 0 | 0 | 7 | 5 files changed, 2110 insertions(+), 208 deletions(-) |
| #18 | Y | - | 0 | 0 | 0 | 1 file changed, 218 insertions(+), 153 deletions(-) |
| #20 | Y | - | 0 | 0 | 5 | 4 files changed, 1374 insertions(+), 8 deletions(-) |
| #22 | Y | - | 0 | 0 | 4 | 5 files changed, 1622 insertions(+), 10 deletions(-) |
| #24 | Y | - | 0 | 0 | 7 | 6 files changed, 1353 insertions(+), 66 deletions(-) |
| #26 | Y | - | 0 | 0 | 8 | 8 files changed, 561 insertions(+), 52 deletions(-) |
| #28 | Y | - | 0 | 0 | 11 | 7 files changed, 641 insertions(+), 50 deletions(-) |
| #30 | Y | - | 3 | 0 | 10 | 5 files changed, 1005 insertions(+), 2 deletions(-) |
| #32 | Y | - | 0 | 0 | 3 | 5 files changed, 497 insertions(+), 41 deletions(-) |
| #34 | Y | - | 0 | 0 | 1 | 2 files changed, 382 insertions(+), 65 deletions(-) |
| #36 | Y | - | 0 | 0 | 1 | 1 file changed, 256 insertions(+), 31 deletions(-) |
| #38 | Y | - | 0 | 0 | 3 | 6 files changed, 828 insertions(+), 163 deletions(-) |
| #40 | Y | - | 0 | 0 | 1 | 4 files changed, 340 insertions(+), 10 deletions(-) |
| #42 | Y | - | 0 | 0 | 6 | 6 files changed, 597 insertions(+), 13 deletions(-) |
| #44 | Y | - | 0 | 0 | 0 | 1 file changed, 399 insertions(+), 135 deletions(-) |
| #46 | Y | - | 0 | 0 | 1 | 4 files changed, 737 insertions(+) |
| #48 | Y | - | 0 | 0 | 4 | 3 files changed, 287 insertions(+), 77 deletions(-) |
| #50 | Y | - | 0 | 0 | 2 | 5 files changed, 750 insertions(+), 109 deletions(-) |
| #52 | Y | - | 1 | 0 | 5 | 4 files changed, 862 insertions(+) |
| #54 | Y | - | 0 | 0 | 3 | 5 files changed, 1032 insertions(+), 22 deletions(-) |
| #56 | Y | - | 0 | 0 | 3 | 5 files changed, 522 insertions(+), 3 deletions(-) |
| #58 | Y | - | 0 | 0 | 6 | 6 files changed, 641 insertions(+), 15 deletions(-) |
| #60 | Y | - | 0 | 0 | 3 | 4 files changed, 814 insertions(+), 53 deletions(-) |
| #62 | Y | - | 0 | 0 | 4 | 6 files changed, 1017 insertions(+), 14 deletions(-) |
| #64 | Y | - | 0 | 0 | 1 | 1 file changed, 280 insertions(+), 61 deletions(-) |
| #66 | Y | - | 0 | 0 | 4 | 5 files changed, 1039 insertions(+), 110 deletions(-) |
| #68 | Y | - | 0 | 0 | 3 | 6 files changed, 754 insertions(+), 64 deletions(-) |
| #70 | Y | - | 0 | 0 | 1 | 1 file changed, 249 insertions(+), 5 deletions(-) |
| #72 | Y | - | 0 | 0 | 3 | 5 files changed, 695 insertions(+), 46 deletions(-) |
| #74 | Y | - | 0 | 0 | 3 | 4 files changed, 616 insertions(+), 1 deletion(-) |
| #76 | Y | - | 0 | 0 | 4 | 4 files changed, 1421 insertions(+), 1 deletion(-) |
| #78 | Y | - | 0 | 0 | 3 | 4 files changed, 523 insertions(+) |
| #80 | Y | - | 0 | 0 | 0 | 1 file changed, 435 insertions(+), 63 deletions(-) |

/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * cli_main.c - Standalone CLI & HTTP server entrypoint for q4-npu
 *
 * Modes:
 *   --prompt <text> / --prompt-file <path>  Single-shot generation
 *   --interactive / -i                      Termux multi-turn chat
 *   --serve [--host 127.0.0.1 --port 8080]  Embedded web UI + OpenAI SSE API
 *   --bench [--bench-prefill 128,512,1780,4096 --bench-decode 128 --bench-json <p>]
 *   --verify-golden <dir> [--tokens 1,2,3]  Dump logits & DeltaNet rollback audit
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "q4_engram_hotpin.h"
#include "q4_v8_orchestrator.h"
#include "q4_v8_endpoints.h"
#include "cli_file_attach.h"
#include "thermal_guard.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <unistd.h>

static void print_usage(const char *prog) {
    fprintf(stderr,
        "q4-npu %s — Bare-metal Qwen4-35B-A3B runtime (Hexagon v81 + 0-RAM Engram)\n\n"
        "Usage: %s [options]\n\n"
        "Model & Memory:\n"
        "  --model <path.q4rm>         Packed Qwen4 trunk (+ embedded blk.40 MTP)\n"
        "  --engram <path.q4e>         20B BF16/Q8_0/IQ4_NL Engram table (0-RAM O_DIRECT)\n"
        "  --tokenizer <path.q4t>      Binary BPE tokenizer\n"
        "  --dflash2 <path.q4d>        Optional RadixArk DFlash2 draft model\n"
        "  --dfly2 <path.q4d>          Optional EG-B5 Q4DY DFly2 zero-KV QSA drafter (env Q4_DFLY2_PATH)\n"
        "  --dfly2-shortlist-m <32..128> DFly2 Stage-B C2A W2 shortlist M (def: 64; env Q4_DFLY2_SHORTLIST_M)\n"
        "  --mtp <path.q4m>            Optional standalone MTP sidecar\n"
        "  --loop <path.q4lp>          Optional Q4LP zero-LoRA recurrent-depth sidecar\n"
        "  --loop-mode off|auto|t2|t3  Q4LP recurrent-depth mode (default: auto w/ --loop, else off)\n"
        "  --loop-tau1 <f>             Optional Q4LP Pass 0->1 HC syndrome threshold override\n"
        "  --loop-tau2 <f>             Optional Q4LP Pass 1->2 HC syndrome threshold override\n"
        "  --dense-overlay <file.q4sc> Optional runtime dense attention overlay (+0 B RAM, fail-closed)\n"
        "  --lm-head-w2 <file.q4sc>    Optional C2A 2-bit FWHT-128 LM-head shortlist sidecar (~121.7 MiB)\n"
        "  --expert-profile <path>     Load & preload warm expert frequency profile\n"
        "  --save-profile <path>       Save updated expert frequency profile on exit\n"
        "  --ram-budget-mb <N>         RPCMEM RAM budget in MiB (0 = auto w/ lmkd guard)\n"
        "  --max-context <N>           KV capacity up to 1048576 (1M native, default: 32768)\n"
        "  --kv-resident-toks <N>      Hot RAM KV window before UFS spill (default: 16384)\n"
        "  --kv-spill-file <path>      Optional 4KB O_DIRECT KV spill file path\n"
        "  --kv-fmt auto|k8v4|int8|fp16 QSA KV cache format (default: auto)\n"
        "  --io-threads <N>            Expert O_DIRECT pread threads (default: 8)\n"
        "  --engram-threads <N>        Engram O_DIRECT pread threads (default: 8)\n"
        "  --engram-lru-mb <0..256>    Elastic 8-way PLE LRU MiB (def: 16 <=8GB / 64 >=12GB; 0=off; env HARMONY_ENGRAM_LRU_MB)\n"
        "  --engram-cache-mb <0..256>  Alias for --engram-lru-mb (alias: --ple-cache-mb)\n"
        "  --engram-warmseed <path>    Optional Q4WS v1 binary warm-seed file (fail-closed; env HARMONY_ENGRAM_WARMSEED)\n"
        "  --prefetch-experts <0..8>   Speculative cross-layer O_DIRECT prefetch (default: 0)\n"
        "  --prefill-cold-admit <0|1>  Admit unseen prefill (K>=32) experts at LRU tail (default: 1)\n"
        "  --layer-major <0|1>         Layer-major whole-prompt prefill (1x cold UFS read; def: 0)\n"
        "  --prefill-mode chunked|two-pass Prefill scheduler (def: chunked; two-pass = Wave-13B K_super)\n"
        "  --k-super <512|1024|2048>   Two-pass layer-major super-chunk tokens (def: auto 2048 >=13GiB / 1024 12GB)\n"
        "  --prefix-cache-dir <dir>    Whole-state .q4pc prefix cache w/ pre-<think> anchor\n"
        "  --prefix-cache-ram-slots <0..4> In-RAM Q4PC LRU slots (def: 0 CLI, 2 --serve on >=14.5GiB RAM)\n"
        "  --prefix-coarse-stride <0|64..8192> Dual-anchor coarse prefix boundary stride (def: 512, 0=off; env Q4_PREFIX_COARSE_STRIDE)\n"
        "  --no-prefix-coarse          Disable EG-B10 coarse shared-prefix checkpointing\n"
        "  --gdn-state-q8 [auto|on|off] Compact inactive B>=4 GDN S snapshots to q8_0 (~15.94 vs 60 MiB; env Q4_GDN_STATE_Q8, def: auto; B=1 exact FP32)\n"
        "  --no-gdn-state-q8           Disable q8_0 GDN snapshot compaction (force exact FP32 even for B>=4)\n"
        "  --state-cache-dir <dir>     Opt-in .q4state v2 UFS prefix tree persistence (def: off, 0 B disk)\n"
        "  --state-cache-max-mb <N>    Max disk MiB for .q4state v2 LRU eviction (def: 2048)\n"
        "  --idle-power-ms <ms>        Tandem idle DCVS release (default: 15000 --serve, 0 --bench)\n"
        "  --cpu-ref                   Force CPU reference/mock backend\n"
        "  --ref-c                     DSP scalar C kernels (for A/B pcycle check)\n"
        "  --nop-perturb               DSP NOP-perturbation hazard check mode\n"
        "  --shortlist                 Enable opt-in 1-bit FWHT lm_head draft shortlist (MTP/DF2 only)\n"
        "  --shortlist-k <256..4096>   Draft W1_SIGN shortlist rerank K (default: 512; target lossless)\n"
        "  --no-shortlist              Disable 1-bit FWHT lm_head draft shortlist (default)\n"
        "  --moe-top-k <1..16>         Test-time active MoE routed experts r (default: model 8)\n"
        "  --moe-norm-cal off|token-alpha  Watch Your Norms Eq. 4 renorm (auto token-alpha if r!=8)\n"
        "  --allow-ufs-top-k-expand    Allow --moe-top-k >8 even when experts spill to UFS\n"
        "  --vision <model.q4v>        Lazy Q4V1 vision tower (0 MB RAM when no image is given)\n"
        "  --image <path>              Input image (PNG/JPEG/BMP/PPM; repeatable up to 16)\n"
        "  --vision-backend auto|npu|gpu|cpu  Vision encoder backend (default: auto -> npu Q8_0 / cpu)\n"
        "  --vision-min-pixels <N>     Override Q4V1 min_pixels (e.g. 0 for 224x224 golden)\n"
        "  --vision-max-pixels <N>     Cap vision pixel area (default: 1048576 = 1024 toks)\n"
        "  --vision-preset <N>         Photo token budget preset: 64|128|192|256 (sets max-pixels=N*1024)\n"
        "  --vision-dump-emb <out.q4ve>   Dump encoded first --image/--video* embedding as Q4VE record\n"
        "  --video-frames <f0,f1,...>  Pre-extracted video frame images (CSV, repeatable up to 8)\n"
        "  --video-dir <dir>           Directory of video frames in natural order (repeatable up to 8)\n"
        "  --video <clip.mp4>          Video container via Android libmediandk / ffmpeg pipe (repeatable)\n"
        "  --video-fps <f>             Video timestamp/sampling FPS (default: 2.0)\n"
        "  --video-max-frames <N>      Max frames per video (default: 64, range 1..768)\n"
        "  --video-max-pixels <P>      Total t_bar*rh*rw video pixel budget (default: 4194304)\n"
        "  --tools <schema.json>       OpenAI JSON tool definitions file (enables Qwen4Detector)\n"
        "  --tool-choice <mode>        Tool choice: auto|none|required|fn:<name> (default: auto)\n"
        "  --parallel-tool-calls <b>   Allow multiple tool calls per turn: true|false (default: true)\n"
        "  --preserve-thinking <b>     Keep prior assistant <think> across turns: true|false (default: true)\n"
        "  --json                      Print parsed CLI tool calls as JSON array\n\n"
        "Modes:\n"
        "  --serve                     Run HTTP server + embedded dark mobile UI\n"
        "  --host <ip>                 Bind address (default: 127.0.0.1)\n"
        "  --port <port>               Bind port (default: 8080)\n"
        "  --api-key <key>             Opt-in Bearer API key for /v1/* endpoints (default: open)\n"
        "  --v8-reflex-fastpath        Opt-in Harmony V8 Tier-0 bilingual reflex bypass (<1 ms, 0 NPU; def: off)\n"
        "  --auto-effort               Opt-in Harmony V8 bilingual fail-upward auto reasoning_effort (def: off)\n"
        "  --v8-noise-gate             Opt-in Harmony V8 Regime-3 prefill ambient noise filter (def: off)\n"
        "  --notes-db <path>           Opt-in Harmony V8 editable bilingual notes DB (mode 0600; env HARMONY_NOTES_DB)\n"
        "  --auto-notes                Opt-in Harmony V8 <user_notes> auto-injection in chat (def: off)\n"
        "  --prompt <text>             Single-shot prompt\n"
        "  --prompt-file <path>        Read single-shot prompt from file\n"
        "  --file <path>               Attach text/MD/code/JSON/CSV/HTML file (repeatable, <=2MiB/file, <=4MiB total)\n"
        "  -i, --interactive           Interactive multi-turn Termux chat\n"
        "  --tier2-mode hybrid-cpu|dma40|trio|copy Tier-2 RAM mode (auto: dma40 on TRELLIS32, else hybrid-cpu)\n"
        "  --dma40-wb                  GATE-UMA-0 opt-in: map dma40 slabs via DELAYED_EXTENDED=18 WB|R (def: off)\n"
        "  --gpu-t2-share <0..100>     %% of Tier-2 experts routed to Adreno OpenCL in trio mode (def: 35)\n"
        "  --prefill-gpu-share <0..80> %% of K>=16 T2 dma40 FITQ32 experts peeled to Adreno GPU (def: 0)\n"
        "  --layer-slice <0..40>       Layers per FORWARD_TRUNK cmd (0=auto: 8 for K>=8, #134)\n"
        "  --prefill-chunk <1..128>    Tokens per prefill chunk (default: 32; 64/128 cuts cold UFS on dma40)\n"
        "  --fastrpc-qos disable|pm|adaptive|poll FastRPC latency QoS (default: poll 1000us)\n"
        "  --fastrpc-qos-us <0..5000>  FastRPC poll latency us (hard cap 5000, NG-HW-16)\n"
        "  --diag-noplewait            Diagnostic A/B: skip Engram UFS wait (0ms PLE stall check)\n"
        "  --no-dmabuf-sync            Skip DMA_BUF_IOCTL_SYNC (SM8850 coherent A/B flag)\n"
        "  --gdn-hmx-pp / --no-gdn-hmx-pp Enable/disable Engine v1.1.0 2-Group Ping-Pong HMX GDN (env Q4_GDN_HMX_PP=0|1, def: on)\n"
        "  --hmx-dense-low-m / --no-hmx-dense-low-m Opt-in EG-A3b low-M (>=4) dense W4/Q8 HMX gate (env Q4_HMX_DENSE_LOW_M=0|1, def: off)\n"
        "  --no-dcvs-latency           Opt-out Hexagon DCVS_v3 latency=2 (env HARMONY_DSP_NO_DCVS_LATENCY=1, A/B power)\n"
        "  --gpu-pass-b / --no-gpu-pass-b Enable/disable Engine v1.2.0 Pass B NPU||Adreno CoopMat FP16 (env Q4_GPU_PASS_B=0|1, def: off)\n"
        "  --gpu-pass-b-frac <0..85>   %% of Pass B routed pairs offloaded to Adreno CoopMat FP16 (env Q4_GPU_PASS_B_FRAC, def: 65 pingpong / 34 legacy)\n"
        "  --gpu-prefill-stripe        Opt-in 256-tok striped Adreno Vulkan prefill co-exec overlap (env Q4_GPU_PREFILL_STRIPE=1, def: off)\n"
        "  --no-gpu-prefill-stripe     Disable 256-tok striped Adreno Vulkan prefill overlap\n"
        "  --vk-qsa-tile / --no-vk-qsa-tile Opt-in EG-B11 Adreno VK_QCOM_tile_memory_heap QSA FlashAttention (env Q4_VK_QSA_TILE=1, def: off)\n"
        "  --bench-vk-qsa-tile         Standalone EG-B11 live Vulkan QSA tile-heap vs dev-local vs CPU microbench\n"
        "  --kv-grow-reserve <15..85>  Hot MoE Zipf retention floor %% protected during --kv-grow reclaim (def: 35)\n"
        "  --prefetch-d05 off|on|auto  Engine v1.3.0 Harmony D0.5 adaptive UFS 4.1 MoE prefetch (env Q4_PREFETCH_D05, def: off)\n"
        "  --bench-gdn-hmx-pp          Run live DSP kernel_id=12 GDN A/B microbench (K=64 & K=128, HVX bt32 vs HMX PP + cos)\n"
        "  --bench-kernel <id>         Run live DSP bench_kernel <id> (use_ref=1 vs 0; opt --bench-kernel-k <K> --bench-kernel-iters <N>)\n"
        "  --bench                     Run prefill + decode benchmark (table + JSON)\n"
        "  --bench-prefill <list>      CSV prompt lengths (default: 512,1780,4096)\n"
        "  --bench-decode <N>          Decode tokens per run (default: 128)\n"
        "  --bench-json <path>         Write benchmark JSON report to file\n"
        "  --abba                      With --bench: interleaved A-B-B-A fast vs --ref-c\n"
        "  --nop-perturb-check         Compare SHA-256 logits: fast vs Q4_STEP_FLAG_NOP_PERTURB\n"
        "  --test-suspend-resume <N>   Run N back-to-back zero-OOM suspend/resume 0-ULP & FD-leak cycles\n"
        "  --suspend-state <path>      Optional .q4state path for --test-suspend-resume (def: /data/local/tmp/q4_suspend_test.q4state)\n"
        "  --verify-golden <dir>       Run golden token IDs & dump logits/rollback audit\n"
        "  --tokens <csv>              Comma-separated token IDs for --verify-golden\n"
        "  --info                      Print container metadata, qtypes & ScaleAuditStats\n"
        "  --tokenize <text>           Print token IDs for <text> (supports --allow-special)\n\n"
        "Decoding & Speculation:\n"
        "  --think off|low|high|xhigh  Qwen4 reasoning effort (default: low, B8)\n"
        "  --thinking-budget <N>       Max reasoning tokens w/ 32-tok soft landing before </think> (alias: --max-think-tokens, 0=unlimited)\n"
        "  --think-eos-ban / --no-think-eos-ban Ban EOS inside <think> so reasoning never exits without an answer (default: on)\n"
        "  --no-preserve-thinking      Strip historical <think> traces from multi-turn prompts (default: preserve)\n"
        "  --spec off|mtp|dflash2|dfly2|dmtp|sam|ngram|auto Speculative decoding mode (default: mtp; auto: <32K DF2+Astra / >=32K DFly2)\n"
        "  --dmtp-conf-min <0.0..1.0>  DMTP MTP T1 confidence gate for dual-anchor DFlash2 (default: 0.65)\n"
        "  --drafter auto|dflash2|mtp  Drafter policy (auto: DFlash2 for T==0, MTP for T>0 when both loaded)\n"
        "  --coupled-sampling          Exact zero-bias coupled speculative sampling for T>0 (default: on)\n"
        "  --no-coupled-sampling       Use legacy independent Leviathan-Chen rejection sampling for T>0\n"
        "  --ngram-first               Try lossless greedy O(1) SAM suffix draft before MTP/DFlash2/auto\n"
        "  --sam-skip-df2              Skip neural DFlash2 on SAM suffix >= 8 (def ON w/ auto/ngram-first)\n"
        "  --no-sam-skip-df2           Disable lossless SAM >= 8 DFlash2 skip\n"
        "  --sam-max-k <1..15>         Max SAM suffix draft tokens (def: adaptive 6 chained / 4..15 by hit%%)\n"
        "  --hybrid-spec               HybridSpec dynamic draft depth m in {1,2,3,4,6,7} (arXiv:2611.04055)\n"
        "  --draft-n <1..15>           Draft tokens per step (default: 2 MTP [1..7] / 7 DF2 / 15 SAM)\n"
        "  --draft-adaptive            EMA-adaptive DFlash2 K in {4, 6, 8} (def: off; fixed K=4 when off)\n"
        "  --draft-tree [auto|spine|astra|off] Speculative tree verify (def: off; auto=Astra-Tree K=8 when DSP cap set)\n"
        "  --no-draft-tree             Disable speculative tree verify (force linear Chain K=8 for ABBA)\n"
        "  --astra-tree                Enable EG-B3 general ancestor-closed K=8 Astra-Tree verify\n"
        "  --no-astra-tree             Disable EG-B3 Astra-Tree (with --draft-tree: force Wave-14C-2 Spine K=8 for ABBA)\n"
        "  --draft-temp-scale <f>      Draft temperature multiplier [0.0..4.0] (def: 1.0; <1 sharper, 0=greedy draft)\n"
        "  --draft-reach-min <f>       DFlash2 cumulative-reach cutoff [0.0..0.95] (def: 0.0 = off)\n"
        "  --spec-schedule off|dspark  DSpark MoE-aware causal verify truncation (def: off)\n"
        "  --frspec-vocab <file.q4vp>  FR-Spec 60K+V_p stratified draft vocab permutation (def: off)\n"
        "  --mtp-window <N>            Trailing prompt MTP catch-up cap (default: 4096, 0=unlimited)\n"
        "  --temp <f>                  Sampling temperature (default: 1.0, 0 = greedy)\n"
        "  --top-p <f>                 Nucleus top-p (default: 0.95)\n"
        "  --top-k <n>                 Top-k (default: 20, 0 = off)\n"
        "  --min-p <f>                 Min-p relative threshold (default: 0.0)\n"
        "  --rep-penalty <f>           Repetition penalty (default: 1.0)\n"
        "  --presence-penalty <f>      OpenAI flat presence penalty (default: 0.0, B8)\n"
        "  --loop-guard <0..64>        Stop on >=N repeats of a 4..32-tok tail (default: 0 = off)\n"
        "  --grammar off|json|cua      Zero-alloc JSON / CUA Action-FSM grammar sampler (default: off)\n"
        "  --grammar-json              Shortcut for --grammar json (RFC 8259 JSON object)\n"
        "  --grammar-cua               Shortcut for --grammar cua (Android CUA action schema)\n"
        "  --greedy                    Shortcut for --temp 0 --top-k 1\n"
        "  --seed <u64>                Deterministic PRNG seed (0 = random)\n"
        "  --max-tokens <N>            Max generated tokens (default: 1024)\n"
        "  --system <text>             Optional extra system prompt\n"
        "  --no-color                  Disable ANSI terminal colors\n"
        "  -v, --verbose               Verbose startup/runtime logs\n"
        "  --version                   Print version and exit\n"
        "  -h, --help                  Show this help\n",
        Q4_VERSION_STR, prog);
}

static char *read_entire_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    buf[got] = '\0';
    fclose(f);
    return buf;
}

typedef struct cli_stream_ctx {
    bool                 use_color;
    bool                 json_tools;
    int                  last_kind;
    bool                 showed_think_hdr;
    q4_tool_detector_t  *tool_det;
    char                *acc_reason;
    size_t               r_len, r_cap;
    char                *acc_content;
    size_t               c_len, c_cap;
} cli_stream_ctx_t;

static void acc_push(char **buf, size_t *len, size_t *cap, const char *s, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap * 2 : 512;
        while (nc < *len + n + 1) nc *= 2;
        char *nb = (char *)realloc(*buf, nc);
        if (!nb) return;
        *buf = nb; *cap = nc;
    }
    memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = '\0';
}

static void cli_tool_evt_cb(void *user, const q4_tool_evt_t *ev) {
    cli_stream_ctx_t *c = (cli_stream_ctx_t *)user;
    if (ev->kind == Q4_TEVT_NORMAL_TEXT && ev->text && ev->text_len > 0) {
        fwrite(ev->text, 1, ev->text_len, stdout);
        fflush(stdout);
        acc_push(&c->acc_content, &c->c_len, &c->c_cap, ev->text, ev->text_len);
    } else if (ev->kind == Q4_TEVT_CALL_DONE && !c->json_tools) {
        if (c->use_color) {
            fprintf(stdout, "\n\033[1;33m[tool_call #%u] %s(%.*s)\033[0m\n",
                    ev->call_index, ev->name ? ev->name : "",
                    (int)ev->text_len, ev->text ? ev->text : "{}");
        } else {
            fprintf(stdout, "\n[tool_call #%u] %s(%.*s)\n",
                    ev->call_index, ev->name ? ev->name : "",
                    (int)ev->text_len, ev->text ? ev->text : "{}");
        }
        fflush(stdout);
    }
}

static bool cli_tok_cb(void *user, int32_t token_id, int kind,
                       const char *delta, size_t len,
                       const q4_turn_timings_t *tm) {
    (void)tm;
    cli_stream_ctx_t *c = (cli_stream_ctx_t *)user;
    if (kind == 0 || len == 0) return true;
    if (kind == 1) {
        if (!c->showed_think_hdr) {
            if (c->use_color) fputs("\033[2;35m<think>\n", stdout);
            else              fputs("<think>\n", stdout);
            c->showed_think_hdr = true;
        }
        fwrite(delta, 1, len, stdout);
        fflush(stdout);
        acc_push(&c->acc_reason, &c->r_len, &c->r_cap, delta, len);
    } else {
        if (c->last_kind == 1) {
            if (c->use_color) fputs("\n</think>\033[0m\n", stdout);
            else              fputs("\n</think>\n", stdout);
        }
        if (c->tool_det) {
            if (!q4_tool_detector_push_token(c->tool_det, token_id, kind, delta, len)) {
                c->last_kind = kind;
                return false;
            }
        } else {
            fwrite(delta, 1, len, stdout);
            fflush(stdout);
            acc_push(&c->acc_content, &c->c_len, &c->c_cap, delta, len);
        }
    }
    c->last_kind = kind;
    return !q4_signal_stop_requested();
}

static void print_timings_line(const q4_turn_timings_t *t, bool color) {
    if (color) fputs("\033[2;36m", stderr);
    fprintf(stderr,
            "\n[read: %.1f tok/s (%u tok, %.2fs) | write: %.1f tok/s (zero-miss: %.1f) (%u tok, %.2fs) "
            "| spec(%s): %.0f%% AL=%.2f | cache: %.1f%%",
            t->read_tok_s, t->prompt_tokens, t->prompt_s,
            t->write_tok_s, t->zero_miss_tok_s, t->gen_tokens, t->gen_s,
            t->spec_mode, t->spec_accept_pct, t->spec_al, t->cache_hit_pct);
    if (t->t2_slots_total > 0) {
        fprintf(stderr, " (T1 %.0f%% T2 %.0f%%)", t->t1_hit_pct, t->t2_hit_pct);
    }
    fprintf(stderr, " | VmRSS: %.0f MB | DMA-BUF: %.0f MB (T1 %.0f + T2 %.0f) | Avail: %.0f MB | UFS: %.1f MB",
            t->vm_rss_mb, t->dma_buf_mb, t->dma_buf_t1_mb, t->dma_buf_t2_mb,
            t->mem_avail_mb, t->expert_ufs_mb + t->engram_ufs_mb);
    if (t->loop_mode[0] && strcmp(t->loop_mode, "off") != 0) {
        fprintf(stderr, " | loop(%s): T=%.2f p1=%.0f%%",
                t->loop_mode, t->loop_mean_t, t->loop_p1_pct);
    }
    if (t->two_pass_super_chunks > 0ULL) {
        fprintf(stderr, " | two-pass: supers=%llu buf=%.2fMiB avgM=%.2f",
                (unsigned long long)t->two_pass_super_chunks,
                t->two_pass_dma_buf_mib, t->moe_avg_m_per_expert);
    }
    if (t->adaptive_k4_cycles + t->adaptive_k6_cycles + t->adaptive_k8_cycles > 0ULL) {
        fprintf(stderr, " | adapt-K: K4=%llu K6=%llu K8=%llu p=%.3f",
                (unsigned long long)t->adaptive_k4_cycles,
                (unsigned long long)t->adaptive_k6_cycles,
                (unsigned long long)t->adaptive_k8_cycles,
                t->ema_p_hat);
    }
    if (t->tree_cycles > 0ULL) {
        fprintf(stderr, " | tree: cyc=%llu fork_hits=%llu mean_forks=%.2f",
                (unsigned long long)t->tree_cycles,
                (unsigned long long)t->tree_fork_hits,
                t->tree_mean_forks);
    }
    if (t->thermal_c > 0.0) fprintf(stderr, " | %.1fC", t->thermal_c);
    fputs("]", stderr);
    if (color) fputs("\033[0m", stderr);
    fputc('\n', stderr);
}

static int parse_csv_u32(const char *csv, uint32_t *out, int max_n) {
    int n = 0;
    const char *p = csv;
    while (*p && n < max_n) {
        while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
        if (!*p) break;
        char *end = NULL;
        unsigned long v = strtoul(p, &end, 10);
        if (end == p) break;
        if (v > 0) out[n++] = (uint32_t)v;
        p = end;
    }
    return n;
}

static int run_bench(q4_engine_t *eng, const q4_gen_params_t *base_gp,
                     const char *prefill_csv, int decode_n, const char *json_out_path) {
    uint32_t plens[16];
    int np = parse_csv_u32(prefill_csv ? prefill_csv : "512,1780,4096", plens, 16);
    if (np == 0) { plens[0] = 512; np = 1; }
    if (decode_n <= 0) decode_n = 128;

    const q4_hw_info_t *hw = q4_engine_hw_info(eng);
    q4_sys_info_t s_before;
    q4_read_sys_info(&s_before);

    printf("\n=== q4-npu BENCHMARK (%s, spec=%s, draft_n=%d) ===\n",
           hw->backend, q4_spec_to_str(base_gp->spec_mode), base_gp->draft_n);
    printf("%-8s %-6s %10s %10s %10s %8s %6s %8s %8s %9s %8s %7s\n",
           "Prefill", "Decode", "Read t/s", "Write t/s", "ZeroMiss", "Spec AL", "Acc%", "Hit%",
           "VmRSS", "DMA-BUF", "Avail", "Temp");
    printf("--------------------------------------------------------------------------------------------------------------\n");

    FILE *jf = json_out_path ? fopen(json_out_path, "wb") : NULL;
    char jbuf[16384];
    size_t jpos = 0;
    {
        int wn = snprintf(jbuf + jpos, sizeof(jbuf) - jpos,
                          "{\n  \"version\": \"%s\",\n  \"backend\": \"%s\",\n"
                          "  \"spec_requested\": \"%s\",\n  \"dma_buf_mb\": %.1f,\n"
                          "  \"dma_buf_t1_mb\": %.1f,\n  \"dma_buf_t2_mb\": %.1f,\n"
                          "  \"temp_before_c\": %.1f,\n  \"runs\": [\n",
                          Q4_VERSION_STR, hw->backend, q4_spec_to_str(base_gp->spec_mode),
                          (double)hw->dma_buf_total_bytes / 1048576.0,
                          (double)hw->dma_buf_t1_bytes / 1048576.0,
                          (double)hw->dma_buf_t2_bytes / 1048576.0,
                          s_before.thermal_c);
        if (wn > 0) {
            size_t avail = sizeof(jbuf) - 1u - jpos;
            jpos += ((size_t)wn < avail) ? (size_t)wn : avail;
        }
    }

    bool any_err = false;
    for (int i = 0; i < np; i++) {
        uint32_t plen = plens[i];
        int32_t *pids = (int32_t *)malloc(plen * sizeof(int32_t));
        if (!pids) { if (jf) fclose(jf); return 1; }
        /* Deterministic realistic printable token sequence (bounded to vocab) */
        uint32_t mod = (hw->vocab_size > 1000) ? 1000u : hw->vocab_size;
        for (uint32_t k = 0; k < plen; k++) {
            pids[k] = (int32_t)(32u + ((k * 37u + 13u) % (mod > 32 ? mod - 32 : mod)));
        }

        q4_gen_params_t gp = *base_gp;
        gp.max_tokens = decode_n;
        gp.ignore_eos = true;
        gp.sample.temperature = 0.0f;
        gp.sample.top_k = 1;

        q4_turn_timings_t tm;
        memset(&tm, 0, sizeof(tm));
        q4_finish_reason_t fr = q4_generate(eng, pids, plen, &gp, NULL, NULL, NULL, NULL, &tm);
        free(pids);
        if (fr == Q4_FINISH_ERROR) {
            any_err = true;
            fprintf(stderr, "[q4-npu] ERROR: bench prefill=%u failed (Q4_FINISH_ERROR)\n", plen);
        }

        printf("%-8u %-6u %10.1f %10.1f %10.1f %8.2f %5.1f%% %7.1f%% %6.0fMB %7.0fMB %6.0fMB %6.1fC\n",
               tm.prompt_tokens, tm.gen_tokens, tm.read_tok_s, tm.write_tok_s,
               tm.zero_miss_tok_s, tm.spec_al, tm.spec_accept_pct,
               tm.cache_hit_pct, tm.vm_rss_mb, tm.dma_buf_mb, tm.mem_avail_mb, tm.thermal_c);

        if (jpos + 960 < sizeof(jbuf)) {
            int wn = snprintf(
                jbuf + jpos, sizeof(jbuf) - jpos,
                "    {\"prefill\":%u,\"decode\":%u,\"prompt_s\":%.4f,\"gen_s\":%.4f,"
                "\"read_tok_s\":%.2f,\"write_tok_s\":%.2f,\"zero_miss_tok_s\":%.2f,"
                "\"spec_mode\":\"%s\",\"spec_al\":%.3f,\"spec_accept_pct\":%.2f,"
                "\"cache_hit_pct\":%.2f,\"vm_rss_mb\":%.1f,\"dma_buf_mb\":%.1f,"
                "\"dma_buf_t1_mb\":%.1f,\"dma_buf_t2_mb\":%.1f,\"mem_avail_mb\":%.1f,"
                "\"ufs_mb\":%.2f,\"engram_ram_mb\":%.2f,\"engram_o_direct\":%s,\"thermal_c\":%.1f,"
                "\"two_pass_super_chunks\":%llu,\"two_pass_dma_buf_mib\":%.2f,\"moe_avg_m_per_expert\":%.2f,"
                "\"adaptive_k4_cycles\":%llu,\"adaptive_k6_cycles\":%llu,\"adaptive_k8_cycles\":%llu,"
                "\"ema_p_hat\":%.4f,\"tree_cycles\":%llu,\"tree_fork_hits\":%llu,\"tree_mean_forks\":%.3f}%s\n",
                tm.prompt_tokens, tm.gen_tokens, tm.prompt_s, tm.gen_s,
                tm.read_tok_s, tm.write_tok_s, tm.zero_miss_tok_s,
                tm.spec_mode, tm.spec_al, tm.spec_accept_pct,
                tm.cache_hit_pct, tm.vm_rss_mb, tm.dma_buf_mb,
                tm.dma_buf_t1_mb, tm.dma_buf_t2_mb, tm.mem_avail_mb,
                tm.expert_ufs_mb + tm.engram_ufs_mb,
                tm.engram_ram_mb, tm.engram_o_direct ? "true" : "false",
                tm.thermal_c,
                (unsigned long long)tm.two_pass_super_chunks,
                tm.two_pass_dma_buf_mib, tm.moe_avg_m_per_expert,
                (unsigned long long)tm.adaptive_k4_cycles,
                (unsigned long long)tm.adaptive_k6_cycles,
                (unsigned long long)tm.adaptive_k8_cycles,
                tm.ema_p_hat,
                (unsigned long long)tm.tree_cycles,
                (unsigned long long)tm.tree_fork_hits,
                tm.tree_mean_forks,
                (i + 1 < np) ? "," : "");
            if (wn > 0) {
                size_t avail = sizeof(jbuf) - 1u - jpos;
                jpos += ((size_t)wn < avail) ? (size_t)wn : avail;
            }
        }
    }

    q4_sys_info_t s_after;
    q4_read_sys_info(&s_after);
    if (jpos + 1u < sizeof(jbuf)) {
        int wn = snprintf(jbuf + jpos, sizeof(jbuf) - jpos,
                          "  ],\n  \"temp_after_c\": %.1f,\n  \"mem_avail_after_mb\": %.1f\n}\n",
                          s_after.thermal_c, s_after.mem_avail_mb);
        if (wn > 0) {
            size_t avail = sizeof(jbuf) - 1u - jpos;
            jpos += ((size_t)wn < avail) ? (size_t)wn : avail;
        }
    }

    printf("\n%s", jbuf);
    if (jf) {
        fwrite(jbuf, 1, jpos, jf);
        fclose(jf);
        fprintf(stderr, "[q4-npu] wrote benchmark JSON -> %s\n", json_out_path);
    }
    return any_err ? 1 : 0;
}

typedef struct hist_msg {
    char *role;
    char *content;
    char *reasoning;
} hist_msg_t;

static int run_interactive(q4_engine_t *eng, q4_gen_params_t *gp,
                           const char *sys_prompt, const char *initial_attach,
                           uint32_t idle_power_ms, bool color) {
    hist_msg_t *hist = NULL;
    size_t n_hist = 0, cap_hist = 0;
    const char *pending_attach = (initial_attach && initial_attach[0]) ? initial_attach : NULL;

    printf("q4-npu %s (%s) — commands: /new, /think <off|low|high|xhigh>, /spec <off|mtp|dflash2|auto>, /stats, /quit\n",
           Q4_VERSION_STR, q4_engine_hw_info(eng)->backend);

    char line[8192];
    while (!q4_signal_stop_requested()) {
        if (color) fputs("\033[1;32m> \033[0m", stdout);
        else       fputs("> ", stdout);
        fflush(stdout);
        if (idle_power_ms > 0) {
            while (!q4_signal_stop_requested()) {
                fd_set rfds;
                FD_ZERO(&rfds);
                FD_SET(STDIN_FILENO, &rfds);
                struct timeval tv = { 0, 200000 };
                int sr = select(STDIN_FILENO + 1, &rfds, NULL, NULL, &tv);
                if (sr > 0) break;
                if (sr < 0 && errno != EINTR) break;
                (void)q4_engine_check_idle_power(eng, idle_power_ms);
            }
            if (q4_signal_stop_requested()) break;
        }
        if (!fgets(line, sizeof(line), stdin)) break;
        if (idle_power_ms > 0) q4_engine_touch_activity(eng);
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (l == 0) continue;

        if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) break;
        if (strcmp(line, "/new") == 0) {
            for (size_t i = 0; i < n_hist; i++) {
                free(hist[i].role); free(hist[i].content); free(hist[i].reasoning);
            }
            n_hist = 0;
            q4_engine_reset_kv(eng);
            printf("[cleared history]\n");
            continue;
        }
        if (strncmp(line, "/think ", 7) == 0) {
            q4_think_effort_t ef;
            if (q4_think_from_str(line + 7, &ef)) {
                gp->think_effort = ef;
                printf("[think = %s]\n", q4_think_to_str(ef));
            } else printf("[usage: /think off|low|high|xhigh]\n");
            continue;
        }
        if (strncmp(line, "/spec ", 6) == 0) {
            q4_spec_mode_t sm;
            if (q4_spec_from_str(line + 6, &sm)) {
                gp->spec_mode = sm;
                printf("[spec = %s]\n", q4_spec_to_str(sm));
            } else printf("[usage: /spec off|mtp|dflash2|sam|ngram|auto]\n");
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            q4_turn_timings_t t; bool b = false;
            q4_engine_get_live_timings(eng, &t, &b);
            print_timings_line(&t, color);
            continue;
        }

        if (n_hist + 2 > cap_hist) {
            size_t new_cap = cap_hist ? cap_hist * 2 : 16;
            hist_msg_t *nhist = (hist_msg_t *)realloc(hist, new_cap * sizeof(hist_msg_t));
            if (!nhist) {
                fprintf(stderr, "[q4-npu] ERROR: out of memory extending chat history\n");
                continue;
            }
            hist = nhist;
            cap_hist = new_cap;
        }
        hist[n_hist].role = strdup("user");
        if (pending_attach) {
            size_t al = strlen(pending_attach);
            size_t ll = strlen(line);
            char *comb = (char *)malloc(al + ll + 1u);
            if (comb) {
                memcpy(comb, pending_attach, al);
                memcpy(comb + al, line, ll + 1u);
                hist[n_hist].content = comb;
            } else {
                hist[n_hist].content = strdup(line);
            }
            pending_attach = NULL;
        } else {
            hist[n_hist].content = strdup(line);
        }
        hist[n_hist].reasoning = NULL;
        if (!hist[n_hist].role || !hist[n_hist].content) {
            free(hist[n_hist].role);
            free(hist[n_hist].content);
            fprintf(stderr, "[q4-npu] ERROR: out of memory recording user turn\n");
            continue;
        }
        n_hist++;

        size_t total_m = n_hist + (sys_prompt && sys_prompt[0] ? 1 : 0);
        q4_chat_msg_t *cmsgs = (q4_chat_msg_t *)calloc(total_m, sizeof(q4_chat_msg_t));
        if (!cmsgs) {
            n_hist--;
            free(hist[n_hist].role); free(hist[n_hist].content); free(hist[n_hist].reasoning);
            fprintf(stderr, "[q4-npu] ERROR: out of memory preparing chat template\n");
            continue;
        }
        size_t k = 0;
        if (sys_prompt && sys_prompt[0]) {
            cmsgs[k].role = "system"; cmsgs[k].content = sys_prompt; k++;
        }
        for (size_t i = 0; i < n_hist; i++) {
            cmsgs[k].role = hist[i].role;
            cmsgs[k].content = hist[i].content;
            cmsgs[k].reasoning_content = hist[i].reasoning;
            k++;
        }

        int32_t *pids = NULL;
        int32_t np = q4_tok_apply_chat_template(
            q4_engine_tokenizer(eng), cmsgs, total_m, gp->think_effort, true, true, &pids);
        free(cmsgs);
        if (np <= 0 || !pids) {
            /* Roll back the failed user turn so role alternation stays valid */
            n_hist--;
            free(hist[n_hist].role); free(hist[n_hist].content); free(hist[n_hist].reasoning);
            fprintf(stderr, "[tokenize failed]\n");
            continue;
        }

        cli_stream_ctx_t sc;
        memset(&sc, 0, sizeof(sc));
        sc.use_color = color;
        q4_turn_timings_t tm;
        q4_finish_reason_t ifr = q4_generate(eng, pids, (uint32_t)np, gp, cli_tok_cb, &sc, NULL, NULL, &tm);
        free(pids);
        if (sc.last_kind == 1) fputs(color ? "\n</think>\033[0m" : "\n</think>", stdout);
        fputc('\n', stdout);
        if (ifr == Q4_FINISH_ERROR) {
            fprintf(stderr, "[q4-npu] ERROR: turn generation failed\n");
            free(sc.acc_content); free(sc.acc_reason);
            n_hist--;
            free(hist[n_hist].role); free(hist[n_hist].content); free(hist[n_hist].reasoning);
            continue;
        }
        print_timings_line(&tm, color);

        hist[n_hist].role      = strdup("assistant");
        hist[n_hist].content   = sc.acc_content ? sc.acc_content : strdup("");
        hist[n_hist].reasoning = sc.acc_reason;
        n_hist++;
    }

    for (size_t i = 0; i < n_hist; i++) {
        free(hist[i].role); free(hist[i].content); free(hist[i].reasoning);
    }
    free(hist);
    return 0;
}

/* #1047 Phase A: Count live open file descriptors in /proc/self/fd (returns -1 if unavailable) */
static int count_open_fds(void) {
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int self_fd = dirfd(d);
    int cnt = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (de->d_name[0] == '.') continue;
        int n = atoi(de->d_name);
        if (n == self_fd) continue;
        cnt++;
    }
    closedir(d);
    return cnt;
}

/* #1047 Phase A Gate-3: N back-to-back full suspend/resume 0-ULP + MemAvailable + FD-leak stress test */
static int run_test_suspend_resume(const q4_engine_config_t *ecfg,
                                   q4_engine_t **io_eng,
                                   uint32_t n_iters,
                                   const char *state_path,
                                   const char *tokens_csv) {
    if (!ecfg || !io_eng || !*io_eng || n_iters == 0u || !state_path || !state_path[0]) return 1;
    q4_engine_t *eng = *io_eng;
    const uint32_t vocab = q4_engine_hw_info(eng)->vocab_size;
    if (vocab == 0u) return 1;

    int32_t tids[256];
    uint32_t nt = 0u;
    if (tokens_csv && tokens_csv[0]) {
        uint32_t tmp[256];
        nt = (uint32_t)parse_csv_u32(tokens_csv, tmp, 256);
        for (uint32_t i = 0u; i < nt; i++) tids[i] = (int32_t)(tmp[i] % vocab);
    }
    if (nt == 0u) {
        static const uint32_t k_def[16] = {
            61445u, 314u, 9338u, 369u, 279u, 1234u, 42u, 777u,
            15u, 2048u, 314u, 9338u, 128u, 512u, 1024u, 256u
        };
        nt = 16u;
        for (uint32_t i = 0u; i < nt; i++) tids[i] = (int32_t)(k_def[i] % vocab);
    }

    const uint32_t n_decode_check = 4u;
    float *ref_prompt_logits = (float *)malloc((size_t)vocab * sizeof(float));
    float *ref_next_logits   = (float *)malloc((size_t)vocab * sizeof(float));
    float *got_logits        = (float *)malloc((size_t)vocab * sizeof(float));
    int32_t *hist_buf        = (int32_t *)malloc((size_t)(nt + n_decode_check + 2u) * sizeof(int32_t));
    if (!ref_prompt_logits || !ref_next_logits || !got_logits || !hist_buf) {
        free(ref_prompt_logits); free(ref_next_logits); free(got_logits); free(hist_buf);
        return 1;
    }
    memcpy(hist_buf, tids, (size_t)nt * sizeof(int32_t));

    /* Step 1: Uninterrupted reference baseline (prompt + 4 greedy decode steps) */
    if (q4_engine_reset_kv(eng) != 0 ||
        q4_engine_forward(eng, tids, nt, 0u, hist_buf, nt, false, false, ref_prompt_logits) != 0) {
        fprintf(stderr, "[q4-npu] ERROR: reference prompt forward failed\n");
        free(ref_prompt_logits); free(ref_next_logits); free(got_logits); free(hist_buf);
        return 1;
    }
    int32_t ref_toks[4] = {0, 0, 0, 0};
    int32_t cur_tok = q4_argmax_f32(ref_prompt_logits, vocab);
    for (uint32_t s = 0u; s < n_decode_check; s++) {
        ref_toks[s] = cur_tok;
        hist_buf[nt + s] = cur_tok;
        float *dst_l = (s == 0u) ? ref_next_logits : got_logits;
        if (q4_engine_forward(eng, &cur_tok, 1u, nt + s, hist_buf, (size_t)(nt + s + 1u),
                              false, false, dst_l) != 0) {
            fprintf(stderr, "[q4-npu] ERROR: reference decode step %u failed\n", s);
            free(ref_prompt_logits); free(ref_next_logits); free(got_logits); free(hist_buf);
            return 1;
        }
        cur_tok = q4_argmax_f32(dst_l, vocab);
    }

    char ref_sha[65];
    q4_sha256_hex(ref_next_logits, (size_t)vocab * sizeof(float), ref_sha);

    /* Position live engine right at end of prompt (kv_pos == nt) ready for cycle 0 */
    if (q4_engine_reset_kv(eng) != 0 ||
        q4_engine_forward(eng, tids, nt, 0u, tids, nt, false, false, got_logits) != 0) {
        fprintf(stderr, "[q4-npu] ERROR: initial prompt replay failed\n");
        free(ref_prompt_logits); free(ref_next_logits); free(got_logits); free(hist_buf);
        return 1;
    }

    bool all_zero_ulp        = true;
    bool all_greedy          = true;
    bool all_ngram_ok        = true;
    bool all_epoch_distinct  = true;
    bool all_release_proof   = true;
    bool all_backend_match   = true;
    bool fd_leaked           = false;
    int  base_susp_fd = -1;
    double max_susp_ms = 0.0;
    double max_res_ms  = 0.0;
    double min_reclaim_mb = 1e9;
    bool any_reclaim = false;
    bool fatal_err = false;

    char initial_backend[32];
    snprintf(initial_backend, sizeof(initial_backend), "%s",
             q4_engine_hw_info(eng)->backend[0] ? q4_engine_hw_info(eng)->backend : "cpu-ref");

    const int32_t exp_ng[3] = {
        (nt >= 3u) ? tids[nt - 3u] : -1,
        (nt >= 2u) ? tids[nt - 2u] : -1,
        (nt >= 1u) ? tids[nt - 1u] : -1
    };

    for (uint32_t it = 0u; it < n_iters; it++) {
        q4_sys_info_t si_pre;
        q4_read_sys_info(&si_pre);
        const int fd_pre = count_open_fds();
        char backend_before[32];
        snprintf(backend_before, sizeof(backend_before), "%s",
                 q4_engine_hw_info(eng)->backend[0] ? q4_engine_hw_info(eng)->backend : "cpu-ref");

        const uint64_t epoch_pre = q4_engine_get_owner_epoch(eng);
        const uint64_t t_s0 = q4_now_ns();
        q4_suspend_stats_t sstats;
        memset(&sstats, 0, sizeof(sstats));
        if (q4_engine_export_live_state_file(eng, state_path, &sstats) != 0) {
            fprintf(stderr, "[q4-npu] ERROR: iter %u export_live_state_file('%s') failed (backend=%s)\n",
                    it, state_path, backend_before);
            fatal_err = true;
            break;
        }
        q4_engine_close_with_proof(eng, &sstats.release_proof);
        eng = NULL;
        *io_eng = NULL;
        q4_purge_allocator_memory();
        const double suspend_ms = (double)(q4_now_ns() - t_s0) * 1e-6;
        const bool proof_ok = (epoch_pre > 0ULL) &&
                              (sstats.release_proof.owner_epoch == epoch_pre) &&
                              (sstats.release_proof.vtcm_released == 1u) &&
                              (sstats.release_proof.hmx_released == 1u) &&
                              (sstats.release_proof.vulkan_destroyed == 1u) &&
                              (sstats.release_proof.dmabuf_slabs_freed == 1u);
        if (!proof_ok) all_release_proof = false;

        q4_sys_info_t si_susp;
        q4_read_sys_info(&si_susp);
        const int fd_susp = count_open_fds();
        const double reclaim_mb = si_susp.mem_avail_mb - si_pre.mem_avail_mb;

        if (base_susp_fd < 0 && fd_susp >= 0) base_susp_fd = fd_susp;
        /* #1120: Check FD leaks on suspended FD baseline (allow adaptive dma40 T2 slab count on resume
         * to track live OS MemAvailable without false positives while catching any unclosed FD). */
        const bool it_fd_leak = (it > 0u && base_susp_fd >= 0 && fd_susp > base_susp_fd + 1);

        const uint64_t t_r0 = q4_now_ns();
        q4_engine_config_t rcfg = *ecfg;
        rcfg.fast_resume_async_t2 = true;
        eng = q4_engine_open(&rcfg);
        *io_eng = eng;
        if (!eng) {
            fprintf(stderr, "[q4-npu] ERROR: iter %u q4_engine_open failed on resume (mem_avail=%.1f MB)\n",
                    it, si_susp.mem_avail_mb);
            fatal_err = true;
            break;
        }
        char backend_after[32];
        snprintf(backend_after, sizeof(backend_after), "%s",
                 q4_engine_hw_info(eng)->backend[0] ? q4_engine_hw_info(eng)->backend : "cpu-ref");
        const bool backend_match = (strcmp(backend_after, initial_backend) == 0);
        if (!backend_match) {
            all_backend_match = false;
            fprintf(stderr,
                    "[q4-npu] ERROR: iter %u backend changed across suspend/resume ('%s' -> '%s', "
                    "mem_avail_suspended=%.1f MB, mem_reclaimed=%.1f MB) — failing immediately!\n",
                    it, initial_backend, backend_after, si_susp.mem_avail_mb, reclaim_mb);
            fatal_err = true;
            break;
        }
        int imp_rc = q4_engine_import_live_state_file(eng, state_path);
        if (imp_rc != 0) {
            fprintf(stderr,
                    "[q4-npu] ERROR: iter %u import_live_state_file('%s') failed rc=%d "
                    "(backend=%s mem_avail_suspended=%.1f MB state_bytes=%llu)\n",
                    it, state_path, imp_rc, backend_after, si_susp.mem_avail_mb,
                    (unsigned long long)sstats.state_bytes_written);
            fatal_err = true;
            break;
        }
        const uint64_t epoch_post = q4_engine_get_owner_epoch(eng);
        const bool epoch_distinct = (epoch_post > epoch_pre);
        if (!epoch_distinct) all_epoch_distinct = false;
        const double resume_ms = (double)(q4_now_ns() - t_r0) * 1e-6;
        const int fd_res = count_open_fds();
        if (it_fd_leak) fd_leaked = true;

        /* Verify exact restored kv_pos, hist_len, and 3-token Engram rolling window */
        int32_t got_ng[3] = { -1, -1, -1 };
        uint32_t got_hlen = 0u;
        q4_engine_get_last_ngram(eng, got_ng, &got_hlen);
        const uint32_t got_kv_pos = q4_engine_kv_pos(eng);
        bool ngram_ok = (got_kv_pos == nt) &&
                        (got_hlen == nt) &&
                        (got_ng[0] == exp_ng[0] && got_ng[1] == exp_ng[1] && got_ng[2] == exp_ng[2]);
        if (!ngram_ok) {
            all_ngram_ok = false;
            fprintf(stderr,
                    "[q4-npu] ERROR: iter %u ngram/pos mismatch: kv_pos=%u (exp %u) hist_len=%u (exp %u) "
                    "ngram=[%d,%d,%d] (exp [%d,%d,%d]) backend=%s\n",
                    it, got_kv_pos, nt, got_hlen, nt,
                    got_ng[0], got_ng[1], got_ng[2], exp_ng[0], exp_ng[1], exp_ng[2], backend_after);
        }

        /* Verify 0-ULP next-token logits + 4-token greedy parity */
        bool greedy_ok = true;
        bool zero_ulp  = false;
        float max_diff = 0.0f;
        char got_sha[65] = {0};

        int32_t step_tok = ref_toks[0];
        for (uint32_t s = 0u; s < n_decode_check; s++) {
            if (step_tok != ref_toks[s]) greedy_ok = false;
            hist_buf[nt + s] = step_tok;
            if (q4_engine_forward(eng, &step_tok, 1u, nt + s, hist_buf, (size_t)(nt + s + 1u),
                                  false, false, got_logits) != 0) {
                fprintf(stderr, "[q4-npu] ERROR: iter %u post-resume decode step %u failed\n", it, s);
                fatal_err = true;
                break;
            }
            if (s == 0u) {
                zero_ulp = (memcmp(got_logits, ref_next_logits, (size_t)vocab * sizeof(float)) == 0);
                for (uint32_t v = 0u; v < vocab; v++) {
                    float d = fabsf(got_logits[v] - ref_next_logits[v]);
                    if (d > max_diff || !(d == d)) max_diff = d;
                }
                q4_sha256_hex(got_logits, (size_t)vocab * sizeof(float), got_sha);
            }
            step_tok = q4_argmax_f32(got_logits, vocab);
        }
        if (fatal_err) break;
        if (!zero_ulp)  all_zero_ulp = false;
        if (!greedy_ok) all_greedy   = false;
        if (suspend_ms > max_susp_ms) max_susp_ms = suspend_ms;
        if (resume_ms  > max_res_ms)  max_res_ms  = resume_ms;
        if (!any_reclaim || reclaim_mb < min_reclaim_mb) {
            min_reclaim_mb = reclaim_mb;
            any_reclaim    = true;
        }

        printf("{\"test\":\"suspend_resume_iter\",\"iter\":%u,\"seq_len\":%u,"
               "\"backend_before\":\"%s\",\"backend_after\":\"%s\",\"backend_match\":%s,"
               "\"owner_epoch_before\":%llu,\"owner_epoch_after\":%llu,"
               "\"epoch_distinct\":%s,\"release_proof_ok\":%s,"
               "\"state_bytes\":%llu,\"suspend_ms\":%.2f,\"resume_ms\":%.2f,"
               "\"mem_avail_before_mb\":%.1f,\"mem_avail_suspended_mb\":%.1f,"
               "\"mem_reclaimed_mb\":%.1f,\"rss_suspended_mb\":%.1f,"
               "\"fd_before\":%d,\"fd_suspended\":%d,\"fd_resumed\":%d,\"fd_leak\":%s,"
               "\"ngram_ok\":%s,\"zero_ulp\":%s,\"max_abs_diff\":%.9g,\"greedy_match\":%s,"
               "\"ref_sha256\":\"%s\",\"got_sha256\":\"%s\"}\n",
               it, nt,
               backend_before, backend_after, backend_match ? "true" : "false",
               (unsigned long long)epoch_pre, (unsigned long long)epoch_post,
               epoch_distinct ? "true" : "false", proof_ok ? "true" : "false",
               (unsigned long long)sstats.state_bytes_written,
               suspend_ms, resume_ms,
               si_pre.mem_avail_mb, si_susp.mem_avail_mb, reclaim_mb, si_susp.vm_rss_mb,
               fd_pre, fd_susp, fd_res, it_fd_leak ? "true" : "false",
               ngram_ok ? "true" : "false", zero_ulp ? "true" : "false",
               (double)max_diff, greedy_ok ? "true" : "false",
               ref_sha, got_sha);
        fflush(stdout);

        if (it + 1u < n_iters) {
            if (q4_engine_reset_kv(eng) != 0 ||
                q4_engine_forward(eng, tids, nt, 0u, tids, nt, false, false, got_logits) != 0) {
                fprintf(stderr, "[q4-npu] ERROR: iter %u prompt reset/replay failed\n", it);
                fatal_err = true;
                break;
            }
        }
    }

    (void)unlink(state_path);
    free(ref_prompt_logits);
    free(ref_next_logits);
    free(got_logits);
    free(hist_buf);

    const bool pass = !fatal_err && all_backend_match && all_zero_ulp && all_greedy && all_ngram_ok &&
                      all_epoch_distinct && all_release_proof && !fd_leaked;
    printf("{\"test\":\"suspend_resume\",\"backend\":\"%s\",\"iters\":%u,"
           "\"all_backend_match\":%s,\"all_zero_ulp\":%s,"
           "\"all_greedy_match\":%s,\"all_ngram_ok\":%s,"
           "\"all_epoch_distinct\":%s,\"all_release_proof_ok\":%s,\"fd_leaked\":%s,"
           "\"max_suspend_ms\":%.2f,\"max_resume_ms\":%.2f,\"min_mem_reclaimed_mb\":%.1f,"
           "\"pass\":%s}\n",
           initial_backend, n_iters,
           all_backend_match  ? "true" : "false",
           all_zero_ulp       ? "true" : "false",
           all_greedy         ? "true" : "false",
           all_ngram_ok       ? "true" : "false",
           all_epoch_distinct ? "true" : "false",
           all_release_proof  ? "true" : "false",
           fd_leaked          ? "true" : "false",
           max_susp_ms, max_res_ms, any_reclaim ? min_reclaim_mb : 0.0,
           pass ? "true" : "false");
    fflush(stdout);
    return pass ? 0 : 1;
}

int main(int argc, char **argv) {
    q4_runtime_init_env();
    q4_install_signal_handlers();

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    q4_gen_params_t gp;
    q4_gen_params_default(&gp);

    bool mode_serve = false, mode_bench = false, mode_inter = false;
    bool mode_info = false, mode_abba = false, mode_nop_check = false, allow_special = false;
    bool mode_bench_gdn_pp = false;
    bool mode_bench_vk_qsa_tile = false;
    uint32_t test_suspend_iters = 0u;
    const char *suspend_state_path = "/data/local/tmp/q4_suspend_test.q4state";
    int  bench_kernel_id = -1;
    uint32_t bench_kernel_k = 64u;
    uint32_t bench_kernel_iters = 10u;
    bool idle_power_explicit = false;
    const char *tokenize_str = NULL;
    const char *host = "127.0.0.1";
    uint16_t port = 8080;
    const char *api_key = NULL;
    bool v8_reflex_explicit = false, v8_reflex_val = false;
    bool v8_auto_effort_explicit = false, v8_auto_effort_val = false;
    bool v8_noise_gate_explicit = false, v8_noise_gate_val = false;
    bool v8_auto_notes_explicit = false, v8_auto_notes_val = false;
    const char *v8_notes_db = NULL;
    const char *engram_warmseed_path = NULL;
    const char *prompt = NULL;
    const char *prompt_file = NULL;
    const char *attach_files[Q4_CLI_MAX_ATTACH_FILES];
    size_t      n_attach_files = 0u;
    const char *sys_prompt = NULL;
    const char *bench_prefill = "512,1780,4096";
    int bench_decode = 128;
    const char *bench_json = NULL;
    const char *verify_dir = NULL;
    const char *verify_tokens_csv = NULL;
    const char *img_paths[Q4_VIS_MAX_IMAGES_PER_REQ];
    uint32_t    n_images = 0u;
    typedef enum { VID_SRC_FRAMES = 0, VID_SRC_DIR = 1, VID_SRC_FILE = 2 } cli_vid_kind_t;
    struct { cli_vid_kind_t kind; const char *arg; } vid_srcs[8];
    uint32_t    n_videos = 0u;
    double      video_fps = Q4_VIS_DEFAULT_VIDEO_FPS;
    uint32_t    video_max_frames = Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES;
    uint64_t    video_max_pixels = 0ULL;
    const char *tools_path = NULL;
    q4_tool_choice_kind_t tool_choice = Q4_TOOL_CHOICE_AUTO;
    const char *forced_tool_name = NULL;
    bool        parallel_tool_calls = true;
    bool        preserve_thinking = true;
    bool        cli_json_tools = false;
    const char *vis_dump_emb = NULL;
    bool use_color = isatty(STDOUT_FILENO) != 0;

    /* Environment defaults for V8 live Engram PLE LRU & Q4WS v1 warm-seed (overridden by CLI flags). */
    {
        const char *env_lru_mb = getenv("HARMONY_ENGRAM_LRU_MB");
        if (env_lru_mb && env_lru_mb[0]) {
            char *endp = NULL;
            errno = 0;
            unsigned long mb = strtoul(env_lru_mb, &endp, 10);
            if (!(env_lru_mb[0] >= '0' && env_lru_mb[0] <= '9') ||
                errno == ERANGE || !endp || *endp != '\0' ||
                mb > (unsigned long)Q4_PLE_LRU_MAX_BUDGET_MB) {
                fprintf(stderr, "Invalid HARMONY_ENGRAM_LRU_MB='%s' (use 0..%u)\n",
                        env_lru_mb, Q4_PLE_LRU_MAX_BUDGET_MB);
                return 2;
            }
            ecfg.engram_cache_mb          = (uint32_t)mb;
            ecfg.engram_cache_mb_explicit = true;
        }
        const char *env_ws = getenv("HARMONY_ENGRAM_WARMSEED");
        if (env_ws && env_ws[0]) {
            engram_warmseed_path = env_ws;
        }
    }

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define NEED_ARG() do { if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a); return 2; } } while(0)
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(a, "--version") == 0) { printf("q4-npu %s\n", Q4_VERSION_STR); return 0; }
        else if (strcmp(a, "--model") == 0) { NEED_ARG(); ecfg.model_path = argv[++i]; }
        else if (strcmp(a, "--engram") == 0) { NEED_ARG(); ecfg.engram_path = argv[++i]; }
        else if (strcmp(a, "--tokenizer") == 0) { NEED_ARG(); ecfg.tokenizer_path = argv[++i]; }
        else if (strcmp(a, "--dflash2") == 0) { NEED_ARG(); ecfg.dflash2_path = argv[++i]; }
        else if (strcmp(a, "--dfly2") == 0) { NEED_ARG(); ecfg.dfly2_path = argv[++i]; }
        else if (strcmp(a, "--dfly2-shortlist-m") == 0) {
            NEED_ARG();
            const char *mv = argv[++i];
            char *endp = NULL;
            if (!mv[0] || mv[0] == '-') {
                fprintf(stderr, "Invalid --dfly2-shortlist-m (use %u..%u)\n",
                        Q4_DFLY2_MIN_SHORTLIST_M, Q4_DFLY2_MAX_SHORTLIST_M);
                return 2;
            }
            unsigned long m = strtoul(mv, &endp, 10);
            if (!endp || *endp != '\0' ||
                m < (unsigned long)Q4_DFLY2_MIN_SHORTLIST_M ||
                m > (unsigned long)Q4_DFLY2_MAX_SHORTLIST_M) {
                fprintf(stderr, "Invalid --dfly2-shortlist-m (use %u..%u)\n",
                        Q4_DFLY2_MIN_SHORTLIST_M, Q4_DFLY2_MAX_SHORTLIST_M);
                return 2;
            }
            ecfg.dfly2_shortlist_m          = (uint32_t)m;
            ecfg.dfly2_shortlist_m_explicit = true;
        }
        else if (strcmp(a, "--mtp") == 0) { NEED_ARG(); ecfg.mtp_path = argv[++i]; }
        else if (strcmp(a, "--vision") == 0) { NEED_ARG(); ecfg.vision_path = argv[++i]; }
        else if (strcmp(a, "--image") == 0) {
            NEED_ARG();
            if (n_images >= Q4_VIS_MAX_IMAGES_PER_REQ) {
                fprintf(stderr, "Too many --image flags (max %u)\n", Q4_VIS_MAX_IMAGES_PER_REQ);
                return 2;
            }
            img_paths[n_images++] = argv[++i];
        }
        else if (strcmp(a, "--vision-backend") == 0) {
            NEED_ARG();
            if (!q4_vis_backend_from_str(argv[++i], &ecfg.vision_backend)) {
                fprintf(stderr, "Invalid --vision-backend (use auto|npu|gpu|cpu)\n"); return 2;
            }
        }
        else if (strcmp(a, "--vision-min-pixels") == 0) {
            NEED_ARG();
            ecfg.vision_min_pixels = (uint32_t)strtoul(argv[++i], NULL, 10);
            ecfg.vision_override_min_pixels = true;
        }
        else if (strcmp(a, "--vision-max-pixels") == 0) {
            NEED_ARG();
            ecfg.vision_max_pixels = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--vision-preset") == 0) {
            NEED_ARG();
            unsigned long tok_p = strtoul(argv[++i], NULL, 10);
            if (tok_p != 64ul && tok_p != 128ul && tok_p != 192ul && tok_p != 256ul &&
                tok_p != 512ul && tok_p != 1024ul) {
                fprintf(stderr, "Invalid --vision-preset (use 64|128|192|256|512|1024)\n"); return 2;
            }
            ecfg.vision_max_pixels = (uint32_t)(tok_p * 1024ul);
        }
        else if (strcmp(a, "--vision-dump-emb") == 0) { NEED_ARG(); vis_dump_emb = argv[++i]; }
        else if (strcmp(a, "--video-frames") == 0 || strcmp(a, "--video-dir") == 0 || strcmp(a, "--video") == 0) {
            NEED_ARG();
            if (n_videos >= 8u) {
                fprintf(stderr, "Too many video flags (max 8)\n"); return 2;
            }
            vid_srcs[n_videos].kind = (strcmp(a, "--video-frames") == 0) ? VID_SRC_FRAMES
                                    : ((strcmp(a, "--video-dir") == 0)   ? VID_SRC_DIR : VID_SRC_FILE);
            vid_srcs[n_videos].arg  = argv[++i];
            n_videos++;
        }
        else if (strcmp(a, "--video-fps") == 0) {
            NEED_ARG();
            double fps = strtod(argv[++i], NULL);
            if (!isfinite(fps) || fps <= 0.0) {
                fprintf(stderr, "Invalid --video-fps (must be > 0.0)\n"); return 2;
            }
            video_fps = fps;
        }
        else if (strcmp(a, "--video-max-frames") == 0) {
            NEED_ARG();
            unsigned long mf = strtoul(argv[++i], NULL, 10);
            if (mf < 1ul || mf > (unsigned long)Q4_VIS_HARD_MAX_FRAMES) {
                fprintf(stderr, "Invalid --video-max-frames (use 1..%u)\n", Q4_VIS_HARD_MAX_FRAMES);
                return 2;
            }
            video_max_frames = (uint32_t)mf;
        }
        else if (strcmp(a, "--video-max-pixels") == 0) {
            NEED_ARG();
            unsigned long long mp = strtoull(argv[++i], NULL, 10);
            if (mp < Q4_VIS_VID_MIN_PIXELS || mp > 469762048ULL) {
                fprintf(stderr, "Invalid --video-max-pixels (use %u..469762048)\n", Q4_VIS_VID_MIN_PIXELS);
                return 2;
            }
            video_max_pixels = (uint64_t)mp;
        }
        else if (strcmp(a, "--tools") == 0) { NEED_ARG(); tools_path = argv[++i]; }
        else if (strcmp(a, "--tool-choice") == 0) {
            NEED_ARG();
            if (!q4_tool_choice_parse_cli(argv[++i], &tool_choice, &forced_tool_name)) {
                fprintf(stderr, "Invalid --tool-choice (use auto|none|required|fn:<name>)\n");
                return 2;
            }
        }
        else if (strcmp(a, "--parallel-tool-calls") == 0) {
            NEED_ARG();
            const char *pv = argv[++i];
            if (strcmp(pv, "true") == 0 || strcmp(pv, "1") == 0 || strcmp(pv, "on") == 0) parallel_tool_calls = true;
            else if (strcmp(pv, "false") == 0 || strcmp(pv, "0") == 0 || strcmp(pv, "off") == 0) parallel_tool_calls = false;
            else { fprintf(stderr, "Invalid --parallel-tool-calls (use true|false)\n"); return 2; }
        }
        else if (strcmp(a, "--preserve-thinking") == 0) {
            NEED_ARG();
            const char *pv = argv[++i];
            if (strcmp(pv, "true") == 0 || strcmp(pv, "1") == 0 || strcmp(pv, "on") == 0) preserve_thinking = true;
            else if (strcmp(pv, "false") == 0 || strcmp(pv, "0") == 0 || strcmp(pv, "off") == 0) preserve_thinking = false;
            else { fprintf(stderr, "Invalid --preserve-thinking (use true|false|on|off)\n"); return 2; }
        }
        else if (strcmp(a, "--no-preserve-thinking") == 0) { preserve_thinking = false; }
        else if (strcmp(a, "--json") == 0) { cli_json_tools = true; }
        else if (strcmp(a, "--expert-profile") == 0) { NEED_ARG(); ecfg.expert_profile_in = argv[++i]; }
        else if (strcmp(a, "--save-profile") == 0) { NEED_ARG(); ecfg.expert_profile_out = argv[++i]; }
        else if (strcmp(a, "--ram-budget-mb") == 0) { NEED_ARG(); ecfg.ram_budget_mb = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(a, "--max-context") == 0) { NEED_ARG(); ecfg.max_context = (uint32_t)strtoul(argv[++i], NULL, 10); }
        else if (strcmp(a, "--kv-resident-toks") == 0 || strcmp(a, "--kv-resident") == 0) {
            NEED_ARG();
            ecfg.kv_resident_toks = (uint32_t)strtoul(argv[++i], NULL, 10);
            ecfg.kv_resident_toks_explicit = true;
        }
        else if (strcmp(a, "--kv-spill-file") == 0) { NEED_ARG(); ecfg.kv_spill_file = argv[++i]; }
        else if (strcmp(a, "--info") == 0) { mode_info = true; }
        else if (strcmp(a, "--abba") == 0) { mode_abba = true; }
        else if (strcmp(a, "--nop-perturb-check") == 0) { mode_nop_check = true; }
        else if (strcmp(a, "--tokenize") == 0) { NEED_ARG(); tokenize_str = argv[++i]; }
        else if (strcmp(a, "--allow-special") == 0) { allow_special = true; }
        else if (strcmp(a, "--kv-fmt") == 0 || strcmp(a, "--kv") == 0) {
            NEED_ARG();
            if (strcmp(argv[i + 1], "auto") == 0) {
                ecfg.kv_format_explicit = false;
                i++;
            } else if (!q4_kv_fmt_from_str(argv[++i], &ecfg.kv_format)) {
                fprintf(stderr, "Invalid --kv-fmt (use auto|fp16|int8|bf16|k8v4)\n"); return 2;
            } else {
                ecfg.kv_format_explicit = true;
            }
        }
        else if (strcmp(a, "--io-threads") == 0) { NEED_ARG(); ecfg.io_threads = atoi(argv[++i]); }
        else if (strcmp(a, "--engram-threads") == 0) { NEED_ARG(); ecfg.engram_threads = atoi(argv[++i]); }
        else if (strcmp(a, "--engram-lru-mb") == 0 ||
                 strcmp(a, "--engram-cache-mb") == 0 ||
                 strcmp(a, "--ple-cache-mb") == 0) {
            NEED_ARG();
            const char *mv = argv[++i];
            char *endp = NULL;
            errno = 0;
            unsigned long mb = strtoul(mv, &endp, 10);
            if (!(mv[0] >= '0' && mv[0] <= '9') ||
                errno == ERANGE || !endp || *endp != '\0' ||
                mb > (unsigned long)Q4_PLE_LRU_MAX_BUDGET_MB) {
                fprintf(stderr, "Invalid %s '%s' (use 0..%u)\n",
                        a, mv, Q4_PLE_LRU_MAX_BUDGET_MB);
                return 2;
            }
            ecfg.engram_cache_mb = (uint32_t)mb;
            ecfg.engram_cache_mb_explicit = true;
        }
        else if (strcmp(a, "--engram-warmseed") == 0) {
            NEED_ARG();
            engram_warmseed_path = argv[++i];
        }
        else if (strcmp(a, "--prefill-cold-admit") == 0) {
            NEED_ARG();
            const char *pv = argv[++i];
            if (strcmp(pv, "0") == 0) ecfg.prefill_cold_admit = false;
            else if (strcmp(pv, "1") == 0) ecfg.prefill_cold_admit = true;
            else { fprintf(stderr, "Invalid --prefill-cold-admit (use 0|1)\n"); return 2; }
        }
        else if (strcmp(a, "--layer-major") == 0) {
            NEED_ARG();
            const char *lv = argv[++i];
            if (strcmp(lv, "0") == 0) ecfg.layer_major_prefill = false;
            else if (strcmp(lv, "1") == 0) ecfg.layer_major_prefill = true;
            else { fprintf(stderr, "Invalid --layer-major (use 0|1)\n"); return 2; }
        }
        else if (strcmp(a, "--prefill-mode") == 0) {
            NEED_ARG();
            if (!q4_prefill_mode_from_str(argv[++i], &ecfg.prefill_mode)) {
                fprintf(stderr, "Invalid --prefill-mode (use chunked|two-pass)\n"); return 2;
            }
        }
        else if (strcmp(a, "--k-super") == 0) {
            NEED_ARG();
            const char *kv = argv[++i];
            char *endp = NULL;
            if (!kv[0] || kv[0] == '-') {
                fprintf(stderr, "Invalid --k-super (use 512|1024|2048)\n"); return 2;
            }
            unsigned long ks = strtoul(kv, &endp, 10);
            if (!endp || *endp != '\0' || !q4_k_super_is_valid((uint32_t)ks)) {
                fprintf(stderr, "Invalid --k-super (use 512|1024|2048)\n"); return 2;
            }
            ecfg.k_super = (uint32_t)ks;
        }
        else if (strcmp(a, "--loop") == 0) { NEED_ARG(); ecfg.loop_path = argv[++i]; }
        else if (strcmp(a, "--dense-overlay") == 0) { NEED_ARG(); ecfg.dense_overlay_path = argv[++i]; }
        else if (strcmp(a, "--lm-head-w2") == 0) { NEED_ARG(); ecfg.lm_head_w2_path = argv[++i]; }
        else if (strcmp(a, "--loop-mode") == 0) {
            NEED_ARG();
            if (!q4_loop_mode_from_str(argv[++i], &ecfg.loop_mode)) {
                fprintf(stderr, "Invalid --loop-mode (use off|auto|t2|t3)\n"); return 2;
            }
            ecfg.loop_mode_explicit = true;
        }
        else if (strcmp(a, "--loop-tau1") == 0) {
            NEED_ARG();
            const char *ts = argv[++i];
            char *endp = NULL;
            float v = strtof(ts, &endp);
            if (!ts[0] || !endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 4.0f) {
                fprintf(stderr, "Invalid --loop-tau1 (use 0.0..4.0)\n"); return 2;
            }
            ecfg.loop_tau1 = v;
        }
        else if (strcmp(a, "--loop-tau2") == 0) {
            NEED_ARG();
            const char *ts = argv[++i];
            char *endp = NULL;
            float v = strtof(ts, &endp);
            if (!ts[0] || !endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 4.0f) {
                fprintf(stderr, "Invalid --loop-tau2 (use 0.0..4.0)\n"); return 2;
            }
            ecfg.loop_tau2 = v;
        }
        else if (strcmp(a, "--loop-guard") == 0) {
            NEED_ARG();
            const char *lv = argv[++i];
            char *endp = NULL;
            if (!lv[0] || lv[0] == '-') {
                fprintf(stderr, "Invalid --loop-guard (use 0..64)\n"); return 2;
            }
            unsigned long lg = strtoul(lv, &endp, 10);
            if (!endp || *endp != '\0' || lg > 64ul) {
                fprintf(stderr, "Invalid --loop-guard (use 0..64)\n"); return 2;
            }
            gp.loop_guard = (uint32_t)lg;
        }
        else if (strcmp(a, "--idle-power-ms") == 0) {
            NEED_ARG(); ecfg.idle_power_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
            idle_power_explicit = true;
        }
        else if (strcmp(a, "--prefix-cache-dir") == 0) { NEED_ARG(); ecfg.prefix_cache_dir = argv[++i]; }
        else if (strcmp(a, "--state-cache-dir") == 0) { NEED_ARG(); ecfg.state_cache_dir = argv[++i]; }
        else if (strcmp(a, "--state-cache-max-mb") == 0) {
            NEED_ARG();
            const char *mv = argv[++i];
            char *endp = NULL;
            if (!mv[0] || mv[0] == '-') {
                fprintf(stderr, "Invalid --state-cache-max-mb (use >= 1)\n");
                return 2;
            }
            unsigned long mb = strtoul(mv, &endp, 10);
            if (!endp || *endp != '\0' || mb < 1ul || mb > 1048576ul) {
                fprintf(stderr, "Invalid --state-cache-max-mb (use 1..1048576)\n");
                return 2;
            }
            ecfg.state_cache_max_mb = (uint32_t)mb;
        }
        else if (strcmp(a, "--prefix-cache-ram-slots") == 0) {
            NEED_ARG();
            const char *rv = argv[++i];
            char *endp = NULL;
            if (!rv[0] || rv[0] == '-') {
                fprintf(stderr, "Invalid --prefix-cache-ram-slots (use 0..%u)\n", Q4_PREFIX_CACHE_MAX_RAM_SLOTS);
                return 2;
            }
            unsigned long rs = strtoul(rv, &endp, 10);
            if (!endp || *endp != '\0' || rs > (unsigned long)Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
                fprintf(stderr, "Invalid --prefix-cache-ram-slots (use 0..%u)\n", Q4_PREFIX_CACHE_MAX_RAM_SLOTS);
                return 2;
            }
            ecfg.prefix_cache_ram_slots          = (uint32_t)rs;
            ecfg.prefix_cache_ram_slots_explicit = true;
        }
        else if (strcmp(a, "--prefix-coarse-stride") == 0) {
            NEED_ARG();
            const char *sv = argv[++i];
            char *endp = NULL;
            if (!sv[0] || sv[0] == '-') {
                fprintf(stderr, "Invalid --prefix-coarse-stride (use 0 or %u..%u)\n",
                        Q4_PREFIX_COARSE_STRIDE_MIN, Q4_PREFIX_COARSE_STRIDE_MAX);
                return 2;
            }
            unsigned long st = strtoul(sv, &endp, 10);
            if (!endp || *endp != '\0' ||
                (st != 0ul && (st < (unsigned long)Q4_PREFIX_COARSE_STRIDE_MIN ||
                               st > (unsigned long)Q4_PREFIX_COARSE_STRIDE_MAX))) {
                fprintf(stderr, "Invalid --prefix-coarse-stride (use 0 or %u..%u)\n",
                        Q4_PREFIX_COARSE_STRIDE_MIN, Q4_PREFIX_COARSE_STRIDE_MAX);
                return 2;
            }
            ecfg.prefix_coarse_stride          = (st == 0ul) ? UINT32_MAX : (uint32_t)st;
            ecfg.prefix_coarse_stride_explicit = true;
        }
        else if (strcmp(a, "--no-prefix-coarse") == 0) {
            ecfg.prefix_coarse_stride          = UINT32_MAX;
            ecfg.prefix_coarse_stride_explicit = true;
        }
        else if (strcmp(a, "--prefetch-experts") == 0) {
            NEED_ARG();
            unsigned long pf = strtoul(argv[++i], NULL, 10);
            if (pf > 8ul) {
                fprintf(stderr, "Invalid --prefetch-experts (use 0..8)\n"); return 2;
            }
            ecfg.prefetch_experts = (uint32_t)pf;
        }
        else if (strcmp(a, "--cpu-ref") == 0) { ecfg.cpu_ref_mode = true; }
        else if (strcmp(a, "--ref-c") == 0) { ecfg.dsp_ref_c_kernels = true; }
        else if (strcmp(a, "--nop-perturb") == 0) { ecfg.nop_perturb = true; }
        else if (strcmp(a, "--gdn-hmx-pp") == 0) { ecfg.gdn_hmx_pp = true; ecfg.gdn_hmx_pp_explicit = true; }
        else if (strcmp(a, "--no-gdn-hmx-pp") == 0) { ecfg.gdn_hmx_pp = false; ecfg.gdn_hmx_pp_explicit = true; }
        else if (strcmp(a, "--gdn-state-q8") == 0) {
            ecfg.gdn_state_q8_explicit = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const char *gv = argv[i + 1];
                if (strcmp(gv, "0") == 0 || strcasecmp(gv, "off") == 0 ||
                    strcasecmp(gv, "false") == 0 || strcasecmp(gv, "no") == 0 ||
                    strcasecmp(gv, "fp32") == 0) {
                    ecfg.gdn_state_q8_mode = Q4_GDN_Q8_OFF;
                    i++;
                } else if (strcmp(gv, "1") == 0 || strcasecmp(gv, "on") == 0 ||
                           strcasecmp(gv, "true") == 0 || strcasecmp(gv, "yes") == 0 ||
                           strcasecmp(gv, "q8") == 0 || strcasecmp(gv, "q8_0") == 0) {
                    ecfg.gdn_state_q8_mode = Q4_GDN_Q8_ON;
                    i++;
                } else if (strcasecmp(gv, "auto") == 0) {
                    ecfg.gdn_state_q8_mode = Q4_GDN_Q8_AUTO;
                    i++;
                } else {
                    ecfg.gdn_state_q8_mode = Q4_GDN_Q8_ON;
                }
            } else {
                ecfg.gdn_state_q8_mode = Q4_GDN_Q8_ON;
            }
        }
        else if (strcmp(a, "--no-gdn-state-q8") == 0) {
            ecfg.gdn_state_q8_mode     = Q4_GDN_Q8_OFF;
            ecfg.gdn_state_q8_explicit = true;
        }
        else if (strcmp(a, "--hmx-dense-low-m") == 0) { ecfg.hmx_dense_low_m = true; ecfg.hmx_dense_low_m_explicit = true; }
        else if (strcmp(a, "--no-hmx-dense-low-m") == 0) { ecfg.hmx_dense_low_m = false; ecfg.hmx_dense_low_m_explicit = true; }
        else if (strcmp(a, "--no-dcvs-latency") == 0) { ecfg.dsp_no_dcvs_latency = true; ecfg.dsp_no_dcvs_latency_explicit = true; }
        else if (strcmp(a, "--gpu-pass-b") == 0) { ecfg.gpu_pass_b = true; ecfg.gpu_pass_b_explicit = true; }
        else if (strcmp(a, "--no-gpu-pass-b") == 0) { ecfg.gpu_pass_b = false; ecfg.gpu_pass_b_explicit = true; }
        else if (strcmp(a, "--gpu-prefill-stripe") == 0) { ecfg.gpu_prefill_stripe = true; ecfg.gpu_prefill_stripe_explicit = true; }
        else if (strcmp(a, "--no-gpu-prefill-stripe") == 0) { ecfg.gpu_prefill_stripe = false; ecfg.gpu_prefill_stripe_explicit = true; }
        else if (strcmp(a, "--vk-qsa-tile") == 0) { ecfg.vk_qsa_tile = true; ecfg.vk_qsa_tile_explicit = true; }
        else if (strcmp(a, "--no-vk-qsa-tile") == 0) { ecfg.vk_qsa_tile = false; ecfg.vk_qsa_tile_explicit = true; }
        else if (strcmp(a, "--bench-vk-qsa-tile") == 0) { mode_bench_vk_qsa_tile = true; }
        else if (strcmp(a, "--kv-grow-reserve") == 0) {
            NEED_ARG();
            char *endp = NULL;
            long pct = strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || pct < 15L || pct > 85L) {
                fprintf(stderr, "Invalid --kv-grow-reserve (use 15..85)\n");
                return 2;
            }
            ecfg.kv_grow_hot_reserve_frac = (double)pct / 100.0;
        }
        else if (strcmp(a, "--gpu-pass-b-frac") == 0) {
            NEED_ARG();
            char *endp = NULL;
            long gpf = strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || gpf < 0L || gpf > (long)Q4_GPU_PASS_B_FRAC_MAX) {
                fprintf(stderr, "Invalid --gpu-pass-b-frac (use 0..%u)\n", Q4_GPU_PASS_B_FRAC_MAX);
                return 2;
            }
            ecfg.gpu_pass_b_frac = (uint32_t)gpf;
            ecfg.gpu_pass_b_frac_explicit = true;
        }
        else if (strcmp(a, "--prefetch-d05") == 0) {
            NEED_ARG();
            const char *mval = argv[++i];
            if (strcasecmp(mval, "off") != 0 && strcasecmp(mval, "on") != 0 &&
                strcasecmp(mval, "auto") != 0) {
                fprintf(stderr, "Invalid --prefetch-d05 '%s' (use off|on|auto)\n", mval);
                return 2;
            }
            ecfg.prefetch_d05 = q4_parse_prefetch_d05_mode(mval, Q4_D05_OFF);
            ecfg.prefetch_d05_explicit = true;
        }
        else if (strcmp(a, "--bench-gdn-hmx-pp") == 0) { mode_bench_gdn_pp = true; }
        else if (strcmp(a, "--bench-kernel") == 0) {
            NEED_ARG();
            bench_kernel_id = atoi(argv[++i]);
        }
        else if (strcmp(a, "--bench-kernel-k") == 0) {
            NEED_ARG();
            bench_kernel_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        }
        else if (strcmp(a, "--bench-kernel-iters") == 0) {
            NEED_ARG();
            bench_kernel_iters = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (bench_kernel_iters == 0u) bench_kernel_iters = 1u;
        }
        else if (strcmp(a, "--shortlist") == 0) { ecfg.lm_head_shortlist = true; }
        else if (strcmp(a, "--shortlist-k") == 0) {
            NEED_ARG();
            const char *sv = argv[++i];
            char *endp = NULL;
            if (!sv[0] || sv[0] == '-') {
                fprintf(stderr, "Invalid --shortlist-k (use %u..%u)\n",
                        Q4_SHORTLIST_K_MIN, Q4_SHORTLIST_K_MAX);
                return 2;
            }
            unsigned long sk = strtoul(sv, &endp, 10);
            if (!endp || *endp != '\0' || sk < Q4_SHORTLIST_K_MIN || sk > Q4_SHORTLIST_K_MAX) {
                fprintf(stderr, "Invalid --shortlist-k (use %u..%u)\n",
                        Q4_SHORTLIST_K_MIN, Q4_SHORTLIST_K_MAX);
                return 2;
            }
            ecfg.shortlist_k = (uint32_t)sk;
        }
        else if (strcmp(a, "--no-shortlist") == 0) { ecfg.lm_head_shortlist = false; }
        else if (strcmp(a, "--moe-top-k") == 0) {
            NEED_ARG();
            const char *mv = argv[++i];
            char *endp = NULL;
            if (!mv[0] || mv[0] == '-') {
                fprintf(stderr, "Invalid --moe-top-k (use 1..%u)\n", Q4_MOE_MAX_TOP_K); return 2;
            }
            unsigned long mk = strtoul(mv, &endp, 10);
            if (!endp || *endp != '\0' || mk < 1ul || mk > (unsigned long)Q4_MOE_MAX_TOP_K) {
                fprintf(stderr, "Invalid --moe-top-k (use 1..%u)\n", Q4_MOE_MAX_TOP_K); return 2;
            }
            ecfg.moe_top_k = (uint8_t)mk;
        }
        else if (strcmp(a, "--moe-norm-cal") == 0) {
            NEED_ARG();
            const char *cv = argv[++i];
            if (strcmp(cv, "off") == 0) {
                ecfg.moe_norm_cal = Q4_MOE_CAL_OFF;
                ecfg.moe_norm_cal_explicit = true;
            } else if (strcmp(cv, "token-alpha") == 0 || strcmp(cv, "token_alpha") == 0) {
                ecfg.moe_norm_cal = Q4_MOE_CAL_TOKEN_ALPHA;
                ecfg.moe_norm_cal_explicit = true;
            } else {
                fprintf(stderr, "Invalid --moe-norm-cal (use off|token-alpha)\n"); return 2;
            }
        }
        else if (strcmp(a, "--allow-ufs-top-k-expand") == 0) { ecfg.allow_ufs_top_k_expand = true; }
        else if (strcmp(a, "--tier2-mode") == 0 || strcmp(a, "--t2") == 0) {
            NEED_ARG();
            if (!q4_tier2_mode_from_str(argv[++i], &ecfg.tier2_mode)) {
                fprintf(stderr, "Invalid --tier2-mode (use hybrid-cpu|dma40|trio|copy)\n"); return 2;
            }
            ecfg.tier2_mode_explicit = true;
        }
        else if (strcmp(a, "--dma40-wb") == 0) { ecfg.dma40_wb = true; }
        else if (strcmp(a, "--gpu-t2-share") == 0) {
            NEED_ARG();
            unsigned long gs = strtoul(argv[++i], NULL, 10);
            if (gs > 100ul) { fprintf(stderr, "Invalid --gpu-t2-share (use 0..100)\n"); return 2; }
            ecfg.gpu_t2_share = (uint32_t)gs;
        }
        else if (strcmp(a, "--prefill-gpu-share") == 0) {
            NEED_ARG();
            unsigned long pgs = strtoul(argv[++i], NULL, 10);
            if (pgs > 80ul) { fprintf(stderr, "Invalid --prefill-gpu-share (use 0..80)\n"); return 2; }
            ecfg.prefill_gpu_share = (uint32_t)pgs;
        }
        else if (strcmp(a, "--layer-slice") == 0) {
            NEED_ARG();
            unsigned long ls = strtoul(argv[++i], NULL, 10);
            if (ls > 40ul) { fprintf(stderr, "Invalid --layer-slice (use 0..40)\n"); return 2; }
            ecfg.layer_slice = (uint32_t)ls;
        }
        else if (strcmp(a, "--prefill-chunk") == 0) {
            NEED_ARG();
            unsigned long pc = strtoul(argv[++i], NULL, 10);
            if (pc < 1ul || pc > Q4_LIVE_MAX_BATCH_K) {
                fprintf(stderr, "Invalid --prefill-chunk (use 1..%u)\n", Q4_LIVE_MAX_BATCH_K); return 2;
            }
            ecfg.prefill_chunk = (uint32_t)pc;
            gp.prefill_chunk   = (uint32_t)pc;
        }
        else if (strcmp(a, "--fastrpc-qos") == 0) {
            NEED_ARG();
            if (!q4_qos_mode_from_str(argv[++i], &ecfg.fastrpc_qos_mode)) {
                fprintf(stderr, "Invalid --fastrpc-qos (use disable|pm|adaptive|poll)\n"); return 2;
            }
        }
        else if (strcmp(a, "--fastrpc-qos-us") == 0) {
            NEED_ARG();
            unsigned long qu = strtoul(argv[++i], NULL, 10);
            if (qu > Q4_FASTRPC_QOS_MAX_US) {
                fprintf(stderr, "[q4-npu] WARN: clamping --fastrpc-qos-us %lu -> %u (NG-HW-16)\n",
                        qu, Q4_FASTRPC_QOS_MAX_US);
                qu = Q4_FASTRPC_QOS_MAX_US;
            }
            ecfg.fastrpc_qos_us = (uint32_t)qu;
        }
        else if (strcmp(a, "--diag-noplewait") == 0) { ecfg.diag_noplewait = true; }
        else if (strcmp(a, "--no-dmabuf-sync") == 0) { ecfg.no_dmabuf_sync = true; }
        else if (strcmp(a, "-v") == 0 || strcmp(a, "--verbose") == 0) { ecfg.verbose = true; }
        else if (strcmp(a, "--serve") == 0) { mode_serve = true; }
        else if (strcmp(a, "--host") == 0) { NEED_ARG(); host = argv[++i]; }
        else if (strcmp(a, "--port") == 0) {
            NEED_ARG();
            const char *ps = argv[++i];
            char *endp = NULL;
            long pv = strtol(ps, &endp, 10);
            if (!ps[0] || !endp || *endp != '\0' || pv < 0 || pv > 65535) {
                fprintf(stderr, "Invalid --port '%s' (use 0..65535)\n", ps);
                return 2;
            }
            port = (uint16_t)pv;
        }
        else if (strcmp(a, "--api-key") == 0) { NEED_ARG(); api_key = argv[++i]; }
        else if (strcmp(a, "--v8-reflex-fastpath") == 0) { v8_reflex_explicit = true; v8_reflex_val = true; }
        else if (strcmp(a, "--no-v8-reflex-fastpath") == 0) { v8_reflex_explicit = true; v8_reflex_val = false; }
        else if (strcmp(a, "--auto-effort") == 0) { v8_auto_effort_explicit = true; v8_auto_effort_val = true; }
        else if (strcmp(a, "--no-auto-effort") == 0) { v8_auto_effort_explicit = true; v8_auto_effort_val = false; }
        else if (strcmp(a, "--v8-noise-gate") == 0) { v8_noise_gate_explicit = true; v8_noise_gate_val = true; }
        else if (strcmp(a, "--no-v8-noise-gate") == 0) { v8_noise_gate_explicit = true; v8_noise_gate_val = false; }
        else if (strcmp(a, "--notes-db") == 0) { NEED_ARG(); v8_notes_db = argv[++i]; }
        else if (strcmp(a, "--auto-notes") == 0) { v8_auto_notes_explicit = true; v8_auto_notes_val = true; }
        else if (strcmp(a, "--no-auto-notes") == 0) { v8_auto_notes_explicit = true; v8_auto_notes_val = false; }
        else if (strcmp(a, "--prompt") == 0 || strcmp(a, "-p") == 0) { NEED_ARG(); prompt = argv[++i]; }
        else if (strcmp(a, "--prompt-file") == 0) { NEED_ARG(); prompt_file = argv[++i]; }
        else if (strcmp(a, "--file") == 0) {
            NEED_ARG();
            if (n_attach_files >= Q4_CLI_MAX_ATTACH_FILES) {
                fprintf(stderr, "Too many --file flags (max %u)\n", Q4_CLI_MAX_ATTACH_FILES);
                return 2;
            }
            attach_files[n_attach_files++] = argv[++i];
        }
        else if (strcmp(a, "-i") == 0 || strcmp(a, "--interactive") == 0) { mode_inter = true; }
        else if (strcmp(a, "--bench") == 0) { mode_bench = true; }
        else if (strcmp(a, "--bench-prefill") == 0) { NEED_ARG(); bench_prefill = argv[++i]; }
        else if (strcmp(a, "--bench-decode") == 0) { NEED_ARG(); bench_decode = atoi(argv[++i]); }
        else if (strcmp(a, "--bench-json") == 0) { NEED_ARG(); bench_json = argv[++i]; }
        else if (strcmp(a, "--test-suspend-resume") == 0) {
            NEED_ARG();
            unsigned long n = strtoul(argv[++i], NULL, 10);
            if (n == 0ul || n > 10000ul) {
                fprintf(stderr, "Invalid --test-suspend-resume (use 1..10000)\n"); return 2;
            }
            test_suspend_iters = (uint32_t)n;
        }
        else if (strcmp(a, "--suspend-state") == 0) { NEED_ARG(); suspend_state_path = argv[++i]; }
        else if (strcmp(a, "--verify-golden") == 0) { NEED_ARG(); verify_dir = argv[++i]; }
        else if (strcmp(a, "--tokens") == 0) { NEED_ARG(); verify_tokens_csv = argv[++i]; }
        else if (strcmp(a, "--system") == 0) { NEED_ARG(); sys_prompt = argv[++i]; }
        else if (strcmp(a, "--think") == 0) {
            NEED_ARG();
            if (!q4_think_from_str(argv[++i], &gp.think_effort)) {
                fprintf(stderr, "Invalid --think value (use off|low|high|xhigh)\n"); return 2;
            }
        } else if (strcmp(a, "--spec") == 0 || strcmp(a, "--speculative") == 0) {
            NEED_ARG();
            if (!q4_spec_from_str(argv[++i], &gp.spec_mode)) {
                fprintf(stderr, "Invalid --spec/--speculative value (use off|mtp|dflash2|dfly2|dmtp|sam|ngram|auto)\n"); return 2;
            }
        } else if (strcmp(a, "--dmtp-conf-min") == 0) {
            NEED_ARG();
            char *endp = NULL;
            float v = strtof(argv[++i], &endp);
            if (!endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 1.0f) {
                fprintf(stderr, "Invalid --dmtp-conf-min (use 0.0..1.0)\n"); return 2;
            }
            gp.dmtp_conf_min = v;
        } else if (strcmp(a, "--drafter") == 0) {
            NEED_ARG();
            q4_drafter_policy_t dp = Q4_DRAFTER_DEFAULT;
            if (!q4_drafter_policy_from_str(argv[++i], &dp)) {
                fprintf(stderr, "Invalid --drafter value (use auto|dflash2|mtp)\n"); return 2;
            }
            gp.drafter_policy = (uint8_t)dp;
        } else if (strcmp(a, "--coupled-sampling") == 0) {
            gp.coupled_sampling = true;
        } else if (strcmp(a, "--no-coupled-sampling") == 0) {
            gp.coupled_sampling = false;
        } else if (strcmp(a, "--ngram-first") == 0) { gp.ngram_first = true; }
        else if (strcmp(a, "--sam-skip-df2") == 0) {
            gp.sam_skip_df2 = true;
            gp.sam_skip_df2_explicit = true;
        }
        else if (strcmp(a, "--no-sam-skip-df2") == 0) {
            gp.sam_skip_df2 = false;
            gp.sam_skip_df2_explicit = true;
        }
        else if (strcmp(a, "--hybrid-spec") == 0) { gp.hybrid_spec = true; }
        else if (strcmp(a, "--sam-max-k") == 0) {
            NEED_ARG();
            unsigned long sk = strtoul(argv[++i], NULL, 10);
            if (sk < 1ul || sk > Q4_SAM_MAX_DRAFT_K) {
                fprintf(stderr, "Invalid --sam-max-k (use 1..%u)\n", Q4_SAM_MAX_DRAFT_K); return 2;
            }
            gp.sam_max_k = (uint32_t)sk;
        }
        else if (strcmp(a, "--draft-n") == 0) { NEED_ARG(); gp.draft_n = atoi(argv[++i]); }
        else if (strcmp(a, "--draft-adaptive") == 0) { gp.draft_adaptive = true; }
        else if (strcmp(a, "--draft-tree") == 0) {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                const char *tv = argv[i + 1];
                if (strcmp(tv, "off") == 0 || strcmp(tv, "none") == 0 ||
                    strcmp(tv, "0") == 0 || strcmp(tv, "false") == 0) {
                    gp.draft_tree = false;
                    i++;
                } else if (strcmp(tv, "on") == 0 || strcmp(tv, "auto") == 0 ||
                           strcmp(tv, "1") == 0 || strcmp(tv, "true") == 0) {
                    gp.draft_tree = true;
                    gp.draft_tree_mode = Q4_DRAFT_TREE_AUTO;
                    i++;
                } else if (strcmp(tv, "spine") == 0) {
                    gp.draft_tree = true;
                    gp.draft_tree_mode = Q4_DRAFT_TREE_SPINE;
                    i++;
                } else if (strcmp(tv, "astra") == 0) {
                    gp.draft_tree = true;
                    gp.draft_tree_mode = Q4_DRAFT_TREE_ASTRA;
                    gp.no_astra_tree = false;
                    i++;
                } else {
                    /* Bare --draft-tree followed by positional arg (backward compatible!) */
                    gp.draft_tree = true;
                    gp.draft_tree_mode = Q4_DRAFT_TREE_AUTO;
                }
            } else {
                gp.draft_tree = true;
                gp.draft_tree_mode = Q4_DRAFT_TREE_AUTO;
            }
        }
        else if (strcmp(a, "--no-draft-tree") == 0) { gp.draft_tree = false; }
        else if (strcmp(a, "--astra-tree") == 0) {
            gp.draft_tree = true;
            gp.draft_tree_mode = Q4_DRAFT_TREE_ASTRA;
            gp.no_astra_tree = false;
        }
        else if (strcmp(a, "--no-astra-tree") == 0) { gp.no_astra_tree = true; }
        else if (strcmp(a, "--draft-temp-scale") == 0) {
            NEED_ARG();
            const char *ds = argv[++i];
            char *endp = NULL;
            float v = strtof(ds, &endp);
            if (!ds[0] || !endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 4.0f) {
                fprintf(stderr, "Invalid --draft-temp-scale (use 0.0..4.0)\n"); return 2;
            }
            gp.draft_temp_scale     = v;
            gp.draft_temp_scale_set = true;
        }
        else if (strcmp(a, "--draft-reach-min") == 0) {
            NEED_ARG();
            const char *rs = argv[++i];
            char *endp = NULL;
            float v = strtof(rs, &endp);
            if (!rs[0] || !endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 0.95f) {
                fprintf(stderr, "Invalid --draft-reach-min (use 0.0..0.95)\n"); return 2;
            }
            gp.draft_reach_min = v;
        }
        else if (strcmp(a, "--spec-schedule") == 0) {
            NEED_ARG();
            if (!q4_spec_schedule_from_str(argv[++i], &gp.spec_schedule)) {
                fprintf(stderr, "Invalid --spec-schedule (use off|dspark)\n"); return 2;
            }
        }
        else if (strcmp(a, "--frspec-vocab") == 0) {
            NEED_ARG();
            ecfg.frspec_vocab_path = argv[++i];
        }
        else if (strcmp(a, "--mtp-window") == 0) { NEED_ARG(); gp.mtp_window = (uint32_t)strtoul(argv[++i], NULL, 10); }
        else if (strcmp(a, "--temp") == 0) { NEED_ARG(); gp.sample.temperature = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--top-p") == 0) { NEED_ARG(); gp.sample.top_p = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--top-k") == 0) { NEED_ARG(); gp.sample.top_k = atoi(argv[++i]); }
        else if (strcmp(a, "--min-p") == 0) { NEED_ARG(); gp.sample.min_p = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--thinking-budget") == 0 || strcmp(a, "--max-think-tokens") == 0) {
            NEED_ARG(); gp.thinking_budget = atoi(argv[++i]);
        }
        else if (strcmp(a, "--think-eos-ban") == 0) { gp.think_eos_ban = true; }
        else if (strcmp(a, "--no-think-eos-ban") == 0) { gp.think_eos_ban = false; }
        else if (strcmp(a, "--rep-penalty") == 0) { NEED_ARG(); gp.sample.repetition_penalty = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--presence-penalty") == 0) { NEED_ARG(); gp.sample.presence_penalty = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--frequency-penalty") == 0) { NEED_ARG(); gp.sample.frequency_penalty = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--grammar-json") == 0) { gp.grammar_mode = Q4_GRAMMAR_JSON; }
        else if (strcmp(a, "--grammar-cua") == 0) { gp.grammar_mode = Q4_GRAMMAR_CUA; }
        else if (strcmp(a, "--grammar") == 0) {
            NEED_ARG();
            if (!q4_grammar_mode_from_str(argv[++i], &gp.grammar_mode)) {
                fprintf(stderr, "Invalid --grammar (use off|json|cua)\n"); return 2;
            }
        }
        else if (strcmp(a, "--greedy") == 0) { gp.sample.temperature = 0.0f; gp.sample.top_k = 1; }
        else if (strcmp(a, "--seed") == 0) { NEED_ARG(); gp.sample.seed = strtoull(argv[++i], NULL, 10); }
        else if (strcmp(a, "--max-tokens") == 0 || strcmp(a, "-n") == 0) { NEED_ARG(); gp.max_tokens = atoi(argv[++i]); }
        else if (strcmp(a, "--no-color") == 0) { use_color = false; }
        else { fprintf(stderr, "Unknown option: %s (try --help)\n", a); return 2; }
        #undef NEED_ARG
    }

    if (mode_serve && !idle_power_explicit) {
        ecfg.idle_power_ms = 15000u; /* Tandem default in --serve (#72/#83); 0 in --bench */
    }
    if (!ecfg.engram_cache_mb_explicit) {
        q4_sys_info_t si_lru;
        q4_read_sys_info(&si_lru);
        uint32_t ram_mb = (si_lru.mem_total_mb > 0.0) ? (uint32_t)si_lru.mem_total_mb : 0u;
        if (ecfg.ram_budget_mb > 0u) {
            /* Respect explicit --ram-budget-mb: keep engram_cache_mb_explicit=false so
             * q4_resolve_engram_cache_mb() applies P0-2 low-RAM tier clamping cleanly
             * (8 MiB <= 4200 MB, 16 MiB <= 6500 MB, 64 MiB > 6500 MB). */
            ecfg.engram_cache_mb = (ecfg.ram_budget_mb <= Q4_LOW_RAM_8GB_BUDGET_MB)
                                 ? Q4_PLE_LRU_DEFAULT_8GB_MB
                                 : q4_engram_lru_default_mb(ram_mb);
        } else {
            ecfg.engram_cache_mb          = q4_engram_lru_default_mb(ram_mb);
            ecfg.engram_cache_mb_explicit = true;
        }
    }
    if ((ecfg.prefix_cache_dir && ecfg.prefix_cache_dir[0]) ||
        (ecfg.state_cache_dir && ecfg.state_cache_dir[0])) {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        ecfg.prefix_cache_ram_slots = q4_prefix_select_default_ram_slots(
            mode_serve, ecfg.prefix_cache_ram_slots_explicit,
            ecfg.prefix_cache_ram_slots, si.mem_total_mb, si.mem_avail_mb);
    }

    /* #1718 EG-B11: standalone --bench-vk-qsa-tile runs with 0 MB model RAM! */
    if (mode_bench_vk_qsa_tile) {
        return q4_tier2_gpu_vk_bench_qsa_tile(ecfg.verbose, bench_json, 0u,
                                              bench_kernel_iters ? bench_kernel_iters : 5u,
                                              NULL, 0u, NULL);
    }

    /* #260/#383/v47: standalone --vision-dump-emb works without loading 14 GB .q4rm (0 MB LLM RAM!) */
    if (vis_dump_emb && !prompt && !prompt_file && !mode_serve && !mode_inter && !mode_bench) {
        if (!ecfg.vision_path || (n_images == 0u && n_videos == 0u)) {
            fprintf(stderr, "[q4-npu] ERROR: --vision-dump-emb requires --vision <model.q4v> and --image or --video*\n");
            return 2;
        }
        q4_vis_encode_opts_t vopts;
        q4_vis_encode_opts_default(&vopts);
        vopts.backend = ecfg.vision_backend;
        vopts.override_min_pixels = ecfg.vision_override_min_pixels;
        if (ecfg.vision_override_min_pixels) vopts.min_pixels = ecfg.vision_min_pixels;
        if (ecfg.vision_max_pixels > 0u)     vopts.max_pixels = ecfg.vision_max_pixels;
        if (video_max_pixels > 0ULL)         vopts.vid_max_pixels = video_max_pixels;
        vopts.dsp_ref_c    = ecfg.dsp_ref_c_kernels;
        vopts.cpu_ref_mode = ecfg.cpu_ref_mode;
        vopts.verbose      = ecfg.verbose;
        q4_vis_emb_t ve;
        memset(&ve, 0, sizeof(ve));
        int erc = -1;
        if (n_videos > 0u) {
            q4_vis_video_frames_t vf;
            memset(&vf, 0, sizeof(vf));
            char verr[256] = {0};
            if (vid_srcs[0].kind == VID_SRC_DIR) {
                erc = q4_vis_load_video_dir(vid_srcs[0].arg, video_fps, video_max_frames, &vf);
            } else if (vid_srcs[0].kind == VID_SRC_FILE) {
                erc = q4_vis_decode_video_file(vid_srcs[0].arg, video_fps, video_max_frames,
                                               video_max_pixels, &vf, verr, sizeof(verr));
            } else {
                char *dup = strdup(vid_srcs[0].arg);
                const char *plist[Q4_VIS_HARD_MAX_FRAMES];
                uint32_t np_l = 0u;
                if (dup) {
                    for (char *tok_p = dup; tok_p && *tok_p && np_l < Q4_VIS_HARD_MAX_FRAMES; ) {
                        char *cm = strchr(tok_p, ',');
                        if (cm) *cm = '\0';
                        if (*tok_p) plist[np_l++] = tok_p;
                        tok_p = cm ? (cm + 1) : NULL;
                    }
                    if (np_l > 0u) erc = q4_vis_load_video_frame_list(plist, np_l, video_fps, video_max_frames, &vf);
                    free(dup);
                }
            }
            if (erc != 0) {
                fprintf(stderr, "[q4-npu] ERROR: %s\n", verr[0] ? verr : "failed to load video frames");
                return 1;
            }
            erc = q4_engine_encode_video_frames(NULL, ecfg.vision_path, vf.frames, vf.n_frames, &vopts, &ve);
            q4_vis_video_frames_free(&vf);
        } else {
            erc = q4_engine_encode_vision_file(NULL, ecfg.vision_path, img_paths[0], &vopts, &ve);
        }
        if (erc != 0) {
            fprintf(stderr, "[q4-npu] ERROR: vision encode failed\n");
            return 1;
        }
        int drc = q4_vis_save_q4ve(vis_dump_emb, &ve);
        if (drc == 0) {
            fprintf(stderr, "[q4-npu] vision: wrote %s ([%u, %u] grid=%ux%ux%u backend=%s %.1f ms)\n",
                    vis_dump_emb, ve.n_tokens, ve.out_dim, ve.grid_t, ve.grid_y, ve.grid_x,
                    ve.backend_used, ve.encode_ms);
        } else {
            fprintf(stderr, "[q4-npu] ERROR: failed to write '%s'\n", vis_dump_emb);
        }
        q4_vis_emb_free(&ve);
        return (drc == 0) ? 0 : 1;
    }

    char *attached_prefix = NULL;
    if (n_attach_files > 0u) {
        char attach_err[512] = {0};
        q4_cli_attach_rc_t arc = q4_cli_build_attached_prompt(
            attach_files, n_attach_files, NULL, &attached_prefix, NULL,
            attach_err, sizeof(attach_err));
        if (arc != Q4_CLI_ATTACH_OK) {
            fprintf(stderr, "%s\n", attach_err[0] ? attach_err
                    : "[q4-npu] ERROR: failed to read --file attachment");
            return 1;
        }
    }

    q4_engine_t *eng = q4_engine_open(&ecfg);
    if (!eng) {
        fprintf(stderr, "[q4-npu] FATAL: failed to initialize engine\n");
        free(attached_prefix);
        return 1;
    }

    if (engram_warmseed_path && engram_warmseed_path[0]) {
        q4_engram_ctx_t *eg = q4_engine_engram(eng);
        if (eg && ecfg.engram_cache_mb > 0u) {
            int64_t ws_rc = q4_engram_load_warmseed_file(eg, engram_warmseed_path);
            if (ws_rc < 0) {
                fprintf(stderr,
                        "[q4-npu] WARN: rejected invalid/corrupt Q4WS warm-seed '%s' (rc=%lld); continuing with cold PLE LRU\n",
                        engram_warmseed_path, (long long)ws_rc);
            } else if (ecfg.verbose) {
                q4_engram_lru_stats_t lst;
                q4_engram_get_lru_stats(eg, &lst);
                fprintf(stderr,
                        "[q4-npu] engram-lru: Q4WS v1 warm-seed loaded %lld rows from '%s' (resident=%.2f MiB, cap=%u rows)\n",
                        (long long)ws_rc, engram_warmseed_path,
                        (double)lst.bytes_resident / (1024.0 * 1024.0), lst.capacity_rows);
            }
        } else if (ecfg.verbose) {
            fprintf(stderr,
                    "[q4-npu] info: skipping Q4WS warm-seed '%s' (PLE LRU disabled or no Q4E2 Engram)\n",
                    engram_warmseed_path);
        }
    }

    int rc = 0;
    char *owned_prompt = NULL;
    char *combined_prompt = NULL;
    if (prompt_file) {
        owned_prompt = read_entire_file(prompt_file);
        if (!owned_prompt) {
            fprintf(stderr, "[q4-npu] ERROR: cannot read '%s'\n", prompt_file);
            free(attached_prefix);
            q4_engine_close(eng); return 1;
        }
        prompt = owned_prompt;
    }
    if (attached_prefix && attached_prefix[0] && !mode_inter && !mode_serve &&
        !mode_bench && !mode_info && !mode_bench_gdn_pp && bench_kernel_id < 0 &&
        !tokenize_str && !mode_nop_check && !verify_dir && test_suspend_iters == 0u) {
        size_t alen = strlen(attached_prefix);
        size_t plen = prompt ? strlen(prompt) : 0u;
        combined_prompt = (char *)malloc(alen + plen + 1u);
        if (!combined_prompt) {
            fprintf(stderr, "[q4-npu] ERROR: out of memory assembling prompt\n");
            free(attached_prefix);
            free(owned_prompt);
            q4_engine_close(eng);
            return 1;
        }
        memcpy(combined_prompt, attached_prefix, alen);
        if (plen > 0u) memcpy(combined_prompt + alen, prompt, plen);
        combined_prompt[alen + plen] = '\0';
        prompt = combined_prompt;
    }

    if (mode_info) {
        q4_engine_print_model_info(eng, stdout);
        q4_engram_ctx_t *eg_info = q4_engine_engram(eng);
        if (eg_info) {
            q4_engram_lru_stats_t lst;
            q4_engram_get_lru_stats(eg_info, &lst);
            fprintf(stdout,
                    "  engram_lru    : ways=%u cap=%u used=%u resident=%.2f MiB hits=%llu misses=%llu hit_rate=%.2f%% warmseed_loaded=%s (%llu rows)\n",
                    lst.ways, lst.capacity_rows, lst.used_rows,
                    (double)lst.bytes_resident / (1024.0 * 1024.0),
                    (unsigned long long)lst.hits, (unsigned long long)lst.misses,
                    lst.hit_rate * 100.0,
                    lst.warmseed_loaded ? "true" : "false",
                    (unsigned long long)lst.warmseed_rows);
        }
    } else if (test_suspend_iters > 0u) {
        rc = run_test_suspend_resume(&ecfg, &eng, test_suspend_iters, suspend_state_path, verify_tokens_csv);
    } else if (mode_bench_gdn_pp || bench_kernel_id >= 0) {
        if (mode_bench_gdn_pp) {
            const uint32_t ks[2] = { 64u, 128u };
            bool all_ok = true;
            for (int ki = 0; ki < 2; ki++) {
                uint64_t u_ref = 0ULL, pc_ref = 0ULL, u_pp = 0ULL, pc_pp = 0ULL;
                float cos_ref = 0.0f, cos_pp = 0.0f;
                int r0 = q4_engine_bench_kernel(eng, 12u, 0u, 0u, ks[ki], bench_kernel_iters, true,
                                                &u_ref, &pc_ref, &cos_ref);
                int r1 = q4_engine_bench_kernel(eng, 12u, 0u, 0u, ks[ki], bench_kernel_iters, false,
                                                &u_pp, &pc_pp, &cos_pp);
                double sp_pc = (pc_pp > 0ULL) ? ((double)pc_ref / (double)pc_pp) : 0.0;
                double sp_us = (u_pp  > 0ULL) ? ((double)u_ref  / (double)u_pp)  : 0.0;
                bool ok = (r0 == 0 && r1 == 0 && cos_pp >= 0.9999f);
                if (!ok) all_ok = false;
                printf("{\"test\":\"bench_gdn_hmx_pp\",\"kernel_id\":12,\"batch_k\":%u,"
                       "\"ref_pcycles\":%llu,\"ref_usec\":%llu,"
                       "\"hmx_pp_pcycles\":%llu,\"hmx_pp_usec\":%llu,"
                       "\"speedup_pcycles\":%.3f,\"speedup_usec\":%.3f,"
                       "\"cos\":%.6f,\"pass\":%s}\n",
                       ks[ki],
                       (unsigned long long)pc_ref, (unsigned long long)u_ref,
                       (unsigned long long)pc_pp,  (unsigned long long)u_pp,
                       sp_pc, sp_us, (double)cos_pp, ok ? "true" : "false");
            }
            rc = all_ok ? 0 : 1;
        } else {
            uint64_t u_ref = 0ULL, pc_ref = 0ULL, u_fast = 0ULL, pc_fast = 0ULL;
            float cs_ref = 0.0f, cs_fast = 0.0f;
            int r0 = q4_engine_bench_kernel(eng, (uint32_t)bench_kernel_id, 0u, 0u,
                                            bench_kernel_k, bench_kernel_iters, true,
                                            &u_ref, &pc_ref, &cs_ref);
            int r1 = q4_engine_bench_kernel(eng, (uint32_t)bench_kernel_id, 0u, 0u,
                                            bench_kernel_k, bench_kernel_iters, false,
                                            &u_fast, &pc_fast, &cs_fast);
            double sp_pc = (pc_fast > 0ULL) ? ((double)pc_ref / (double)pc_fast) : 0.0;
            printf("{\"test\":\"bench_kernel\",\"kernel_id\":%d,\"k\":%u,\"iters\":%u,"
                   "\"ref_rc\":%d,\"ref_pcycles\":%llu,\"ref_usec\":%llu,\"ref_csum\":%.6f,"
                   "\"fast_rc\":%d,\"fast_pcycles\":%llu,\"fast_usec\":%llu,\"fast_csum\":%.6f,"
                   "\"speedup_pcycles\":%.3f}\n",
                   bench_kernel_id, bench_kernel_k, bench_kernel_iters,
                   r0, (unsigned long long)pc_ref, (unsigned long long)u_ref, (double)cs_ref,
                   r1, (unsigned long long)pc_fast, (unsigned long long)u_fast, (double)cs_fast,
                   sp_pc);
            rc = (r0 == 0 && r1 == 0) ? 0 : 1;
        }
    } else if (tokenize_str) {
        q4_tokenizer_t *tk = q4_engine_tokenizer(eng);
        size_t sl = strlen(tokenize_str);
        int32_t need = q4_tok_encode(tk, tokenize_str, sl, allow_special, NULL, 0);
        if (need < 0) { rc = 1; }
        else {
            int32_t *ids = need ? (int32_t *)malloc((size_t)need * sizeof(int32_t)) : NULL;
            if (need > 0 && !ids) {
                fprintf(stderr, "[q4-npu] ERROR: out of memory in --tokenize\n");
                rc = 1;
            } else {
                if (need > 0) q4_tok_encode(tk, tokenize_str, sl, allow_special, ids, need);
                for (int32_t k = 0; k < need; k++) printf("%s%d", k ? "," : "", ids[k]);
                putchar('\n');
                free(ids);
            }
        }
    } else if (mode_nop_check) {
        int32_t tids[256]; uint32_t nt = 0;
        if (verify_tokens_csv) {
            uint32_t tmp[256]; nt = (uint32_t)parse_csv_u32(verify_tokens_csv, tmp, 256);
            for (uint32_t i = 0; i < nt; i++) tids[i] = (int32_t)tmp[i];
        }
        if (nt == 0) { tids[0] = 61445; tids[1] = 314; tids[2] = 9338; tids[3] = 369; nt = 4; }
        uint32_t vocab = q4_engine_hw_info(eng)->vocab_size;
        float *l_fast = (float *)malloc((size_t)vocab * sizeof(float));
        float *l_nop  = (float *)malloc((size_t)vocab * sizeof(float));
        if (!l_fast || !l_nop) { free(l_fast); free(l_nop); rc = 1; }
        else {
            q4_engine_set_step_flags(eng, false, false);
            q4_engine_reset_kv(eng);
            rc = q4_engine_forward(eng, tids, nt, 0, tids, nt, false, false, l_fast);
            q4_engine_set_step_flags(eng, false, true);
            q4_engine_reset_kv(eng);
            rc |= q4_engine_forward(eng, tids, nt, 0, tids, nt, false, false, l_nop);
            char h_fast[65], h_nop[65];
            q4_sha256_hex(l_fast, (size_t)vocab * sizeof(float), h_fast);
            q4_sha256_hex(l_nop,  (size_t)vocab * sizeof(float), h_nop);
            bool exact = (rc == 0) && (memcmp(l_fast, l_nop, (size_t)vocab * sizeof(float)) == 0);
            printf("{\"test\":\"nop_perturb\",\"tokens\":%u,\"fast_sha256\":\"%s\","
                   "\"nop_sha256\":\"%s\",\"bit_exact\":%s}\n",
                   nt, h_fast, h_nop, exact ? "true" : "false");
            rc = exact ? 0 : 1;
            free(l_fast); free(l_nop);
        }
    } else if (verify_dir) {
        int32_t tids[256];
        uint32_t nt = 0;
        if (verify_tokens_csv) {
            uint32_t tmp[256];
            nt = (uint32_t)parse_csv_u32(verify_tokens_csv, tmp, 256);
            for (uint32_t i = 0; i < nt; i++) tids[i] = (int32_t)tmp[i];
        } else {
            char tpath[512];
            snprintf(tpath, sizeof(tpath), "%s/tokens.bin", verify_dir);
            FILE *tf = fopen(tpath, "rb");
            if (tf) {
                nt = (uint32_t)fread(tids, sizeof(int32_t), 256, tf);
                fclose(tf);
            }
        }
        if (nt == 0) {
            tids[0] = 9707; tids[1] = 11; tids[2] = 1879; tids[3] = 0;
            nt = 4;
        }
        rc = q4_engine_verify_golden(eng, verify_dir, tids, nt) == 0 ? 0 : 1;
        fprintf(stderr, "[q4-npu] verify-golden (%u tokens) -> %s [%s]\n",
                nt, verify_dir, rc == 0 ? "OK" : "FAIL");
    } else if (mode_bench && mode_abba) {
        /* Interleaved A-B-B-A benchmark: A = fast v81 VLIW .S, B = --ref-c scalar C */
        const char *order[4] = { "A_fast", "B_refC", "B_refC", "A_fast" };
        bool ref_flag[4] = { false, true, true, false };
        double a_tps = 0.0, b_tps = 0.0;
        uint32_t plen = 128u;
        uint32_t pl[4];
        if (parse_csv_u32(bench_prefill, pl, 4) > 0) plen = pl[0];
        int32_t *pids = (int32_t *)malloc((size_t)plen * sizeof(int32_t));
        if (!pids) {
            fprintf(stderr, "[q4-npu] ERROR: out of memory in --bench --abba\n");
            rc = 1;
        } else {
            uint32_t mod = (q4_engine_hw_info(eng)->vocab_size > 1000) ? 1000u : q4_engine_hw_info(eng)->vocab_size;
            uint32_t span = (mod > 32u) ? (mod - 32u) : (mod > 0u ? mod : 1u);
            for (uint32_t k = 0; k < plen; k++) pids[k] = (int32_t)(32u + ((k * 37u + 13u) % span));
            q4_gen_params_t bgp = gp;
            bgp.max_tokens = bench_decode > 0 ? bench_decode : 64;
            bgp.ignore_eos = true; bgp.sample.temperature = 0.0f; bgp.sample.top_k = 1;
            printf("\n=== q4-npu ABBA INTERLEAVED BENCH (prefill=%u decode=%d) ===\n", plen, bgp.max_tokens);
            bool abba_err = false;
            for (int r = 0; r < 4; r++) {
                q4_turn_timings_t tm; memset(&tm, 0, sizeof(tm));
                q4_engine_set_step_flags(eng, ref_flag[r], ecfg.nop_perturb);
                q4_finish_reason_t fr = q4_generate(eng, pids, plen, &bgp, NULL, NULL, NULL, NULL, &tm);
                if (fr == Q4_FINISH_ERROR) {
                    abba_err = true;
                    fprintf(stderr, "[q4-npu] ERROR: ABBA run %d (%s) failed\n", r, order[r]);
                }
                printf("  [%d] %-7s : read=%8.1f t/s | write=%8.1f t/s | zm=%8.1f t/s | %.1fC\n",
                       r, order[r], tm.read_tok_s, tm.write_tok_s, tm.zero_miss_tok_s, tm.thermal_c);
                if (!ref_flag[r]) a_tps += tm.write_tok_s; else b_tps += tm.write_tok_s;
            }
            a_tps *= 0.5; b_tps *= 0.5;
            double ratio = (b_tps > 1e-9) ? (a_tps / b_tps) : 1.0;
            printf("{\"test\":\"abba\",\"prefill\":%u,\"decode\":%d,\"fast_mean_tps\":%.2f,"
                   "\"ref_c_mean_tps\":%.2f,\"speedup\":%.3f}\n",
                   plen, bgp.max_tokens, a_tps, b_tps, ratio);
            free(pids);
            rc = abba_err ? 1 : 0;
        }
    } else if (mode_bench) {
        rc = run_bench(eng, &gp, bench_prefill, bench_decode, bench_json);
    } else if (mode_serve) {
        q4_http_config_t hcfg = {
            .host                   = host,
            .port                   = port,
            .default_think          = gp.think_effort,
            .default_spec           = gp.spec_mode,
            .default_draft_n        = gp.draft_n,
            .default_mtp_window     = gp.mtp_window,
            .model_name             = NULL, /* auto-derive from loaded hw->quant_profile (#228) */
            .idle_power_ms          = ecfg.idle_power_ms,
            .api_key                = api_key,
            .default_draft_adaptive = gp.draft_adaptive,
            .default_draft_tree     = gp.draft_tree
        };
        q4_http_server_t *srv = q4_http_start(eng, &hcfg);
        if (!srv) {
            fprintf(stderr, "[q4-npu] ERROR: failed to bind http://%s:%u\n", host, port);
            rc = 1;
        } else {
            if (v8_reflex_explicit || v8_auto_effort_explicit) {
                q4_v8_orch_cfg_t v8cfg;
                q4_v8_orchestrator_get_config(q4_http_v8_orchestrator(srv), &v8cfg);
                if (v8_reflex_explicit)      v8cfg.enable_reflex_fastpath = v8_reflex_val;
                if (v8_auto_effort_explicit) v8cfg.enable_auto_effort     = v8_auto_effort_val;
                (void)q4_http_v8_set_config(srv, &v8cfg);
            }
            if (v8_noise_gate_explicit || v8_auto_notes_explicit || v8_notes_db != NULL) {
                q4_v8_ep_cfg_t epcfg;
                q4_v8_ep_cfg_default(&epcfg);
                q4_v8_ep_cfg_apply_env(&epcfg);
                if (v8_noise_gate_explicit) epcfg.enable_noise_gate = v8_noise_gate_val;
                if (v8_auto_notes_explicit) epcfg.enable_auto_notes = v8_auto_notes_val;
                if (v8_notes_db != NULL)    epcfg.notes_db_path     = v8_notes_db;
                if (q4_http_v8_endpoints_init(srv, &epcfg) != 0) {
                    fprintf(stderr, "[q4-npu] WARN: failed to configure V8 endpoints (notes_db=%s)\n",
                            v8_notes_db ? v8_notes_db : "(none)");
                }
            }
            fprintf(stderr, "[q4-npu] serving UI & OpenAI API at http://%s:%u (backend=%s, Ctrl-C to stop)\n",
                    host, q4_http_port(srv), q4_engine_hw_info(eng)->backend);
            rc = q4_http_serve_blocking(srv) == 0 ? 0 : 1;
            fprintf(stderr, "\n[q4-npu] shutting down cleanly...\n");
            q4_http_destroy(srv);
        }
    } else if (prompt) {
        q4_tool_def_t *cli_tools = NULL;
        size_t n_cli_tools = 0u;
        bool vis_fail = false;
        if (tools_path) {
            if (q4_tools_load_json_file(tools_path, &cli_tools, &n_cli_tools) != 0) {
                fprintf(stderr, "[q4-npu] ERROR: failed to parse --tools '%s'\n", tools_path);
                vis_fail = true;
            }
        }

        q4_vis_emb_t           img_embs[Q4_VIS_MAX_IMAGES_PER_REQ];
        q4_vis_image_t         dec_imgs[Q4_VIS_MAX_IMAGES_PER_REQ];
        q4_vis_expand_desc_t   img_descs[Q4_VIS_MAX_IMAGES_PER_REQ];
        q4_vis_emb_t           vid_embs[8];
        q4_vis_video_frames_t  dec_vids[8];
        q4_vis_expand_desc_t   vid_descs[8];
        double                *vid_ts[8];
        uint32_t n_dec_img = 0u, n_enc_img = 0u, n_dec_vid = 0u, n_enc_vid = 0u;
        memset(img_embs,  0, sizeof(img_embs));
        memset(dec_imgs,  0, sizeof(dec_imgs));
        memset(img_descs, 0, sizeof(img_descs));
        memset(vid_embs,  0, sizeof(vid_embs));
        memset(dec_vids,  0, sizeof(dec_vids));
        memset(vid_descs, 0, sizeof(vid_descs));
        memset(vid_ts,    0, sizeof(vid_ts));

        const char *vp = (n_images > 0u || n_videos > 0u) ? q4_engine_vision_path(eng) : NULL;
        q4_vis_encode_opts_t vopts;
        q4_vis_encode_opts_default(&vopts);
        bool all_predicted = (n_images > 0u || n_videos > 0u);

        if (!vis_fail && (n_images > 0u || n_videos > 0u)) {
            if (!vp) {
                fprintf(stderr, "[q4-npu] ERROR: --image/--video* requires --vision <model.q4v>\n");
                vis_fail = true;
            } else {
                q4_engine_vision_opts(eng, &vopts);
                if (video_max_pixels > 0ULL) vopts.vid_max_pixels = video_max_pixels;
                for (uint32_t ii = 0u; ii < n_images; ii++) {
                    if (q4_vis_decode_file(img_paths[ii], &dec_imgs[ii]) != 0) {
                        fprintf(stderr, "[q4-npu] ERROR: failed to decode image '%s'\n", img_paths[ii]);
                        vis_fail = true; break;
                    }
                    n_dec_img++;
                    uint32_t pm = 0u;
                    if (q4_vis_predict_image_tokens(vp, dec_imgs[ii].w, dec_imgs[ii].h, &vopts, &pm) == 0) {
                        img_descs[ii].is_video     = false;
                        img_descs[ii].grid_t       = 1u;
                        img_descs[ii].frame_seqlen = pm;
                    } else {
                        all_predicted = false;
                    }
                }
                for (uint32_t vi = 0u; !vis_fail && vi < n_videos; vi++) {
                    char verr[256] = {0};
                    int lrc = -1;
                    if (vid_srcs[vi].kind == VID_SRC_DIR) {
                        lrc = q4_vis_load_video_dir(vid_srcs[vi].arg, video_fps, video_max_frames, &dec_vids[vi]);
                    } else if (vid_srcs[vi].kind == VID_SRC_FILE) {
                        lrc = q4_vis_decode_video_file(vid_srcs[vi].arg, video_fps, video_max_frames,
                                                       video_max_pixels, &dec_vids[vi], verr, sizeof(verr));
                    } else {
                        char *dup = strdup(vid_srcs[vi].arg);
                        const char *plist[Q4_VIS_HARD_MAX_FRAMES];
                        uint32_t np_l = 0u;
                        if (dup) {
                            for (char *tp = dup; tp && *tp && np_l < Q4_VIS_HARD_MAX_FRAMES; ) {
                                char *cm = strchr(tp, ',');
                                if (cm) *cm = '\0';
                                if (*tp) plist[np_l++] = tp;
                                tp = cm ? (cm + 1) : NULL;
                            }
                            if (np_l > 0u) lrc = q4_vis_load_video_frame_list(plist, np_l, video_fps, video_max_frames, &dec_vids[vi]);
                            free(dup);
                        }
                    }
                    if (lrc != 0 || dec_vids[vi].n_frames == 0u) {
                        fprintf(stderr, "[q4-npu] ERROR: %s\n", verr[0] ? verr : "failed to load video frames");
                        vis_fail = true; break;
                    }
                    n_dec_vid++;
                    uint32_t t_pad = (dec_vids[vi].n_frames & 1u) ? (dec_vids[vi].n_frames + 1u) : dec_vids[vi].n_frames;
                    uint32_t exp_nt = t_pad / 2u;
                    vid_ts[vi] = (double *)calloc(exp_nt, sizeof(double));
                    uint32_t got_nt = 0u;
                    if (!vid_ts[vi] ||
                        q4_vis_compute_timestamps(dec_vids[vi].indices, dec_vids[vi].n_frames,
                                                  dec_vids[vi].meta_fps, vid_ts[vi], &got_nt) != 0) {
                        vis_fail = true; break;
                    }
                    uint32_t p_nt = 0u, p_ny = 0u, p_nx = 0u;
                    if (q4_vis_predict_video_tokens(vp, dec_vids[vi].n_frames,
                                                    dec_vids[vi].frames[0].w, dec_vids[vi].frames[0].h,
                                                    &vopts, &p_nt, &p_ny, &p_nx) == 0 && p_nt == got_nt) {
                        vid_descs[vi].is_video     = true;
                        vid_descs[vi].grid_t       = p_nt;
                        vid_descs[vi].frame_seqlen = p_ny * p_nx;
                        vid_descs[vi].timestamps   = vid_ts[vi];
                    } else {
                        all_predicted = false;
                    }
                }
            }
        }

        /* Build unified segment chat message array (replaces legacy A/B diff, F8) */
        q4_content_part_t user_parts[Q4_VIS_MAX_IMAGES_PER_REQ + 8 + 1];
        size_t n_uparts = 0u;
        for (uint32_t ii = 0u; ii < n_images; ii++) {
            user_parts[n_uparts].kind = Q4_PART_IMAGE;
            user_parts[n_uparts].text = NULL;
            user_parts[n_uparts].media_idx = ii;
            n_uparts++;
        }
        for (uint32_t vi = 0u; vi < n_videos; vi++) {
            user_parts[n_uparts].kind = Q4_PART_VIDEO;
            user_parts[n_uparts].text = NULL;
            user_parts[n_uparts].media_idx = vi;
            n_uparts++;
        }
        user_parts[n_uparts].kind = Q4_PART_TEXT;
        user_parts[n_uparts].text = prompt;
        user_parts[n_uparts].media_idx = 0u;
        n_uparts++;

        q4_chat_msg_ex_t msgs[2];
        memset(msgs, 0, sizeof(msgs));
        size_t nm = 0u;
        if (sys_prompt && sys_prompt[0]) {
            msgs[nm].role = "system";
            msgs[nm].content = sys_prompt;
            nm++;
        }
        msgs[nm].role    = "user";
        msgs[nm].content = prompt;
        if (n_images > 0u || n_videos > 0u) {
            msgs[nm].parts   = user_parts;
            msgs[nm].n_parts = n_uparts;
        }
        nm++;

        q4_chat_encode_opts_t eopts;
        q4_chat_encode_opts_default(&eopts);
        eopts.has_reasoning_effort  = true;
        eopts.reasoning_effort      = gp.think_effort;
        eopts.preserve_thinking     = preserve_thinking;
        eopts.add_generation_prompt = true;
        eopts.tools                 = cli_tools;
        eopts.n_tools               = n_cli_tools;
        eopts.tool_choice           = tool_choice;
        eopts.forced_tool_name      = forced_tool_name;
        eopts.images                = (n_images > 0u) ? img_descs : NULL;
        eopts.n_images              = n_images;
        eopts.videos                = (n_videos > 0u) ? vid_descs : NULL;
        eopts.n_videos              = n_videos;

        q4_tokenizer_t *tk = q4_engine_tokenizer(eng);
        int32_t *pids = NULL;
        int32_t np = 0;
        q4_vis_span_t *vis_spans = NULL;
        uint32_t n_vis_spans = 0u, n_img_spans = 0u, n_vid_spans = 0u;

        if (!vis_fail) {
            if (n_images > 0u || n_videos > 0u) {
                if (all_predicted) {
                    np = q4_tok_encode_chat_ex(tk, msgs, nm, &eopts, &pids);
                    if (np > 0 && pids) {
                        (void)q4_engine_prefetch_prompt_ple(eng, pids, (uint32_t)np, 2u);
                    }
                }
                bool pred_match = (pids != NULL && np > 0);
                uint32_t total_spans = 0u;
                for (uint32_t ii = 0u; ii < n_images; ii++) {
                    if (q4_engine_encode_vision_rgb(eng, vp, dec_imgs[ii].rgb,
                                                    dec_imgs[ii].w, dec_imgs[ii].h,
                                                    &vopts, &img_embs[ii]) != 0) {
                        fprintf(stderr, "[q4-npu] ERROR: failed to encode image '%s'\n", img_paths[ii]);
                        vis_fail = true; break;
                    }
                    q4_vis_image_free(&dec_imgs[ii]);
                    if (img_embs[ii].n_tokens != img_descs[ii].frame_seqlen) pred_match = false;
                    img_descs[ii].is_video     = false;
                    img_descs[ii].grid_t       = 1u;
                    img_descs[ii].frame_seqlen = img_embs[ii].n_tokens;
                    total_spans += 1u;
                    n_enc_img++;
                }
                for (uint32_t vi = 0u; !vis_fail && vi < n_videos; vi++) {
                    if (q4_engine_encode_video_frames(eng, vp, dec_vids[vi].frames,
                                                      dec_vids[vi].n_frames,
                                                      &vopts, &vid_embs[vi]) != 0) {
                        fprintf(stderr, "[q4-npu] ERROR: failed to encode video #%u\n", vi);
                        vis_fail = true; break;
                    }
                    q4_vis_video_frames_free(&dec_vids[vi]);
                    uint32_t fsl = vid_embs[vi].grid_y * vid_embs[vi].grid_x;
                    if (vid_embs[vi].grid_t != vid_descs[vi].grid_t || fsl != vid_descs[vi].frame_seqlen) {
                        pred_match = false;
                    }
                    vid_descs[vi].is_video     = true;
                    vid_descs[vi].grid_t       = vid_embs[vi].grid_t;
                    vid_descs[vi].frame_seqlen = fsl;
                    vid_descs[vi].timestamps   = vid_ts[vi];
                    total_spans += vid_embs[vi].grid_t;
                    n_enc_vid++;
                }
                if (vis_fail || total_spans > Q4_VIS_MAX_TOTAL_SPANS) {
                    if (!vis_fail) {
                        fprintf(stderr, "[q4-npu] ERROR: total vision spans (%u) exceeds %u\n",
                                total_spans, Q4_VIS_MAX_TOTAL_SPANS);
                        vis_fail = true;
                    }
                    q4_engine_ple_prefetch_clear(eng);
                    free(pids); pids = NULL; np = 0;
                } else {
                    if (vis_dump_emb) {
                        if (n_enc_vid > 0u)      (void)q4_vis_save_q4ve(vis_dump_emb, &vid_embs[0]);
                        else if (n_enc_img > 0u) (void)q4_vis_save_q4ve(vis_dump_emb, &img_embs[0]);
                    }
                    /* Dynamically allocate vis_spans + independent image[]/video[] queues (#1476) */
                    vis_spans = (q4_vis_span_t *)calloc(total_spans, sizeof(q4_vis_span_t));
                    if (!vis_spans) { vis_fail = true; }
                    else {
                        uint32_t sp_pos = 0u;
                        for (uint32_t ii = 0u; ii < n_enc_img && !vis_fail; ii++) {
                            int added = q4_vis_expand_emb_to_spans(&img_embs[ii], vis_spans + sp_pos, total_spans - sp_pos);
                            if (added < 0) vis_fail = true;
                            else { sp_pos += (uint32_t)added; n_img_spans += (uint32_t)added; }
                        }
                        for (uint32_t vi = 0u; vi < n_enc_vid && !vis_fail; vi++) {
                            int added = q4_vis_expand_emb_to_spans(&vid_embs[vi], vis_spans + sp_pos, total_spans - sp_pos);
                            if (added < 0) vis_fail = true;
                            else { sp_pos += (uint32_t)added; n_vid_spans += (uint32_t)added; }
                        }
                        n_vis_spans = sp_pos;
                    }
                    if (!vis_fail && !pred_match) {
                        q4_engine_ple_prefetch_clear(eng);
                        free(pids); pids = NULL;
                        np = q4_tok_encode_chat_ex(tk, msgs, nm, &eopts, &pids);
                    }
                }
            } else {
                np = q4_tok_encode_chat_ex(tk, msgs, nm, &eopts, &pids);
            }
        }

        for (uint32_t ii = 0u; ii < n_dec_img; ii++) q4_vis_image_free(&dec_imgs[ii]);
        for (uint32_t vi = 0u; vi < n_dec_vid; vi++) q4_vis_video_frames_free(&dec_vids[vi]);

        if (vis_fail) {
            rc = 1;
        } else if (np <= 0 || !pids) {
            fprintf(stderr, "[q4-npu] ERROR: tokenization failed\n");
            rc = 1;
        } else {
            q4_gen_params_t run_gp = gp;
            if (n_vis_spans > 0u && vis_spans) {
                run_gp.vis_spans         = vis_spans;
                run_gp.n_vis_spans       = n_vis_spans;
                run_gp.vis_image_spans   = (n_img_spans > 0u) ? vis_spans : NULL;
                run_gp.n_vis_image_spans = n_img_spans;
                run_gp.vis_video_spans   = (n_vid_spans > 0u) ? (vis_spans + n_img_spans) : NULL;
                run_gp.n_vis_video_spans = n_vid_spans;
            }
            int32_t *forced_pt = NULL;
            uint32_t n_forced_pt = 0u;
            bool active_tools = (n_cli_tools > 0u && tool_choice != Q4_TOOL_CHOICE_NONE);
            if (active_tools && gp.think_effort != Q4_THINK_OFF &&
                (tool_choice == Q4_TOOL_CHOICE_REQUIRED || tool_choice == Q4_TOOL_CHOICE_FUNCTION)) {
                int32_t tc_open = q4_tok_special_id(tk, "<tool_call>");
                if (tc_open < 0) tc_open = (int32_t)Q4_TOK_TOOL_CALL_START;
                char pbuf_stack[256];
                char *pbuf = pbuf_stack;
                size_t pbuf_cap = sizeof(pbuf_stack);
                int pn = 0;
                if (tool_choice == Q4_TOOL_CHOICE_FUNCTION && forced_tool_name) {
                    size_t need_sz = strlen(forced_tool_name) + 16u;
                    if (need_sz > pbuf_cap) {
                        char *dyn = (char *)malloc(need_sz);
                        if (dyn) { pbuf = dyn; pbuf_cap = need_sz; }
                    }
                    pn = snprintf(pbuf, pbuf_cap, "\n<function=%s>\n", forced_tool_name);
                } else {
                    pn = snprintf(pbuf, pbuf_cap, "\n");
                }
                size_t plen_safe = 0u;
                if (pn > 0) {
                    plen_safe = ((size_t)pn < pbuf_cap) ? (size_t)pn : (pbuf_cap - 1u);
                }
                int32_t need = (plen_safe > 0u) ? q4_tok_encode(tk, pbuf, plen_safe, false, NULL, 0) : 0;
                forced_pt = (int32_t *)malloc((size_t)(1 + (need > 0 ? need : 0)) * sizeof(int32_t));
                if (forced_pt) {
                    forced_pt[0] = tc_open;
                    n_forced_pt = 1u;
                    if (need > 0) {
                        q4_tok_encode(tk, pbuf, plen_safe, false, forced_pt + 1, need);
                        n_forced_pt += (uint32_t)need;
                    }
                    run_gp.forced_post_think_ids = forced_pt;
                    run_gp.n_forced_post_think   = n_forced_pt;
                }
                if (pbuf != pbuf_stack) free(pbuf);
            }

            cli_stream_ctx_t sc;
            memset(&sc, 0, sizeof(sc));
            sc.use_color  = use_color;
            sc.json_tools = cli_json_tools;

            q4_tool_detector_t *det = NULL;
            if (active_tools) {
                q4_tool_detector_cfg_t dcfg;
                q4_tool_detector_cfg_default(&dcfg);
                dcfg.tools               = cli_tools;
                dcfg.n_tools             = n_cli_tools;
                dcfg.stream_args         = false;
                dcfg.token_id_anchored   = true;
                dcfg.parallel_tool_calls = parallel_tool_calls;
                int32_t to = q4_tok_special_id(tk, "<tool_call>");
                int32_t tc = q4_tok_special_id(tk, "</tool_call>");
                if (to >= 0) dcfg.tok_tool_open  = to;
                if (tc >= 0) dcfg.tok_tool_close = tc;
                dcfg.on_evt      = cli_tool_evt_cb;
                dcfg.on_evt_user = &sc;
                det = q4_tool_detector_create(&dcfg);
                if (det && gp.think_effort == Q4_THINK_OFF &&
                    (tool_choice == Q4_TOOL_CHOICE_FUNCTION || tool_choice == Q4_TOOL_CHOICE_REQUIRED)) {
                    q4_tool_detector_seed_prefill(det,
                        (tool_choice == Q4_TOOL_CHOICE_FUNCTION) ? forced_tool_name : NULL);
                }
                sc.tool_det = det;
            }

            q4_turn_timings_t tm;
            q4_finish_reason_t pfr = q4_generate(eng, pids, (uint32_t)np, &run_gp, cli_tok_cb, &sc, NULL, NULL, &tm);
            if (det) {
                q4_tool_detector_finish(det, pfr == Q4_FINISH_LENGTH);
                if (cli_json_tools && q4_tool_detector_call_count(det) > 0) {
                    fputs("\n[", stdout);
                    size_t nc = q4_tool_detector_call_count(det);
                    for (size_t ci = 0; ci < nc; ci++) {
                        const q4_tool_call_item_t *it = q4_tool_detector_call(det, ci);
                        char *qn = q4_json_quote_utf8(it->name, strlen(it->name), NULL);
                        char *qa = q4_json_quote_utf8(it->arguments_json, strlen(it->arguments_json), NULL);
                        if (ci > 0) fputs(",", stdout);
                        fprintf(stdout, "{\"index\":%u,\"name\":%s,\"arguments\":%s}",
                                it->tool_index, qn ? qn : "\"\"", qa ? qa : "\"{}\"");
                        free(qn); free(qa);
                    }
                    fputs("]\n", stdout);
                }
                q4_tool_detector_destroy(det);
            }
            if (sc.last_kind == 1) fputs(use_color ? "\n</think>\033[0m" : "\n</think>", stdout);
            fputc('\n', stdout);
            print_timings_line(&tm, use_color);
            if (pfr == Q4_FINISH_ERROR) {
                fprintf(stderr, "[q4-npu] ERROR: generation failed (Q4_FINISH_ERROR)\n");
                rc = 1;
            }
            free(forced_pt);
            free(sc.acc_reason);
            free(sc.acc_content);
            free(pids);
        }

        free(vis_spans);
        for (uint32_t ii = 0u; ii < n_enc_img; ii++) q4_vis_emb_free(&img_embs[ii]);
        for (uint32_t vi = 0u; vi < n_enc_vid; vi++) q4_vis_emb_free(&vid_embs[vi]);
        for (uint32_t vi = 0u; vi < 8u; vi++) free(vid_ts[vi]);
        q4_tools_free(cli_tools, n_cli_tools);
    } else if (mode_inter) {
        rc = run_interactive(eng, &gp, sys_prompt, attached_prefix, ecfg.idle_power_ms, use_color);
    } else {
        print_usage(argv[0]);
    }

    free(combined_prompt);
    free(attached_prefix);
    free(owned_prompt);
    q4_engine_close(eng);
    return rc;
}

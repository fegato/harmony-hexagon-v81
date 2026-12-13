/*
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

#include <ctype.h>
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
        "  --mtp <path.q4m>            Optional standalone MTP sidecar\n"
        "  --expert-profile <path>     Load & preload warm expert frequency profile\n"
        "  --save-profile <path>       Save updated expert frequency profile on exit\n"
        "  --ram-budget-mb <N>         RPCMEM RAM budget in MiB (0 = auto w/ lmkd guard)\n"
        "  --max-context <N>           KV capacity up to 1048576 (1M native, default: 32768)\n"
        "  --kv-resident-toks <N>      Hot RAM KV window before UFS spill (default: 16384)\n"
        "  --kv-spill-file <path>      Optional 4KB O_DIRECT KV spill file path\n"
        "  --kv-fmt auto|k8v4|int8|fp16 QSA KV cache format (default: auto)\n"
        "  --io-threads <N>            Expert O_DIRECT pread threads (default: 8)\n"
        "  --engram-threads <N>        Engram O_DIRECT pread threads (default: 8)\n"
        "  --engram-cache-mb <N>       Bounded PLE/Engram LRU row cache MiB (def: 64; 0=0-RAM; alias: --ple-cache-mb)\n"
        "  --prefetch-experts <0..8>   Speculative cross-layer O_DIRECT prefetch (default: 0)\n"
        "  --prefill-cold-admit <0|1>  Admit unseen prefill (K>=32) experts at LRU tail (default: 1)\n"
        "  --layer-major <0|1>         Layer-major whole-prompt prefill (1x cold UFS read; def: 0)\n"
        "  --prefix-cache-dir <dir>    Whole-state .q4pc prefix cache w/ pre-<think> anchor\n"
        "  --idle-power-ms <ms>        Tandem idle DCVS release (default: 15000 --serve, 0 --bench)\n"
        "  --cpu-ref                   Force CPU reference/mock backend\n"
        "  --ref-c                     DSP scalar C kernels (for A/B pcycle check)\n"
        "  --nop-perturb               DSP NOP-perturbation hazard check mode\n"
        "  --shortlist                 Enable opt-in 1-bit FWHT lm_head draft shortlist (MTP/DF2 only)\n"
        "  --shortlist-k <256..4096>   Draft W1_SIGN shortlist rerank K (default: 512; target lossless)\n"
        "  --no-shortlist              Disable 1-bit FWHT lm_head draft shortlist (default)\n"
        "  --vision <model.q4v>        Lazy Q4V1 vision tower (0 MB RAM when no image is given)\n"
        "  --image <path>              Input image (PNG/JPEG/BMP/PPM; repeatable up to 16)\n"
        "  --vision-backend auto|gpu|cpu  Vision encoder backend (default: auto -> neon-cpu)\n"
        "  --vision-min-pixels <N>     Override Q4V1 min_pixels (e.g. 0 for 224x224 golden)\n"
        "  --vision-max-pixels <N>     Cap vision pixel area (default: 1048576 = 1024 toks)\n"
"  --vision-preset <N>         Photo token budget preset: 64|128|192|256 (sets max-pixels=N*1024)\n"
        "  --vision-dump-emb <out.q4ve>   Dump encoded first --image embedding as Q4VE record\n\n"
        "Modes:\n"
        "  --serve                     Run HTTP server + embedded dark mobile UI\n"
        "  --host <ip>                 Bind address (default: 127.0.0.1)\n"
        "  --port <port>               Bind port (default: 8080)\n"
        "  --prompt <text>             Single-shot prompt\n"
        "  --prompt-file <path>        Read single-shot prompt from file\n"
        "  -i, --interactive           Interactive multi-turn Termux chat\n"
        "  --tier2-mode hybrid-cpu|dma40|trio|copy Tier-2 RAM mode (auto: dma40 on TRELLIS32, else hybrid-cpu)\n"
        "  --gpu-t2-share <0..100>     %% of Tier-2 experts routed to Adreno OpenCL in trio mode (def: 35)\n"
        "  --layer-slice <0..40>       Layers per FORWARD_TRUNK cmd (0=auto: 8 for K>=8, #134)\n"
        "  --prefill-chunk <1..64>     Tokens per prefill chunk (default: 32; 64 saves cold UFS on dma40/copy)\n"
        "  --fastrpc-qos disable|pm|adaptive|poll FastRPC latency QoS (default: poll 1000us)\n"
        "  --fastrpc-qos-us <0..5000>  FastRPC poll latency us (hard cap 5000, NG-HW-16)\n"
        "  --diag-noplewait            Diagnostic A/B: skip Engram UFS wait (0ms PLE stall check)\n"
        "  --no-dmabuf-sync            Skip DMA_BUF_IOCTL_SYNC (SM8850 coherent A/B flag)\n"
        "  --bench                     Run prefill + decode benchmark (table + JSON)\n"
        "  --bench-prefill <list>      CSV prompt lengths (default: 512,1780,4096)\n"
        "  --bench-decode <N>          Decode tokens per run (default: 128)\n"
        "  --bench-json <path>         Write benchmark JSON report to file\n"
        "  --abba                      With --bench: interleaved A-B-B-A fast vs --ref-c\n"
        "  --nop-perturb-check         Compare SHA-256 logits: fast vs Q4_STEP_FLAG_NOP_PERTURB\n"
        "  --verify-golden <dir>       Run golden token IDs & dump logits/rollback audit\n"
        "  --tokens <csv>              Comma-separated token IDs for --verify-golden\n"
        "  --info                      Print container metadata, qtypes & ScaleAuditStats\n"
        "  --tokenize <text>           Print token IDs for <text> (supports --allow-special)\n\n"
        "Decoding & Speculation:\n"
        "  --think off|low|high|xhigh  Qwen4 reasoning effort (default: low, B8)\n"
        "  --thinking-budget <N>       Max reasoning tokens before forcing </think> (0=unlimited)\n"
        "  --spec off|mtp|dflash2|ngram|auto Speculative decoding mode (default: mtp; ngram=O(1) SAM)\n"
        "  --ngram-first               Try lossless greedy O(1) SAM suffix draft before MTP/DFlash2/auto\n"
        "  --sam-max-k <1..15>         Max SAM suffix draft tokens (def: adaptive 6 chained / 4..15 by hit%%)\n"
        "  --hybrid-spec               HybridSpec dynamic draft depth m in {1,2,3,4,6,7} (arXiv:2611.04055)\n"
        "  --draft-n <1..15>           Draft tokens per step (default: 2 MTP [1..7] / 7 DF2 / 15 SAM)\n"
        "  --draft-temp-scale <f>      Draft temperature multiplier [0.0..4.0] (def: 1.0; <1 sharper, 0=greedy draft)\n"
        "  --draft-reach-min <f>       DFlash2 cumulative-reach cutoff [0.0..0.95] (def: 0.0 = off)\n"
        "  --mtp-window <N>            Trailing prompt MTP catch-up cap (default: 4096, 0=unlimited)\n"
        "  --temp <f>                  Sampling temperature (default: 1.0, 0 = greedy)\n"
        "  --top-p <f>                 Nucleus top-p (default: 0.95)\n"
        "  --top-k <n>                 Top-k (default: 20, 0 = off)\n"
        "  --min-p <f>                 Min-p relative threshold (default: 0.0)\n"
        "  --rep-penalty <f>           Repetition penalty (default: 1.0)\n"
        "  --presence-penalty <f>      OpenAI flat presence penalty (default: 0.0, B8)\n"
        "  --loop-guard <0..64>        Stop on >=N repeats of a 4..32-tok tail (default: 0 = off)\n"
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
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    buf[got] = '\0';
    fclose(f);
    return buf;
}

typedef struct cli_stream_ctx {
    bool use_color;
    int  last_kind;
    bool showed_think_hdr;
    char *acc_reason;
    size_t r_len, r_cap;
    char *acc_content;
    size_t c_len, c_cap;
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

static bool cli_tok_cb(void *user, int32_t token_id, int kind,
                       const char *delta, size_t len,
                       const q4_turn_timings_t *tm) {
    (void)token_id; (void)tm;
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
        fwrite(delta, 1, len, stdout);
        fflush(stdout);
        acc_push(&c->acc_content, &c->c_len, &c->c_cap, delta, len);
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
    jpos += (size_t)snprintf(jbuf + jpos, sizeof(jbuf) - jpos,
                             "{\n  \"version\": \"%s\",\n  \"backend\": \"%s\",\n"
                             "  \"spec_requested\": \"%s\",\n  \"dma_buf_mb\": %.1f,\n"
                             "  \"dma_buf_t1_mb\": %.1f,\n  \"dma_buf_t2_mb\": %.1f,\n"
                             "  \"temp_before_c\": %.1f,\n  \"runs\": [\n",
                             Q4_VERSION_STR, hw->backend, q4_spec_to_str(base_gp->spec_mode),
                             (double)hw->dma_buf_total_bytes / 1048576.0,
                             (double)hw->dma_buf_t1_bytes / 1048576.0,
                             (double)hw->dma_buf_t2_bytes / 1048576.0,
                             s_before.thermal_c);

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

        if (jpos + 640 < sizeof(jbuf)) {
            jpos += (size_t)snprintf(
                jbuf + jpos, sizeof(jbuf) - jpos,
                "    {\"prefill\":%u,\"decode\":%u,\"prompt_s\":%.4f,\"gen_s\":%.4f,"
                "\"read_tok_s\":%.2f,\"write_tok_s\":%.2f,\"zero_miss_tok_s\":%.2f,"
                "\"spec_mode\":\"%s\",\"spec_al\":%.3f,\"spec_accept_pct\":%.2f,"
                "\"cache_hit_pct\":%.2f,\"vm_rss_mb\":%.1f,\"dma_buf_mb\":%.1f,"
                "\"dma_buf_t1_mb\":%.1f,\"dma_buf_t2_mb\":%.1f,\"mem_avail_mb\":%.1f,"
                "\"ufs_mb\":%.2f,\"engram_ram_mb\":%.2f,\"engram_o_direct\":%s,\"thermal_c\":%.1f}%s\n",
                tm.prompt_tokens, tm.gen_tokens, tm.prompt_s, tm.gen_s,
                tm.read_tok_s, tm.write_tok_s, tm.zero_miss_tok_s,
                tm.spec_mode, tm.spec_al, tm.spec_accept_pct,
                tm.cache_hit_pct, tm.vm_rss_mb, tm.dma_buf_mb,
                tm.dma_buf_t1_mb, tm.dma_buf_t2_mb, tm.mem_avail_mb,
                tm.expert_ufs_mb + tm.engram_ufs_mb,
                tm.engram_ram_mb, tm.engram_o_direct ? "true" : "false",
                tm.thermal_c, (i + 1 < np) ? "," : "");
        }
    }

    q4_sys_info_t s_after;
    q4_read_sys_info(&s_after);
    jpos += (size_t)snprintf(jbuf + jpos, sizeof(jbuf) - jpos,
                             "  ],\n  \"temp_after_c\": %.1f,\n  \"mem_avail_after_mb\": %.1f\n}\n",
                             s_after.thermal_c, s_after.mem_avail_mb);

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
                           const char *sys_prompt, uint32_t idle_power_ms, bool color) {
    hist_msg_t *hist = NULL;
    size_t n_hist = 0, cap_hist = 0;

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
            } else printf("[usage: /spec off|mtp|dflash2|auto]\n");
            continue;
        }
        if (strcmp(line, "/stats") == 0) {
            q4_turn_timings_t t; bool b = false;
            q4_engine_get_live_timings(eng, &t, &b);
            print_timings_line(&t, color);
            continue;
        }

        if (n_hist + 2 > cap_hist) {
            cap_hist = cap_hist ? cap_hist * 2 : 16;
            hist = (hist_msg_t *)realloc(hist, cap_hist * sizeof(hist_msg_t));
        }
        hist[n_hist].role = strdup("user");
        hist[n_hist].content = strdup(line);
        hist[n_hist].reasoning = NULL;
        n_hist++;

        size_t total_m = n_hist + (sys_prompt && sys_prompt[0] ? 1 : 0);
        q4_chat_msg_t *cmsgs = (q4_chat_msg_t *)calloc(total_m, sizeof(q4_chat_msg_t));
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
        if (np <= 0 || !pids) { fprintf(stderr, "[tokenize failed]\n"); continue; }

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

int main(int argc, char **argv) {
    q4_install_signal_handlers();

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    q4_gen_params_t gp;
    q4_gen_params_default(&gp);

    bool mode_serve = false, mode_bench = false, mode_inter = false;
    bool mode_info = false, mode_abba = false, mode_nop_check = false, allow_special = false;
    bool idle_power_explicit = false;
    const char *tokenize_str = NULL;
    const char *host = "127.0.0.1";
    uint16_t port = 8080;
    const char *prompt = NULL;
    const char *prompt_file = NULL;
    const char *sys_prompt = NULL;
    const char *bench_prefill = "512,1780,4096";
    int bench_decode = 128;
    const char *bench_json = NULL;
    const char *verify_dir = NULL;
    const char *verify_tokens_csv = NULL;
    const char *img_paths[Q4_VIS_MAX_IMAGES_PER_REQ];
    uint32_t    n_images = 0u;
    const char *vis_dump_emb = NULL;
    bool use_color = isatty(STDOUT_FILENO) != 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        #define NEED_ARG() do { if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", a); return 2; } } while(0)
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (strcmp(a, "--version") == 0) { printf("q4-npu %s\n", Q4_VERSION_STR); return 0; }
        else if (strcmp(a, "--model") == 0) { NEED_ARG(); ecfg.model_path = argv[++i]; }
        else if (strcmp(a, "--engram") == 0) { NEED_ARG(); ecfg.engram_path = argv[++i]; }
        else if (strcmp(a, "--tokenizer") == 0) { NEED_ARG(); ecfg.tokenizer_path = argv[++i]; }
        else if (strcmp(a, "--dflash2") == 0) { NEED_ARG(); ecfg.dflash2_path = argv[++i]; }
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
                fprintf(stderr, "Invalid --vision-backend (use auto|gpu|cpu)\n"); return 2;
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
        else if (strcmp(a, "--expert-profile") == 0) { NEED_ARG(); ecfg.expert_profile_in = argv[++i]; }
        else if (strcmp(a, "--save-profile") == 0) { NEED_ARG(); ecfg.expert_profile_out = argv[++i]; }
        else if (strcmp(a, "--ram-budget-mb") == 0) { NEED_ARG(); ecfg.ram_budget_mb = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(a, "--max-context") == 0) { NEED_ARG(); ecfg.max_context = (uint32_t)strtoul(argv[++i], NULL, 10); }
        else if (strcmp(a, "--kv-resident-toks") == 0 || strcmp(a, "--kv-resident") == 0) {
            NEED_ARG(); ecfg.kv_resident_toks = (uint32_t)strtoul(argv[++i], NULL, 10);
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
        else if (strcmp(a, "--engram-cache-mb") == 0 || strcmp(a, "--ple-cache-mb") == 0) {
            NEED_ARG(); ecfg.engram_cache_mb = (uint32_t)strtoul(argv[++i], NULL, 10);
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
        else if (strcmp(a, "--tier2-mode") == 0 || strcmp(a, "--t2") == 0) {
            NEED_ARG();
            if (!q4_tier2_mode_from_str(argv[++i], &ecfg.tier2_mode)) {
                fprintf(stderr, "Invalid --tier2-mode (use hybrid-cpu|dma40|trio|copy)\n"); return 2;
            }
            ecfg.tier2_mode_explicit = true;
        }
        else if (strcmp(a, "--gpu-t2-share") == 0) {
            NEED_ARG();
            unsigned long gs = strtoul(argv[++i], NULL, 10);
            if (gs > 100ul) { fprintf(stderr, "Invalid --gpu-t2-share (use 0..100)\n"); return 2; }
            ecfg.gpu_t2_share = (uint32_t)gs;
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
        else if (strcmp(a, "--port") == 0) { NEED_ARG(); port = (uint16_t)atoi(argv[++i]); }
        else if (strcmp(a, "--prompt") == 0 || strcmp(a, "-p") == 0) { NEED_ARG(); prompt = argv[++i]; }
        else if (strcmp(a, "--prompt-file") == 0) { NEED_ARG(); prompt_file = argv[++i]; }
        else if (strcmp(a, "-i") == 0 || strcmp(a, "--interactive") == 0) { mode_inter = true; }
        else if (strcmp(a, "--bench") == 0) { mode_bench = true; }
        else if (strcmp(a, "--bench-prefill") == 0) { NEED_ARG(); bench_prefill = argv[++i]; }
        else if (strcmp(a, "--bench-decode") == 0) { NEED_ARG(); bench_decode = atoi(argv[++i]); }
        else if (strcmp(a, "--bench-json") == 0) { NEED_ARG(); bench_json = argv[++i]; }
        else if (strcmp(a, "--verify-golden") == 0) { NEED_ARG(); verify_dir = argv[++i]; }
        else if (strcmp(a, "--tokens") == 0) { NEED_ARG(); verify_tokens_csv = argv[++i]; }
        else if (strcmp(a, "--system") == 0) { NEED_ARG(); sys_prompt = argv[++i]; }
        else if (strcmp(a, "--think") == 0) {
            NEED_ARG();
            if (!q4_think_from_str(argv[++i], &gp.think_effort)) {
                fprintf(stderr, "Invalid --think value (use off|low|high|xhigh)\n"); return 2;
            }
        } else if (strcmp(a, "--spec") == 0) {
            NEED_ARG();
            if (!q4_spec_from_str(argv[++i], &gp.spec_mode)) {
                fprintf(stderr, "Invalid --spec value (use off|mtp|dflash2|ngram|auto)\n"); return 2;
            }
        } else if (strcmp(a, "--ngram-first") == 0) { gp.ngram_first = true; }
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
        else if (strcmp(a, "--mtp-window") == 0) { NEED_ARG(); gp.mtp_window = (uint32_t)strtoul(argv[++i], NULL, 10); }
        else if (strcmp(a, "--temp") == 0) { NEED_ARG(); gp.sample.temperature = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--top-p") == 0) { NEED_ARG(); gp.sample.top_p = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--top-k") == 0) { NEED_ARG(); gp.sample.top_k = atoi(argv[++i]); }
        else if (strcmp(a, "--min-p") == 0) { NEED_ARG(); gp.sample.min_p = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--thinking-budget") == 0) { NEED_ARG(); gp.thinking_budget = atoi(argv[++i]); }
        else if (strcmp(a, "--rep-penalty") == 0) { NEED_ARG(); gp.sample.repetition_penalty = strtof(argv[++i], NULL); }
        else if (strcmp(a, "--presence-penalty") == 0) { NEED_ARG(); gp.sample.presence_penalty = strtof(argv[++i], NULL); }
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

    /* #260: standalone --vision-dump-emb works without loading 14 GB .q4rm (0 MB extra RAM!) */
    if (vis_dump_emb && !prompt && !prompt_file && !mode_serve && !mode_inter && !mode_bench) {
        if (!ecfg.vision_path || n_images == 0u) {
            fprintf(stderr, "[q4-npu] ERROR: --vision-dump-emb requires --vision <model.q4v> and --image <path>\n");
            return 2;
        }
        q4_vis_encode_opts_t vopts;
        q4_vis_encode_opts_default(&vopts);
        vopts.backend = ecfg.vision_backend;
        vopts.override_min_pixels = ecfg.vision_override_min_pixels;
        if (ecfg.vision_override_min_pixels) vopts.min_pixels = ecfg.vision_min_pixels;
        if (ecfg.vision_max_pixels > 0u)     vopts.max_pixels = ecfg.vision_max_pixels;
        vopts.verbose = ecfg.verbose;
        q4_vis_emb_t ve;
        if (q4_vis_encode_file(ecfg.vision_path, img_paths[0], &vopts, &ve) != 0) {
            fprintf(stderr, "[q4-npu] ERROR: vision encode failed for '%s'\n", img_paths[0]);
            return 1;
        }
        int drc = q4_vis_save_q4ve(vis_dump_emb, &ve);
        if (drc == 0) {
            fprintf(stderr, "[q4-npu] vision: wrote %s ([%u, %u] grid=%ux%u backend=%s %.1f ms)\n",
                    vis_dump_emb, ve.n_tokens, ve.out_dim, ve.grid_y, ve.grid_x, ve.backend_used, ve.encode_ms);
        } else {
            fprintf(stderr, "[q4-npu] ERROR: failed to write '%s'\n", vis_dump_emb);
        }
        q4_vis_emb_free(&ve);
        return (drc == 0) ? 0 : 1;
    }

    q4_engine_t *eng = q4_engine_open(&ecfg);
    if (!eng) {
        fprintf(stderr, "[q4-npu] FATAL: failed to initialize engine\n");
        return 1;
    }

    int rc = 0;
    char *owned_prompt = NULL;
    if (prompt_file) {
        owned_prompt = read_entire_file(prompt_file);
        if (!owned_prompt) {
            fprintf(stderr, "[q4-npu] ERROR: cannot read '%s'\n", prompt_file);
            q4_engine_close(eng); return 1;
        }
        prompt = owned_prompt;
    }

    if (mode_info) {
        q4_engine_print_model_info(eng, stdout);
    } else if (tokenize_str) {
        q4_tokenizer_t *tk = q4_engine_tokenizer(eng);
        size_t sl = strlen(tokenize_str);
        int32_t need = q4_tok_encode(tk, tokenize_str, sl, allow_special, NULL, 0);
        if (need < 0) { rc = 1; }
        else {
            int32_t *ids = need ? (int32_t *)malloc((size_t)need * sizeof(int32_t)) : NULL;
            if (need > 0) q4_tok_encode(tk, tokenize_str, sl, allow_special, ids, need);
            for (int32_t k = 0; k < need; k++) printf("%s%d", k ? "," : "", ids[k]);
            putchar('\n');
            free(ids);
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
        int32_t *pids = (int32_t *)malloc(plen * sizeof(int32_t));
        uint32_t mod = (q4_engine_hw_info(eng)->vocab_size > 1000) ? 1000u : q4_engine_hw_info(eng)->vocab_size;
        for (uint32_t k = 0; k < plen; k++) pids[k] = (int32_t)(32u + ((k * 37u + 13u) % (mod - 32u)));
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
    } else if (mode_bench) {
        rc = run_bench(eng, &gp, bench_prefill, bench_decode, bench_json);
    } else if (mode_serve) {
        q4_http_config_t hcfg = {
            .host               = host,
            .port               = port,
            .default_think      = gp.think_effort,
            .default_spec       = gp.spec_mode,
            .default_draft_n    = gp.draft_n,
            .default_mtp_window = gp.mtp_window,
            .model_name         = NULL, /* auto-derive from loaded hw->quant_profile (#228) */
            .idle_power_ms      = ecfg.idle_power_ms
        };
        q4_http_server_t *srv = q4_http_start(eng, &hcfg);
        if (!srv) {
            fprintf(stderr, "[q4-npu] ERROR: failed to bind http://%s:%u\n", host, port);
            rc = 1;
        } else {
            fprintf(stderr, "[q4-npu] serving UI & OpenAI API at http://%s:%u (backend=%s, Ctrl-C to stop)\n",
                    host, q4_http_port(srv), q4_engine_hw_info(eng)->backend);
            rc = q4_http_serve_blocking(srv) == 0 ? 0 : 1;
            fprintf(stderr, "\n[q4-npu] shutting down cleanly...\n");
            q4_http_destroy(srv);
        }
    } else if (prompt) {
        q4_vis_emb_t  vis_embs[Q4_VIS_MAX_IMAGES_PER_REQ];
        q4_vis_span_t vis_spans[Q4_VIS_MAX_IMAGES_PER_REQ];
        uint32_t      n_vis_ok = 0u;
        memset(vis_embs, 0, sizeof(vis_embs));
        memset(vis_spans, 0, sizeof(vis_spans));
        bool vis_fail = false;
        if (n_images > 0u) {
            const char *vp = q4_engine_vision_path(eng);
            if (!vp) {
                fprintf(stderr, "[q4-npu] ERROR: --image requires --vision <model.q4v>\n");
                vis_fail = true;
            } else {
                q4_vis_encode_opts_t vopts;
                q4_engine_vision_opts(eng, &vopts);
                for (uint32_t ii = 0u; ii < n_images; ii++) {
                    if (q4_vis_encode_file(vp, img_paths[ii], &vopts, &vis_embs[ii]) != 0) {
                        fprintf(stderr, "[q4-npu] ERROR: failed to encode image '%s'\n", img_paths[ii]);
                        vis_fail = true; break;
                    }
                    vis_spans[ii].grid_t = vis_embs[ii].grid_t;
                    vis_spans[ii].grid_y = vis_embs[ii].grid_y;
                    vis_spans[ii].grid_x = vis_embs[ii].grid_x;
                    vis_spans[ii].emb    = vis_embs[ii].data;
                    n_vis_ok++;
                }
                if (!vis_fail && vis_dump_emb && n_vis_ok > 0u) {
                    (void)q4_vis_save_q4ve(vis_dump_emb, &vis_embs[0]);
                }
            }
        }
        if (vis_fail) {
            rc = 1;
        } else {
            q4_chat_msg_t msgs[2];
            size_t nm = 0;
            if (sys_prompt && sys_prompt[0]) {
                msgs[nm].role = "system"; msgs[nm].content = sys_prompt; msgs[nm].reasoning_content = NULL; nm++;
            }
            msgs[nm].role = "user"; msgs[nm].content = prompt; msgs[nm].reasoning_content = NULL; nm++;

            q4_tokenizer_t *tk = q4_engine_tokenizer(eng);
            int32_t *pids = NULL;
            int32_t np = q4_tok_apply_chat_template(tk, msgs, nm, gp.think_effort, true, true, &pids);
            if (np > 0 && pids && n_vis_ok > 0u) {
                /* Find exact user content start via LCP of two sentinel user prompts */
                int32_t *pa = NULL, *pb = NULL;
                msgs[nm - 1u].content = "A";
                int32_t na = q4_tok_apply_chat_template(tk, msgs, nm, gp.think_effort, true, true, &pa);
                msgs[nm - 1u].content = "B";
                int32_t nb = q4_tok_apply_chat_template(tk, msgs, nm, gp.think_effort, true, true, &pb);
                int32_t ins = 0;
                while (ins < na && ins < nb && ins < np && pa[ins] == pb[ins] && pa[ins] == pids[ins]) ins++;
                free(pa); free(pb);
                size_t add_toks = 0u;
                for (uint32_t ii = 0u; ii < n_vis_ok; ii++) add_toks += 2u + (size_t)vis_embs[ii].n_tokens;
                int32_t *exp_ids = (int32_t *)malloc(((size_t)np + add_toks) * sizeof(int32_t));
                if (!exp_ids) { free(pids); pids = NULL; np = -1; }
                else {
                    size_t w = 0u;
                    memcpy(exp_ids, pids, (size_t)ins * sizeof(int32_t)); w += (size_t)ins;
                    for (uint32_t ii = 0u; ii < n_vis_ok; ii++) {
                        exp_ids[w++] = (int32_t)Q4_VIS_TOK_VISION_START;
                        for (uint32_t m = 0u; m < vis_embs[ii].n_tokens; m++) {
                            exp_ids[w++] = (int32_t)Q4_VIS_TOK_IMAGE_PAD;
                        }
                        exp_ids[w++] = (int32_t)Q4_VIS_TOK_VISION_END;
                    }
                    memcpy(exp_ids + w, pids + ins, (size_t)(np - ins) * sizeof(int32_t));
                    w += (size_t)(np - ins);
                    free(pids);
                    pids = exp_ids;
                    np = (int32_t)w;
                }
            }
            if (np <= 0 || !pids) {
                fprintf(stderr, "[q4-npu] ERROR: tokenization failed\n");
                rc = 1;
            } else {
                q4_gen_params_t run_gp = gp;
                if (n_vis_ok > 0u) {
                    run_gp.vis_spans   = vis_spans;
                    run_gp.n_vis_spans = n_vis_ok;
                }
                cli_stream_ctx_t sc;
                memset(&sc, 0, sizeof(sc));
                sc.use_color = use_color;
                q4_turn_timings_t tm;
                q4_finish_reason_t pfr = q4_generate(eng, pids, (uint32_t)np, &run_gp, cli_tok_cb, &sc, NULL, NULL, &tm);
                if (sc.last_kind == 1) fputs(use_color ? "\n</think>\033[0m" : "\n</think>", stdout);
                fputc('\n', stdout);
                print_timings_line(&tm, use_color);
                if (pfr == Q4_FINISH_ERROR) {
                    fprintf(stderr, "[q4-npu] ERROR: generation failed (Q4_FINISH_ERROR)\n");
                    rc = 1;
                }
                free(sc.acc_reason);
                free(sc.acc_content);
                free(pids);
            }
        }
        for (uint32_t ii = 0u; ii < n_vis_ok; ii++) q4_vis_emb_free(&vis_embs[ii]);
    } else if (mode_inter) {
        rc = run_interactive(eng, &gp, sys_prompt, ecfg.idle_power_ms, use_color);
    } else {
        print_usage(argv[0]);
    }

    free(owned_prompt);
    q4_engine_close(eng);
    return rc;
}

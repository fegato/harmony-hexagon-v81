/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_reflex_cli.c — Standalone CLI for Bare-Metal ARM64 Tier-0 Reflex Runtime
 */

#define _GNU_SOURCE
#include "q4_reflex.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model <file.q4rf> [options]\n"
            "  --tokens <csv>         Prompt canonical token IDs (default: 1,2,3,4)\n"
            "  --max-tokens <n>       Tokens to decode (default: 32)\n"
            "  --threads <n>          Worker threads (default: 4)\n"
            "  --max-ctx <n>          Max context length (default: 4096)\n"
            "  --core-mask <hex>      CPU affinity bitmask (default: 0x3c mid-cores [2..5])\n"
            "  --bus-pace <tok_s>     LPDDR5X bus pacer cap in tok/s (0 = unthrottled)\n"
            "  --tps-cap <tok_s>      Alias for --bus-pace (0 = unthrottled)\n"
            "  --temp <f>             Sampling temperature (0 = greedy)\n"
            "  --top-k <n>            Top-k cutoff (default: 0)\n"
            "  --top-p <f>            Top-p nucleus cutoff (default: 1.0)\n"
            "  --repeat-penalty <f>   Repetition penalty (> 1.0 enables; default: disabled)\n"
            "  --repeat-last-n <n>    Repetition penalty window (default: 64)\n"
            "  --stop-tokens <csv>    Extra stop canonical token IDs (up to 8)\n"
            "  --ignore-eos           Do not stop on EOS / <|im_end|> / stop tokens\n"
            "  --no-loop-guard        Disable degenerate repetition loop detector\n"
            "  --seed <u64>           Deterministic PRNG seed\n"
            "  --no-sha256            Skip load-time payload SHA-256 verification\n"
            "  --verify-only          Open, verify integrity & print header/stats\n"
            "  --fastpath <query>     Evaluate fail-closed <1ms deterministic fast path & exit\n"
            "  --json                 Print telemetry JSON\n",
            prog);
}

static uint32_t parse_csv_ids(const char *csv, int32_t *out, uint32_t max_n) {
    uint32_t n = 0u;
    const char *p = csv;
    while (p && *p && n < max_n) {
        while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
        if (!*p) break;
        char *ep = NULL;
        long v = strtol(p, &ep, 10);
        if (!ep || ep == p) break;
        out[n++] = (int32_t)v;
        p = ep;
    }
    return n;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *fastpath_q = NULL;
    const char *tokens_csv = "1,2,3,4";
    uint32_t    max_tokens = 32u;
    bool        verify_only = false;
    bool        json_out    = false;

    q4_reflex_cfg_t cfg;
    q4_reflex_cfg_default(&cfg);
    q4_reflex_sample_cfg_t scfg;
    q4_reflex_sample_cfg_default(&scfg);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            tokens_csv = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg.num_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) {
            cfg.max_context_len = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--core-mask") == 0 && i + 1 < argc) {
            cfg.core_affinity_mask = strtoull(argv[++i], NULL, 0);
        } else if ((strcmp(argv[i], "--bus-pace") == 0 || strcmp(argv[i], "--tps-cap") == 0) && i + 1 < argc) {
            cfg.bus_pace_max_tok_s = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) {
            scfg.temperature = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            scfg.top_k = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            scfg.top_p = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            scfg.repeat_penalty = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--repeat-last-n") == 0 && i + 1 < argc) {
            scfg.repeat_last_n = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--stop-tokens") == 0 && i + 1 < argc) {
            scfg.n_stop_tokens = parse_csv_ids(argv[++i], scfg.stop_token_ids, Q4_RF_MAX_STOP_TOKENS);
        } else if (strcmp(argv[i], "--ignore-eos") == 0) {
            scfg.ignore_eos = true;
        } else if (strcmp(argv[i], "--no-loop-guard") == 0) {
            scfg.disable_loop_guard = true;
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            scfg.seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--no-sha256") == 0) {
            cfg.verify_sha256 = false;
        } else if (strcmp(argv[i], "--verify-only") == 0) {
            verify_only = true;
        } else if (strcmp(argv[i], "--fastpath") == 0 && i + 1 < argc) {
            fastpath_q = argv[++i];
        } else if (strcmp(argv[i], "--json") == 0) {
            json_out = true;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (fastpath_q) {
        q4_rf_fastpath_result_t fp;
        const q4_rf_fp_status_t st = q4_reflex_fastpath_eval_cstr(fastpath_q, &fp);
        if (json_out) {
            printf("{\"status\":%d,\"kind\":%d,\"lang\":%d,\"tool_hint\":%d,"
                   "\"route\":\"%s\",\"handle\":\"%s\",\"elapsed_us\":%.3f,"
                   "\"answer\":\"%s\",\"route_json\":%s}\n",
                   (int)st, (int)fp.kind, (int)fp.lang, (int)fp.tool_hint,
                   q4_reflex_route_name((q4_rf_route_t)fp.suggested_route),
                   q4_reflex_handle_name((q4_rf_handle_t)fp.suggested_handle),
                   (double)fp.elapsed_ns * 1e-3,
                   fp.answer,
                   fp.route_json[0] ? fp.route_json : "null");
        } else if (st == Q4_RF_FP_SOLVED) {
            printf("SOLVED (%.3f us): %s\n", (double)fp.elapsed_ns * 1e-3, fp.answer);
        } else if (st == Q4_RF_FP_TOOL_HINT) {
            printf("TOOL_HINT (%.3f us): %s (tool=%d)\n",
                   (double)fp.elapsed_ns * 1e-3, fp.route_json, (int)fp.tool_hint);
        } else {
            printf("NO_MATCH (%.3f us) -> route to V7 35B MoE\n", (double)fp.elapsed_ns * 1e-3);
        }
        return 0;
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 2;
    }

    q4_reflex_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_reflex_open(model_path, &cfg, &eng, err, sizeof(err));
    if (rc != Q4_RF_OK || !eng) {
        fprintf(stderr, "q4-reflex open failed (rc=%d): %s\n", rc, err);
        return 1;
    }

    q4_rf_header_t hdr;
    q4_reflex_get_header(eng, &hdr);

    if (!verify_only) {
        int32_t prompt[1024];
        uint32_t n_prompt = parse_csv_ids(tokens_csv, prompt, 1024u);
        if (n_prompt == 0u) {
            fprintf(stderr, "q4-reflex: empty --tokens list\n");
            q4_reflex_close(eng);
            return 2;
        }
        int32_t *out_toks = NULL;
        if (max_tokens > 0u) {
            out_toks = (int32_t *)calloc((size_t)max_tokens, sizeof(int32_t));
            if (!out_toks) {
                fprintf(stderr, "q4-reflex: out of memory allocating %u output tokens\n", max_tokens);
                q4_reflex_close(eng);
                return 1;
            }
        }
        uint32_t n_gen = 0u;
        rc = q4_reflex_generate(eng, prompt, n_prompt, max_tokens, &scfg, NULL, NULL, out_toks, &n_gen);
        if (rc != Q4_RF_OK) {
            fprintf(stderr, "q4-reflex generate failed (rc=%d): %s\n", rc, q4_reflex_last_error(eng));
            free(out_toks);
            q4_reflex_close(eng);
            return 1;
        }
        if (!json_out) {
            printf("generated (%u):", n_gen);
            if (out_toks) {
                for (uint32_t i = 0u; i < n_gen && i < max_tokens; i++) printf(" %d", out_toks[i]);
            }
            printf("\n");
        }
        free(out_toks);
    }

    if (json_out) {
        char *j = q4_reflex_format_stats_json(eng);
        if (j) {
            printf("%s\n", j);
            free(j);
        }
    } else {
        q4_reflex_stats_t s;
        q4_reflex_get_stats(eng, &s);
        printf("arch=%s layers=%u hidden=%u vocab=%u/%u backend=%s threads=%u core_mask=0x%llx\n",
               hdr.arch_name, hdr.num_layers, hdr.hidden_size,
               hdr.pruned_vocab_size, hdr.vocab_size,
               s.backend_name, s.num_threads, (unsigned long long)s.applied_core_mask);
        printf("load=%.2fms sha256=%.2fms(hw=%d,ok=%d) prefill=%.2f tok/s decode=%.2f tok/s (compute=%.2f, sleep=%.2fms, allocs=%llu)\n",
               s.load_ms, s.sha256_ms, s.sha256_hw_used ? 1 : 0, s.sha256_verified ? 1 : 0,
               s.prefill_tok_s, s.decode_tok_s, s.decode_compute_tok_s, s.paced_sleep_ms,
               (unsigned long long)s.decode_alloc_count);
    }

    q4_reflex_close(eng);
    return 0;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif

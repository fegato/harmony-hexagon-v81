/* SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <remote.h>
#include "q4_dsp.h"

int main(void) {
    struct remote_rpc_control_unsigned_module um;
    memset(&um, 0, sizeof(um));
    um.domain = CDSP_DOMAIN_ID;
    um.enable = 1;
    int urc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

    remote_handle64 h = 0;
    const char *uri = q4_dsp_URI "&_dom=cdsp";
    int orc = q4_dsp_open(uri, &h);
    printf("unsigned_rc=0x%x open_rc=0x%x handle=0x%llx\n", urc, orc, (unsigned long long)h);
    if (orc != 0) return 1;

    uint32_t abi=0, hwt=0, hvx=0, hmx=0, vtcm=0, clk=0;
    int32_t prc=0, hrc=0;
    int crc = q4_dsp_get_caps(h, &abi, &hwt, &hvx, &hmx, &vtcm, &clk, &prc, &hrc);
    printf("caps_rc=0x%x abi=0x%08x hw_threads=%u hvx_128b=%u hmx=%u vtcm_bytes=%u (%.2f MiB) clk_mhz=%u power_rc=0x%x hmx_lock_rc=0x%x\n",
           crc, abi, hwt, hvx, hmx, vtcm, vtcm/1048576.0, clk, prc, hrc);

    struct { uint32_t id; const char *name; uint32_t k; uint32_t iters; int has_ref; } tests[] = {
        {0, "dot_i8_i8",            2048, 2000, 1},
        {1, "sum_sq_f32",           2048, 2000, 1},
        {2, "stream_read_nt",       8192, 1000, 0},
        {3, "dot_f16_f16",          2048, 2000, 0},
        {4, "dot_bf16_bf16",        2048, 2000, 0},
        {5, "dot_f32_f32",          2048, 2000, 1},
        {6, "dot_u8_i8",            2048, 2000, 1},
        {7, "xnor_popcnt_w1",       2048, 2000, 1},
        {8, "fwht64_f32",           2048, 1000, 1},
        {9, "unpack_tile32_w4_f16", 2048, 2000, 0},
        {10, "ng_isa_11_selftest",  2048, 1,    0},
    };
    printf("\n%-22s %6s %6s | %10s %10s | %10s %10s | %8s\n",
           "Kernel", "K", "Iters", "C_pcyc/it", "C_us", "S_pcyc/it", "S_us", "Speedup");
    printf("-----------------------------------------------------------------------------------------------\n");
    for (size_t i = 0; i < sizeof(tests)/sizeof(tests[0]); i++) {
        uint64_t cu=0, cp=0, su=0, sp=0;
        float cc=0.0f, sc=0.0f;
        (void)q4_dsp_bench_kernel(h, tests[i].id, 1, 1, tests[i].k, 16, 0, &su, &sp, &sc);
        int sr = q4_dsp_bench_kernel(h, tests[i].id, 1, 1, tests[i].k, tests[i].iters, 0, &su, &sp, &sc);
        if (tests[i].has_ref) {
            (void)q4_dsp_bench_kernel(h, tests[i].id, 1, 1, tests[i].k, 16, 1, &cu, &cp, &cc);
            int cr = q4_dsp_bench_kernel(h, tests[i].id, 1, 1, tests[i].k, tests[i].iters, 1, &cu, &cp, &cc);
            double cpi = (double)cp / tests[i].iters;
            double spi = (double)sp / tests[i].iters;
            double spd = (spi > 0.0) ? (cpi / spi) : 0.0;
            printf("%-22s %6u %6u | %10.1f %10llu | %10.1f %10llu | %7.2fx  (rc=%d/%d)\n",
                   tests[i].name, tests[i].k, tests[i].iters,
                   cpi, (unsigned long long)cu, spi, (unsigned long long)su, spd, cr, sr);
        } else {
            double spi = (double)sp / tests[i].iters;
            printf("%-22s %6u %6u | %10s %10s | %10.1f %10llu | %8s  (rc=%d chk=%.6g)\n",
                   tests[i].name, tests[i].k, tests[i].iters,
                   "n/a", "n/a", spi, (unsigned long long)su, "v81-only", sr, sc);
        }
    }
    q4_dsp_close(h);
    return 0;
}
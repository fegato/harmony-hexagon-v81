#!/usr/bin/env python3
"""
test_q4_bench_norm.py - Offline unit tests for tools/q4_bench_norm.py.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import q4_bench_norm as bn  # noqa: E402


def _make_mock_remote_output(
    *,
    raw_stdout: str,
    screen_state: str = "Asleep",
    gpu_busy: int = 1200,
    gpu_total: int = 100000,
    cpu_total_0: int = 100000,
    cpu_busy_0: int = 10000,
    cpu_total_1: int = 108000,
    cpu_busy_1: int = 14200,
    target_jiffies: int = 4000,
    perf_khz: int = 3630000,
    prime_khz: int = 4400000,
    temp_cpu_0_mc: int = 38000,
    temp_cpu_1_mc: int = 41500,
    temp_nsp_0_mc: int = 36000,
    temp_nsp_1_mc: int = 39000,
    temp_batt_0_mc: int = 31000,
    temp_batt_1_mc: int = 31500,
    temp_skin_0_mc: int = 33000,
    temp_skin_1_mc: int = 34200,
    mem_avail_0_kb: int = 8500000,
    mem_avail_1_kb: int = 8100000,
    swap_free_0_kb: int = 4096000,
    swap_free_1_kb: int = 4096000,
    pgmaj_0: int = 1000,
    pgmaj_1: int = 1020,
    pswpin_0: int = 50,
    pswpin_1: int = 50,
    exit_code: int = 0,
) -> str:
    idle_0 = cpu_total_0 - cpu_busy_0
    idle_mid = (cpu_total_0 + cpu_total_1) // 2 - (cpu_busy_0 + cpu_busy_1) // 2
    busy_mid = (cpu_busy_0 + cpu_busy_1) // 2
    idle_1 = cpu_total_1 - cpu_busy_1

    def _tick(ts: int, tpid: int, scr: str, gb: int, gt: int, b: int, idl: int,
              tc: int, tn: int, tb: int, tsk: int, ma: int, sf: int, pg: int, ps: int,
              pstat: str = "") -> str:
        lines = [
            f"===TICK {ts} {tpid}===",
            f"SCREEN mWakefulness={scr}",
            f"GPU {gb} {gt}",
            f"STAT cpu  {b} 0 0 {idl} 0 0 0 0 0 0",
            f"POLICY policy0 {perf_khz} 3630000 6",
            f"POLICY policy6 {prime_khz} 4400000 2",
            f"THERM cpu-0-0 {tc}",
            f"THERM nsp-0 {tn}",
            f"THERM battery {tb}",
            f"THERM skin-msm-therm {tsk}",
            f"MEM MemAvailable:   {ma} kB",
            f"MEM SwapFree:       {sf} kB",
            f"VM pgmajfault {pg}",
            f"VM pswpin {ps}",
        ]
        if pstat:
            lines.append(f"PSTAT {pstat}")
        lines.append("===ENDTICK===")
        return "\n".join(lines)

    pre = _tick(1000, 0, screen_state, 0, 100000, cpu_busy_0, idle_0,
                temp_cpu_0_mc, temp_nsp_0_mc, temp_batt_0_mc, temp_skin_0_mc,
                mem_avail_0_kb, swap_free_0_kb, pgmaj_0, pswpin_0)
    mid = _tick(1250, 4242, screen_state, gpu_busy, gpu_total, busy_mid, idle_mid,
                (temp_cpu_0_mc + temp_cpu_1_mc) // 2, (temp_nsp_0_mc + temp_nsp_1_mc) // 2,
                temp_batt_0_mc, temp_skin_0_mc, mem_avail_1_kb, swap_free_1_kb,
                (pgmaj_0 + pgmaj_1) // 2, pswpin_0,
                pstat=f"4242 (q4-npu main) R 1 4242 4242 0 -1 0 0 0 0 0 {target_jiffies // 2} 0 0 0 20 0 1 0 100")
    post = _tick(1500, 0, screen_state, gpu_busy, gpu_total, cpu_busy_1, idle_1,
                 temp_cpu_1_mc, temp_nsp_1_mc, temp_batt_1_mc, temp_skin_1_mc,
                 mem_avail_1_kb, swap_free_1_kb, pgmaj_1, pswpin_1)

    # Reaped inner shell stat with exact target_jiffies in cutime (field 16)
    child_stat = f"4242 (sh) S 1 4242 4242 0 -1 0 0 0 0 0 0 0 {target_jiffies} 0 20 0 1 0 100"
    return (
        f"===Q4BN_META rc={exit_code} t0=1000000000 t1=1500000000===\n"
        f"CHILD_RC={exit_code}\n"
        f"CHILD_STAT {child_stat}\n"
        f"===Q4BN_OUT_START===\n"
        f"{raw_stdout}\n"
        f"===Q4BN_OUT_END===\n"
        f"===Q4BN_TEL_START===\n"
        f"{pre}\n{mid}\n{post}\n"
        f"===Q4BN_TEL_END===\n"
    )


class TestParsersAndTelemetry(unittest.TestCase):
    def test_proc_stat_parser(self) -> None:
        raw = (
            "cpu  12000 500 3500 80000 1000 200 800 0 0 0\n"
            "cpu0 1500 100 400 10000 100 20 80 0 0 0\n"
        )
        st = bn.parse_proc_stat(raw)
        self.assertEqual(st.total, 98000)
        self.assertEqual(st.busy, 17000)  # total - idle(80000) - iowait(1000)

    def test_proc_pid_stat_spaces_and_parens_and_tree(self) -> None:
        lines = [
            "100 (q4-npu (worker) 1) R 1 100 100 0 -1 0 0 0 0 0 150 50 30 10 20 0 6 0 10",
            "101 (child helper) R 100 100 100 0 -1 0 0 0 0 0 80 20 0 0 20 0 1 0 12",
            "200 (com.whatsapp) S 1 200 200 0 -1 0 0 0 0 0 9999 999 0 0 20 0 8 0 5",
        ]
        # root(150+50) + root_reaped(30+10) + child(80+20) = 340 (ignores pid 200!)
        self.assertEqual(bn.compute_target_tree_jiffies(lines, 100), 340)

    def test_gpubusy_dumpsys_meminfo_vmstat(self) -> None:
        self.assertEqual(bn.parse_gpubusy("  45210   100000 \n"), (45210, 100000))
        self.assertEqual(bn.parse_dumpsys_wakefulness("  mWakefulness=Awake\n"), "Awake")
        self.assertEqual(bn.parse_dumpsys_wakefulness("  mWakefulness=Dozing\n"), "Dozing")
        self.assertEqual(bn.parse_dumpsys_wakefulness("  mWakefulness=Asleep\n"), "Asleep")
        mem = "MemTotal: 15800000 kB\nMemAvailable: 7340032 kB\nSwapFree: 3145728 kB\n"
        self.assertEqual(bn.parse_proc_meminfo(mem), (7340032, 3145728))
        vm = "nr_free_pages 123\npgmajfault 4123\npswpin 77\n"
        self.assertEqual(bn.parse_proc_vmstat(vm), (4123, 77))

    def test_thermal_zone_classification_and_units(self) -> None:
        self.assertAlmostEqual(bn.normalize_temp_c(42500) or 0.0, 42.5)
        self.assertAlmostEqual(bn.normalize_temp_c(38) or 0.0, 38.0)
        self.assertIsNone(bn.normalize_temp_c(-273000))
        self.assertEqual(bn.classify_thermal_zone("battery"), "battery")
        self.assertEqual(bn.classify_thermal_zone("skin-msm-therm"), "skin")
        self.assertEqual(bn.classify_thermal_zone("cpu-0-0"), "cpu")
        self.assertEqual(bn.classify_thermal_zone("nsp-0"), "nsp")

    def test_metric_extractors(self) -> None:
        q4_line = "[read: 180.5 tok/s | write: 10.63 tok/s (zero-miss: 13.29) | cache: 92.1%]"
        v, k = bn.extract_metric(q4_line, 500.0, metric_field="auto")
        self.assertAlmostEqual(v, 13.29)
        self.assertEqual(k, "tps")

        vw, kw = bn.extract_metric(q4_line, 500.0, metric_field="write")
        self.assertAlmostEqual(vw, 10.63)
        self.assertEqual(kw, "tps")

        vis_line = "[q4-npu] vision: wrote out.q4ve ([64, 2048] grid=8x8 backend=neon-i8mm 292.9 ms)"
        vv, kv = bn.extract_metric(vis_line, 310.0, metric_field="auto")
        self.assertAlmostEqual(vv, 292.9)
        self.assertEqual(kv, "ms")

        vr, kr = bn.extract_metric("CUSTOM_SCORE=42.75", 100.0, metric_regex=r"CUSTOM_SCORE=([0-9.]+)", metric_kind="tps")
        self.assertAlmostEqual(vr, 42.75)
        self.assertEqual(kr, "tps")


class TestContentionAndNormalization(unittest.TestCase):
    def test_idle_vs_youtube_whatsapp_contended_classification(self) -> None:
        th = bn.ContentionThresholds(
            max_gpu_pct=15.0, max_other_cpu_pct=15.0,
            max_pgmajfault_delta=256, min_mem_avail_mb=4096.0,
        )
        # 1. Clean IDLE run (Asleep, GPU 1.2%, other_cpu 2.5%, MemAvail ~7910 MiB, pgmaj +20)
        idle_out = _make_mock_remote_output(
            raw_stdout="write: 10.80 tok/s (zero-miss: 13.30)",
            screen_state="Asleep",
            gpu_busy=1200, gpu_total=100000,
            cpu_total_0=100000, cpu_busy_0=10000,
            cpu_total_1=108000, cpu_busy_1=14200, target_jiffies=4000,  # other = 200/8000 = 2.5%
            perf_khz=3630000, prime_khz=4400000,
            mem_avail_0_kb=8500000, mem_avail_1_kb=8100000,
            pgmaj_0=1000, pgmaj_1=1020,
        )
        with mock.patch.object(
            bn, "run_adb_shell",
            side_effect=[
                subprocess.CompletedProcess([], 0, _make_mock_remote_output(raw_stdout=""), ""),  # mem guard
                subprocess.CompletedProcess([], 0, idle_out, ""),
            ],
        ):
            s_idle = bn.execute_remote_bench_run(
                "adb", None, "cmd", 0, "A", 0, th, sample_interval_s=0.25,
            )
        self.assertEqual(s_idle.status, "IDLE")
        self.assertEqual(s_idle.reasons, [])
        self.assertAlmostEqual(s_idle.raw_value, 13.30, places=2)
        # Weighted GHz = (6*3.63 + 2*4.40) / 8 = 3.8225 GHz
        self.assertAlmostEqual(s_idle.telemetry.cpu_ghz, 3.8225, places=4)
        self.assertAlmostEqual(s_idle.telemetry.perf_ghz.mean_ghz, 3.63, places=3)
        self.assertAlmostEqual(s_idle.telemetry.prime_ghz.mean_ghz, 4.40, places=3)
        self.assertAlmostEqual(s_idle.telemetry.other_cpu_pct, 2.5, places=1)
        self.assertAlmostEqual(s_idle.telemetry.adreno_gpu_pct, 1.2, places=1)
        self.assertAlmostEqual(s_idle.telemetry.thermal.delta_t_c, 3.5, places=1)
        self.assertAlmostEqual(s_idle.norm_value, 13.30 / 3.8225, places=3)

        # 2. Simulated daily-driver YouTube + WhatsApp + low RAM CONTENDED run
        cont_out = _make_mock_remote_output(
            raw_stdout="write: 7.40 tok/s (zero-miss: 9.10)",
            screen_state="Awake",
            gpu_busy=48000, gpu_total=100000,  # 48% Adreno YouTube/UI playback!
            cpu_total_0=200000, cpu_busy_0=20000,
            cpu_total_1=208000, cpu_busy_1=26400, target_jiffies=4000,  # other = 2400/8000 = 30.0%!
            perf_khz=2400000, prime_khz=3000000,
            mem_avail_0_kb=4500000, mem_avail_1_kb=3200000,  # drops below 4096 MiB!
            swap_free_0_kb=4096000, swap_free_1_kb=3584000,  # +500 MiB swap used
            pgmaj_0=2000, pgmaj_1=2600,  # +600 major page faults!
        )
        with mock.patch.object(
            bn, "run_adb_shell",
            side_effect=[
                subprocess.CompletedProcess([], 0, _make_mock_remote_output(raw_stdout=""), ""),
                subprocess.CompletedProcess([], 0, cont_out, ""),
            ],
        ):
            s_cont = bn.execute_remote_bench_run(
                "adb", None, "cmd", 1, "A", 1, th, sample_interval_s=0.25,
            )
        self.assertEqual(s_cont.status, "CONTENDED")
        joined = " ".join(s_cont.reasons)
        self.assertIn("screen_state=Awake", joined)
        self.assertIn("adreno_gpu_pct=48.0%>15.0%", joined)
        self.assertIn("other_cpu_pct=30.0%>15.0%", joined)
        self.assertIn("pgmajfault_delta=600>256", joined)
        self.assertIn("mem_avail_mb=", joined)
        self.assertAlmostEqual(s_cont.telemetry.swap_delta_mb, 500.0, places=1)

    def test_abba_interleaved_pairing_markdown_json_and_reanalyze(self) -> None:
        # Verify classic A-B-B-A schedule for pairs=2
        self.assertEqual(bn.build_abba_schedule(2), [(0, "A"), (0, "B"), (1, "B"), (1, "A")])
        self.assertEqual(
            bn.build_abba_schedule(4),
            [(0, "A"), (0, "B"), (1, "B"), (1, "A"), (2, "A"), (2, "B"), (3, "B"), (3, "A")],
        )

        # Simulate 3 A-B-B-A pairs (6 runs):
        #   Pair 0 (IDLE):      A=10.0 tok/s @ 3.80 GHz, B=12.0 tok/s @ 3.80 GHz -> +20.0%
        #   Pair 1 (CONTENDED): A=6.0 (YouTube),         B=11.8 (clean)          -> excluded from IDLE pairs!
        #   Pair 2 (IDLE):      A=10.5 tok/s @ 4.00 GHz, B=12.6 tok/s @ 4.00 GHz -> +20.0%
        th = bn.ContentionThresholds()
        outputs = [
            # Pair 0: A (IDLE), B (IDLE)
            _make_mock_remote_output(raw_stdout="write: 10.00 tok/s", screen_state="Asleep",
                                     perf_khz=3600000, prime_khz=4400000),
            _make_mock_remote_output(raw_stdout="write: 12.00 tok/s", screen_state="Asleep",
                                     perf_khz=3600000, prime_khz=4400000),
            # Pair 1: B (IDLE), A (CONTENDED: Awake + GPU 45% + WhatsApp CPU 25%)
            _make_mock_remote_output(raw_stdout="write: 11.80 tok/s", screen_state="Asleep",
                                     perf_khz=3600000, prime_khz=4400000),
            _make_mock_remote_output(raw_stdout="write: 6.00 tok/s", screen_state="Awake",
                                     gpu_busy=45000, gpu_total=100000,
                                     cpu_total_0=100000, cpu_busy_0=10000,
                                     cpu_total_1=108000, cpu_busy_1=16000, target_jiffies=4000,
                                     perf_khz=2500000, prime_khz=3000000),
            # Pair 2: A (IDLE), B (IDLE)
            _make_mock_remote_output(raw_stdout="write: 10.50 tok/s", screen_state="Asleep",
                                     perf_khz=3800000, prime_khz=4600000),
            _make_mock_remote_output(raw_stdout="write: 12.60 tok/s", screen_state="Asleep",
                                     perf_khz=3800000, prime_khz=4600000),
        ]
        # Each run makes 1 mem-guard snapshot call + 1 run call
        side_effects: list[subprocess.CompletedProcess[str]] = []
        for out in outputs:
            side_effects.append(subprocess.CompletedProcess([], 0, _make_mock_remote_output(raw_stdout=""), ""))
            side_effects.append(subprocess.CompletedProcess([], 0, out, ""))

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "abba_report.json"
            mpath = Path(td) / "abba_report.md"
            with mock.patch.object(bn, "run_adb_shell", side_effect=side_effects):
                rc = bn.main([
                    "--mode", "abba",
                    "--cmd-a", "echo A",
                    "--cmd-b", "echo B",
                    "--pairs", "3",
                    "--cooldown-sec", "0",
                    "--metric-field", "write",
                    "--json-out", str(jpath),
                    "--md-out", str(mpath),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(jpath.read_text(encoding="utf-8"))
            md = mpath.read_text(encoding="utf-8")

            self.assertEqual(rep["n_runs"], 6)
            self.assertEqual(rep["n_idle"], 5)
            self.assertEqual(rep["n_contended"], 1)
            self.assertEqual(rep["abba"]["n_pairs_total"], 3)
            self.assertEqual(rep["abba"]["n_pairs_idle"], 2)
            # Clean IDLE pairs give exact +20.0% raw & freq-normalized!
            self.assertAlmostEqual(rep["abba"]["idle_raw_median_gain_pct"], 20.0, places=2)
            self.assertAlmostEqual(rep["abba"]["idle_norm_median_gain_pct"], 20.0, places=2)
            self.assertIn("Interleaved A-B-B-A Paired Delta", md)
            self.assertIn("CONTENDED", md)
            self.assertIn("screen_state=Awake", md)

            # Test --mode reanalyze round-trip with relaxed thresholds
            jpath2 = Path(td) / "reanalyzed.json"
            rc2 = bn.main([
                "--mode", "reanalyze",
                "--analyze-json", str(jpath),
                "--allow-screen-awake",
                "--max-gpu-pct", "90",
                "--max-other-cpu-pct", "90",
                "--json-out", str(jpath2),
            ])
            self.assertEqual(rc2, 0)
            rep2 = json.loads(jpath2.read_text(encoding="utf-8"))
            self.assertEqual(rep2["n_idle"], 6)
            self.assertEqual(rep2["abba"]["n_pairs_idle"], 3)

    def test_vision_ms_normalization_invariance(self) -> None:
        # 3,796 ms @ 0.384 GHz -> 1457.66 ms*GHz; 292.9 ms @ 4.0 GHz -> 1171.6 ms*GHz
        self.assertAlmostEqual(bn.normalize_metric(292.9, "ms", 4.0), 1171.6, places=1)
        self.assertAlmostEqual(bn.normalize_metric(13.29, "tps", 3.8225), 13.29 / 3.8225, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)

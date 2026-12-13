#!/usr/bin/env python3
"""
q4_bench_norm.py - Daily-driver contention-aware Android 16 SM8850 benchmark
                   telemetry sampler, classifier, normalizer, and A-B-B-A runner.

SPDX-License-Identifier: Apache-2.0

Python 3.12 standard library only. Zero hardcoded serials, private IPs, or local paths.

Samples unrooted Android 16 telemetry before, during (250 ms remote shell ticks),
and after each benchmark run:
  - screen_state     : dumpsys power (mWakefulness= Awake vs Dozing/Asleep)
  - adreno_gpu_pct   : /sys/class/kgsl/kgsl-3d0/gpubusy (busy / total * 100)
  - other_cpu_pct    : (/proc/stat busy delta - target tree utime+stime delta) / total delta
  - cpu_ghz          : /sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq (perf + prime)
  - temp_c / delta_t : /sys/class/thermal/thermal_zone*/temp (battery/skin/cpu/nsp)
  - mem/swap/faults  : /proc/meminfo (MemAvailable, SwapFree) + /proc/vmstat (pgmajfault, pswpin)

Classifies each run as IDLE vs CONTENDED (with explicit reason list), normalizes
raw metrics against CPU frequency (tok/s/GHz or ms*GHz) and thermal drift (delta_t_c),
and supports interleaved A-B-B-A pairing with clean Markdown + JSON output.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# ============================================================================
# 1. Data Structures & Thresholds
# ============================================================================

@dataclass
class ContentionThresholds:
    max_gpu_pct: float = 15.0
    max_other_cpu_pct: float = 15.0
    max_pgmajfault_delta: int = 256
    min_mem_avail_mb: float = 4096.0
    flag_screen_awake: bool = True


@dataclass
class ProcStatCpu:
    total: int = 0
    busy: int = 0


@dataclass
class PolicyFreqInfo:
    policy: str
    cur_khz: int
    max_khz: int = 0
    n_cpus: int = 1


@dataclass
class TelemetryTick:
    ts_ms: int = 0
    screen_state: str = "Unknown"
    gpu_busy: int = 0
    gpu_total: int = 0
    cpu_total_jiffies: int = 0
    cpu_busy_jiffies: int = 0
    target_jiffies: int = 0
    policies: list[PolicyFreqInfo] = field(default_factory=list)
    temps_c: dict[str, float] = field(default_factory=dict)  # zone_name -> deg C
    mem_avail_kb: int = 0
    swap_free_kb: int = 0
    pgmajfault: int = 0
    pswpin: int = 0


@dataclass
class ClusterFreqSummary:
    mean_ghz: float = 0.0
    min_ghz: float = 0.0
    max_ghz: float = 0.0


@dataclass
class ThermalSummary:
    start_c: float = 0.0
    end_c: float = 0.0
    max_c: float = 0.0
    delta_t_c: float = 0.0
    zones_start_c: dict[str, float] = field(default_factory=dict)
    zones_end_c: dict[str, float] = field(default_factory=dict)
    zones_delta_c: dict[str, float] = field(default_factory=dict)


@dataclass
class RunTelemetrySummary:
    screen_state: str = "Unknown"
    adreno_gpu_pct: float = 0.0
    adreno_gpu_peak_pct: float = 0.0
    other_cpu_pct: float = 0.0
    target_cpu_pct: float = 0.0
    total_cpu_pct: float = 0.0
    cpu_ghz: float = 0.0
    prime_ghz: ClusterFreqSummary = field(default_factory=ClusterFreqSummary)
    perf_ghz: ClusterFreqSummary = field(default_factory=ClusterFreqSummary)
    thermal: ThermalSummary = field(default_factory=ThermalSummary)
    mem_avail_mb: float = 0.0
    mem_avail_start_mb: float = 0.0
    mem_avail_end_mb: float = 0.0
    swap_delta_mb: float = 0.0
    pgmajfault_delta: int = 0
    pswpin_delta: int = 0
    n_ticks: int = 0


@dataclass
class BenchSample:
    run_idx: int
    arm: str                     # "A", "B", or "SINGLE"
    pair_idx: int                # 0-based pair index in ABBA (or run_idx in single)
    cmd: str
    exit_code: int
    wall_ms: float
    metric_kind: str             # "tps" (higher better) or "ms" (lower better)
    raw_value: float
    norm_value: float            # tok/s/GHz (tps) or ms*GHz (ms)
    status: str                  # "IDLE", "CONTENDED", or "FAILED"
    reasons: list[str]
    telemetry: RunTelemetrySummary
    stdout_tail: str = ""


# ============================================================================
# 2. Pure Parsers for Linux / Android 16 ProcFS & SysFS Outputs
# ============================================================================

def parse_proc_stat(text: str) -> ProcStatCpu:
    """Parse aggregate `cpu ` line from /proc/stat into (total, busy) jiffies."""
    for line in text.splitlines():
        if line.startswith("cpu "):
            parts = line.split()
            vals = [int(x) for x in parts[1:] if x.isdigit()]
            if len(vals) < 4:
                return ProcStatCpu()
            # user, nice, system, idle, [iowait, irq, softirq, steal, ...]
            total = sum(vals[:8])
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            busy = max(0, total - idle)
            return ProcStatCpu(total=total, busy=busy)
    return ProcStatCpu()


def parse_proc_pid_stat_line(line: str) -> Optional[tuple[int, int, int, int]]:
    """Parse one /proc/<pid>/stat line -> (pid, ppid, utime+stime, cutime+cstime).

    Handles spaces and parentheses inside comm by splitting at the LAST ')'.
    """
    rparen = line.rfind(")")
    lparen = line.find("(")
    if lparen < 0 or rparen <= lparen:
        return None
    try:
        pid = int(line[:lparen].strip())
        rest = line[rparen + 1:].split()
        # rest[0]=state, rest[1]=ppid, ..., rest[11]=utime, rest[12]=stime, rest[13]=cutime, rest[14]=cstime
        if len(rest) < 15:
            return None
        ppid = int(rest[1])
        self_j = int(rest[11]) + int(rest[12])
        child_j = int(rest[13]) + int(rest[14])
        return pid, ppid, self_j, child_j
    except ValueError:
        return None


def compute_target_tree_jiffies(pid_stat_lines: list[str], root_pid: int) -> int:
    """Sum (utime+stime) across live process subtree rooted at root_pid + root (cutime+cstime)."""
    if root_pid <= 0:
        return 0
    parsed: dict[int, tuple[int, int, int]] = {}
    children_map: dict[int, list[int]] = {}
    for ln in pid_stat_lines:
        item = parse_proc_pid_stat_line(ln)
        if item is None:
            continue
        pid, ppid, self_j, child_j = item
        parsed[pid] = (ppid, self_j, child_j)
        children_map.setdefault(ppid, []).append(pid)

    if root_pid not in parsed:
        return 0

    total = parsed[root_pid][2]  # cutime + cstime of root covers already-reaped children
    stack = [root_pid]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur in parsed:
            total += parsed[cur][1]
        for ch in children_map.get(cur, ()):
            if ch not in seen:
                stack.append(ch)
    return total


def parse_gpubusy(text: str) -> tuple[int, int]:
    """Parse `/sys/class/kgsl/kgsl-3d0/gpubusy` (`<busy> <total>`)."""
    parts = text.strip().split()
    if len(parts) >= 2:
        try:
            b = int(parts[0])
            t = int(parts[1])
            if b >= 0 and t >= 0:
                return b, t
        except ValueError:
            pass
    return 0, 0


def parse_dumpsys_wakefulness(text: str) -> str:
    """Parse `mWakefulness=<State>` from `dumpsys power` output."""
    m = re.search(r"mWakefulness\s*=\s*([A-Za-z]+)", text)
    if m:
        return m.group(1)
    return "Unknown"


def parse_proc_meminfo(text: str) -> tuple[int, int]:
    """Parse (MemAvailable_kB, SwapFree_kB) from /proc/meminfo."""
    mem_avail = 0
    swap_free = 0
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_avail = int(parts[1])
        elif line.startswith("SwapFree:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                swap_free = int(parts[1])
    return mem_avail, swap_free


def parse_proc_vmstat(text: str) -> tuple[int, int]:
    """Parse (pgmajfault, pswpin) from /proc/vmstat."""
    pgmaj = 0
    pswpin = 0
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            if parts[0] == "pgmajfault":
                pgmaj = int(parts[1])
            elif parts[0] == "pswpin":
                pswpin = int(parts[1])
    return pgmaj, pswpin


def normalize_temp_c(raw_val: int) -> Optional[float]:
    """Convert Linux thermal_zone raw integer (millidegC or degC) to deg C, filtering sentinels."""
    c = (raw_val / 1000.0) if abs(raw_val) >= 1000 else float(raw_val)
    if c < -20.0 or c > 140.0:
        return None
    return c


def classify_thermal_zone(zone_type: str) -> Optional[str]:
    """Map Android thermal zone type string into {battery, skin, cpu, nsp}."""
    z = zone_type.strip().lower()
    if not z:
        return None
    if "batt" in z or "chg" in z:
        return "battery"
    if any(k in z for k in ("nsp", "npu", "cdsp", "hexagon", "hvx", "hmx", "dsp")):
        return "nsp"
    if any(k in z for k in ("cpu", "oryon", "gold", "prime", "silver", "apc")):
        return "cpu"
    if any(k in z for k in ("skin", "quiet", "xo-therm", "xo_therm", "shell", "sys-therm", "sys_therm", "board")):
        return "skin"
    return None


def parse_policy_line(line: str) -> Optional[PolicyFreqInfo]:
    """Parse sampler line `POLICY <name> <cur_khz> <max_khz> <n_cpus>`."""
    parts = line.split()
    if len(parts) < 3 or parts[0] != "POLICY":
        return None
    try:
        name = parts[1]
        cur_khz = int(parts[2])
        max_khz = int(parts[3]) if len(parts) >= 4 else 0
        n_cpus = int(parts[4]) if len(parts) >= 5 else 1
        if cur_khz <= 0:
            return None
        return PolicyFreqInfo(policy=name, cur_khz=cur_khz, max_khz=max(0, max_khz), n_cpus=max(1, n_cpus))
    except ValueError:
        return None


def parse_telemetry_stream(text: str) -> list[TelemetryTick]:
    """Parse structured `===TICK ...===` records emitted by the remote Android shell sampler."""
    ticks: list[TelemetryTick] = []
    cur: Optional[TelemetryTick] = None
    mem_lines: list[str] = []
    vm_lines: list[str] = []
    pid_lines: list[str] = []
    root_pid = 0

    def _flush() -> None:
        nonlocal cur, mem_lines, vm_lines, pid_lines, root_pid
        if cur is None:
            return
        if mem_lines:
            cur.mem_avail_kb, cur.swap_free_kb = parse_proc_meminfo("\n".join(mem_lines))
        if vm_lines:
            cur.pgmajfault, cur.pswpin = parse_proc_vmstat("\n".join(vm_lines))
        if pid_lines and root_pid > 0:
            cur.target_jiffies = compute_target_tree_jiffies(pid_lines, root_pid)
        ticks.append(cur)
        cur = None
        mem_lines = []
        vm_lines = []
        pid_lines = []
        root_pid = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("===TICK "):
            _flush()
            cur = TelemetryTick()
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                cur.ts_ms = int(parts[1])
            if len(parts) >= 3 and parts[2].isdigit():
                root_pid = int(parts[2])
            continue
        if line == "===ENDTICK===":
            _flush()
            continue
        if cur is None:
            continue

        if line.startswith("SCREEN "):
            w = parse_dumpsys_wakefulness(line[7:])
            if w != "Unknown":
                cur.screen_state = w
            else:
                tok = line[7:].strip()
                if tok:
                    cur.screen_state = tok
        elif line.startswith("GPU "):
            cur.gpu_busy, cur.gpu_total = parse_gpubusy(line[4:])
        elif line.startswith("STAT cpu "):
            st = parse_proc_stat(line[5:])
            cur.cpu_total_jiffies = st.total
            cur.cpu_busy_jiffies = st.busy
        elif line.startswith("POLICY "):
            pi = parse_policy_line(line)
            if pi is not None:
                cur.policies.append(pi)
        elif line.startswith("THERM "):
            # THERM <type> <raw_int>
            parts = line.split(None, 2)
            if len(parts) == 3:
                try:
                    tc = normalize_temp_c(int(parts[2]))
                except ValueError:
                    tc = None
                if tc is not None:
                    cur.temps_c[parts[1]] = tc
        elif line.startswith("MEM "):
            mem_lines.append(line[4:])
        elif line.startswith("VM "):
            vm_lines.append(line[3:])
        elif line.startswith("PSTAT "):
            pid_lines.append(line[6:])
        elif line.startswith("TARGET_JIFFIES "):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                cur.target_jiffies = int(parts[1])

    _flush()
    return ticks


# ============================================================================
# 3. Telemetry Aggregation, Contention Classification & Normalization
# ============================================================================

def _cluster_freq_stats(vals_ghz: list[float]) -> ClusterFreqSummary:
    if not vals_ghz:
        return ClusterFreqSummary()
    return ClusterFreqSummary(
        mean_ghz=sum(vals_ghz) / len(vals_ghz),
        min_ghz=min(vals_ghz),
        max_ghz=max(vals_ghz),
    )


def _group_temps(temps_c: dict[str, float]) -> dict[str, float]:
    """Aggregate raw zone temps into {battery, skin, cpu, nsp} using max per group."""
    grouped: dict[str, list[float]] = {}
    for zname, val in temps_c.items():
        grp = classify_thermal_zone(zname)
        if grp is not None:
            grouped.setdefault(grp, []).append(val)
    return {g: max(vs) for g, vs in grouped.items()}


def summarize_telemetry(
    pre_tick: Optional[TelemetryTick],
    during_ticks: list[TelemetryTick],
    post_tick: Optional[TelemetryTick],
) -> RunTelemetrySummary:
    """Aggregate before/during/after ticks into a single RunTelemetrySummary."""
    all_ticks: list[TelemetryTick] = []
    if pre_tick is not None:
        all_ticks.append(pre_tick)
    all_ticks.extend(during_ticks)
    if post_tick is not None:
        all_ticks.append(post_tick)

    summary = RunTelemetrySummary(n_ticks=len(during_ticks))
    if not all_ticks:
        return summary

    # 1. Screen state: if ANY snapshot reports Awake, classify as Awake.
    states = [t.screen_state for t in all_ticks if t.screen_state and t.screen_state != "Unknown"]
    if any(s.lower() == "awake" for s in states):
        summary.screen_state = "Awake"
    elif states:
        summary.screen_state = states[-1]
    else:
        summary.screen_state = "Unknown"

    # 2. Adreno GPU busy% across during-run (and post) ticks.
    # KGSL gpubusy resets on read: each tick gives (busy, total) since last read.
    gpu_ticks = during_ticks + ([post_tick] if post_tick is not None else [])
    gpu_busy_sum = 0
    gpu_total_sum = 0
    gpu_peak = 0.0
    for tk in gpu_ticks:
        if tk.gpu_total > 0 and tk.gpu_busy >= 0:
            b = min(tk.gpu_busy, tk.gpu_total)
            pct = 100.0 * b / tk.gpu_total
            gpu_busy_sum += b
            gpu_total_sum += tk.gpu_total
            if pct > gpu_peak:
                gpu_peak = pct
    summary.adreno_gpu_pct = (100.0 * gpu_busy_sum / gpu_total_sum) if gpu_total_sum > 0 else 0.0
    summary.adreno_gpu_peak_pct = gpu_peak

    # 3. CPU steal (`other_cpu_pct`): /proc/stat busy delta minus target process tree jiffies delta.
    first_cpu = all_ticks[0]
    last_cpu = all_ticks[-1]
    d_total = max(0, last_cpu.cpu_total_jiffies - first_cpu.cpu_total_jiffies)
    d_busy = max(0, last_cpu.cpu_busy_jiffies - first_cpu.cpu_busy_jiffies)

    # Target jiffies:
    # - If pre_tick already had target_jiffies > 0 (existing process), use delta from pre_tick.
    # - If pre_tick had target_jiffies == 0 (freshly launched benchmark), total consumed is max(samples).
    tgt_samples = [t.target_jiffies for t in all_ticks if t.target_jiffies > 0]
    if all_ticks[0].target_jiffies > 0 and tgt_samples:
        d_target = max(0, max(tgt_samples) - all_ticks[0].target_jiffies)
    elif tgt_samples:
        d_target = max(tgt_samples)
    else:
        d_target = 0

    d_target = min(d_target, d_busy)
    d_other = max(0, d_busy - d_target)
    if d_total > 0:
        summary.total_cpu_pct = 100.0 * d_busy / d_total
        summary.target_cpu_pct = 100.0 * d_target / d_total
        summary.other_cpu_pct = 100.0 * d_other / d_total

    # 4. Per-cluster CPU frequency (prime vs perf) & core-weighted mean cpu_ghz.
    freq_ticks = during_ticks if during_ticks else all_ticks
    prime_vals: list[float] = []
    perf_vals: list[float] = []
    weighted_vals: list[float] = []

    for tk in freq_ticks:
        if not tk.policies:
            continue
        # Determine prime policy dynamically via highest cpuinfo_max_freq (or highest policy idx)
        max_khz_vals = [p.max_khz for p in tk.policies if p.max_khz > 0]
        prime_max = max(max_khz_vals) if max_khz_vals else 0
        distinct_max = len(set(max_khz_vals))

        w_num = 0.0
        w_den = 0.0
        for idx, p in enumerate(tk.policies):
            ghz = p.cur_khz / 1_000_000.0
            w_num += ghz * p.n_cpus
            w_den += p.n_cpus
            if distinct_max >= 2:
                is_prime = (p.max_khz == prime_max)
            elif len(tk.policies) >= 2:
                # Fallback on SM8850 (policy0=perf, policy6=prime): highest numbered policy is prime
                is_prime = (idx == len(tk.policies) - 1)
            else:
                is_prime = False
            if is_prime:
                prime_vals.append(ghz)
            else:
                perf_vals.append(ghz)
        if w_den > 0.0:
            weighted_vals.append(w_num / w_den)

    summary.prime_ghz = _cluster_freq_stats(prime_vals)
    summary.perf_ghz = _cluster_freq_stats(perf_vals)
    summary.cpu_ghz = (sum(weighted_vals) / len(weighted_vals)) if weighted_vals else 0.0

    # 5. Thermal zones (start, end, max, delta_t_c across battery/skin/cpu/nsp).
    t_first_grp = _group_temps(all_ticks[0].temps_c)
    t_last_grp = _group_temps(all_ticks[-1].temps_c)
    all_groups = sorted(set(t_first_grp) | set(t_last_grp))
    z_delta: dict[str, float] = {}
    for g in all_groups:
        if g in t_first_grp and g in t_last_grp:
            z_delta[g] = round(t_last_grp[g] - t_first_grp[g], 3)

    # Pick primary headline temperature zone: prefer cpu -> nsp -> skin -> battery -> max raw zone
    def _pick_primary(tk: TelemetryTick) -> Optional[float]:
        grp = _group_temps(tk.temps_c)
        for key in ("cpu", "nsp", "skin", "battery"):
            if key in grp:
                return grp[key]
        if tk.temps_c:
            return max(tk.temps_c.values())
        return None

    prim_series = [v for v in (_pick_primary(tk) for tk in all_ticks) if v is not None]
    if prim_series:
        summary.thermal = ThermalSummary(
            start_c=prim_series[0],
            end_c=prim_series[-1],
            max_c=max(prim_series),
            delta_t_c=prim_series[-1] - prim_series[0],
            zones_start_c=t_first_grp,
            zones_end_c=t_last_grp,
            zones_delta_c=z_delta,
        )

    # 6. Memory availability, swap growth, major page faults & swap-ins.
    mem_vals = [tk.mem_avail_kb / 1024.0 for tk in all_ticks if tk.mem_avail_kb > 0]
    if mem_vals:
        summary.mem_avail_start_mb = mem_vals[0]
        summary.mem_avail_end_mb = mem_vals[-1]
        summary.mem_avail_mb = min(mem_vals)  # conservative floor catches mid-run memory dips

    swap_vals = [tk.swap_free_kb for tk in all_ticks if tk.swap_free_kb >= 0]
    if len(swap_vals) >= 2 and (all_ticks[0].swap_free_kb > 0 or all_ticks[-1].swap_free_kb > 0):
        # Positive swap_delta_mb = SwapFree dropped => more swap consumed during the run
        summary.swap_delta_mb = (all_ticks[0].swap_free_kb - all_ticks[-1].swap_free_kb) / 1024.0

    summary.pgmajfault_delta = max(0, all_ticks[-1].pgmajfault - all_ticks[0].pgmajfault)
    summary.pswpin_delta = max(0, all_ticks[-1].pswpin - all_ticks[0].pswpin)
    return summary


def classify_contention(
    telemetry: RunTelemetrySummary,
    thresholds: ContentionThresholds,
    exit_code: int = 0,
) -> tuple[str, list[str]]:
    """Classify run as IDLE, CONTENDED, or FAILED with explicit human-readable reasons."""
    reasons: list[str] = []
    if exit_code != 0:
        reasons.append(f"exit_code={exit_code}")

    if thresholds.flag_screen_awake and telemetry.screen_state.lower() == "awake":
        reasons.append("screen_state=Awake")
    if telemetry.adreno_gpu_pct > thresholds.max_gpu_pct:
        reasons.append(f"adreno_gpu_pct={telemetry.adreno_gpu_pct:.1f}%>{thresholds.max_gpu_pct:.1f}%")
    if telemetry.other_cpu_pct > thresholds.max_other_cpu_pct:
        reasons.append(f"other_cpu_pct={telemetry.other_cpu_pct:.1f}%>{thresholds.max_other_cpu_pct:.1f}%")
    if telemetry.pgmajfault_delta > thresholds.max_pgmajfault_delta:
        reasons.append(f"pgmajfault_delta={telemetry.pgmajfault_delta}>{thresholds.max_pgmajfault_delta}")
    if (
        thresholds.min_mem_avail_mb > 0.0
        and telemetry.mem_avail_mb > 0.0
        and telemetry.mem_avail_mb < thresholds.min_mem_avail_mb
    ):
        reasons.append(f"mem_avail_mb={telemetry.mem_avail_mb:.0f}<{thresholds.min_mem_avail_mb:.0f}")

    if exit_code != 0:
        return "FAILED", reasons
    if reasons:
        return "CONTENDED", reasons
    return "IDLE", []


def normalize_metric(raw_value: float, metric_kind: str, cpu_ghz: float) -> float:
    """Compute frequency-normalized metric: tok/s/GHz for `tps`, ms*GHz for `ms`."""
    if cpu_ghz <= 0.0 or not math.isfinite(raw_value):
        return 0.0
    if metric_kind == "tps":
        return raw_value / cpu_ghz
    return raw_value * cpu_ghz


# ============================================================================
# 4. Metric Extraction & Robust Distribution Statistics
# ============================================================================

def extract_metric(
    stdout_text: str,
    wall_ms: float,
    metric_field: str = "auto",
    metric_regex: Optional[str] = None,
    metric_kind: Optional[str] = None,
) -> tuple[float, str]:
    """Extract primary benchmark value and kind ('tps' or 'ms') from command output."""
    if metric_regex:
        m = re.search(metric_regex, stdout_text, re.MULTILINE)
        if not m:
            raise ValueError(f"--metric-regex did not match command output: {metric_regex!r}")
        val = float(m.group(1) if m.lastindex else m.group(0))
        return val, (metric_kind or "tps")

    if metric_field == "wall_ms":
        return wall_ms, (metric_kind or "ms")

    patterns: list[tuple[str, str, str]] = [
        ("zero_miss", r"(?:zero-miss:|\"zero_miss_tok_s\"\s*:)\s*([0-9]+(?:\.[0-9]+)?)", "tps"),
        ("write",     r"(?:\bwrite:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s|\"write_tok_s\"\s*:\s*([0-9]+(?:\.[0-9]+)?))", "tps"),
        ("read",      r"(?:\bread:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s|\"read_tok_s\"\s*:\s*([0-9]+(?:\.[0-9]+)?))", "tps"),
        ("vision_ms", r"vision:.*?\b([0-9]+(?:\.[0-9]+)?)\s*ms\b", "ms"),
    ]
    def _last_num(pat: str) -> Optional[float]:
        matches = re.findall(pat, stdout_text)
        if not matches:
            return None
        last = matches[-1]
        if isinstance(last, tuple):
            vals = [x for x in last if x]
            return float(vals[-1]) if vals else None
        return float(last)

    if metric_field != "auto":
        for name, pat, kind in patterns:
            if name == metric_field:
                val = _last_num(pat)
                if val is None:
                    raise ValueError(f"Metric field '{metric_field}' not found in output")
                return val, (metric_kind or kind)
        raise ValueError(f"Unknown --metric-field: {metric_field}")

    for _name, pat, kind in patterns:
        val = _last_num(pat)
        if val is not None:
            return val, (metric_kind or kind)

    return wall_ms, (metric_kind or "ms")


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile in [0.0, 100.0] on non-empty sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize_group(samples: list[BenchSample], metric_kind: str) -> dict[str, Any]:
    """Compute median, IQR, best/p10/p90 for raw & normalized values."""
    if not samples:
        return {
            "count": 0,
            "raw_median": None,
            "raw_iqr": None,
            "raw_p10": None,
            "raw_p90": None,
            "raw_best": None,
            "norm_median": None,
            "norm_iqr": None,
            "norm_best": None,
            "mean_cpu_ghz": None,
            "mean_delta_t_c": None,
        }
    raws = sorted(s.raw_value for s in samples)
    norms = sorted(s.norm_value for s in samples if s.norm_value > 0.0)
    ghzs = [s.telemetry.cpu_ghz for s in samples if s.telemetry.cpu_ghz > 0.0]
    dts = [s.telemetry.thermal.delta_t_c for s in samples]

    raw_q25 = percentile(raws, 25.0)
    raw_q75 = percentile(raws, 75.0)
    norm_q25 = percentile(norms, 25.0) if norms else 0.0
    norm_q75 = percentile(norms, 75.0) if norms else 0.0

    best_raw = max(raws) if metric_kind == "tps" else min(raws)
    best_norm = (max(norms) if metric_kind == "tps" else min(norms)) if norms else None

    return {
        "count": len(samples),
        "raw_median": round(statistics.median(raws), 4),
        "raw_iqr": round(raw_q75 - raw_q25, 4),
        "raw_p10": round(percentile(raws, 10.0), 4),
        "raw_p90": round(percentile(raws, 90.0), 4),
        "raw_best": round(best_raw, 4),
        "norm_median": round(statistics.median(norms), 4) if norms else None,
        "norm_iqr": round(norm_q75 - norm_q25, 4) if norms else None,
        "norm_best": round(best_norm, 4) if best_norm is not None else None,
        "mean_cpu_ghz": round(sum(ghzs) / len(ghzs), 4) if ghzs else None,
        "mean_delta_t_c": round(sum(dts) / len(dts), 3) if dts else None,
    }


def analyze_samples(
    samples: list[BenchSample],
    mode: str,
    metric_kind: str,
    thresholds: ContentionThresholds,
) -> dict[str, Any]:
    """Build complete report dictionary separating IDLE vs CONTENDED and ABBA paired deltas."""
    arms = sorted({s.arm for s in samples})
    by_arm: dict[str, Any] = {}
    for arm in arms:
        arm_all = [s for s in samples if s.arm == arm and s.status != "FAILED"]
        arm_idle = [s for s in arm_all if s.status == "IDLE"]
        arm_cont = [s for s in arm_all if s.status == "CONTENDED"]
        by_arm[arm] = {
            "n_total": len(arm_all),
            "n_idle": len(arm_idle),
            "n_contended": len(arm_cont),
            "idle": summarize_group(arm_idle, metric_kind),
            "contended": summarize_group(arm_cont, metric_kind),
            "all": summarize_group(arm_all, metric_kind),
        }

    abba_summary: Optional[dict[str, Any]] = None
    if mode == "abba":
        pair_ids = sorted({s.pair_idx for s in samples})
        pairs_out: list[dict[str, Any]] = []
        idle_raw_pcts: list[float] = []
        idle_norm_pcts: list[float] = []
        all_raw_pcts: list[float] = []
        all_norm_pcts: list[float] = []

        for pid in pair_ids:
            sa = next((s for s in samples if s.pair_idx == pid and s.arm == "A"), None)
            sb = next((s for s in samples if s.pair_idx == pid and s.arm == "B"), None)
            if sa is None or sb is None or sa.status == "FAILED" or sb.status == "FAILED":
                continue
            pair_clean = (sa.status == "IDLE" and sb.status == "IDLE")
            # Positive pct = B better than A (higher tps or lower ms)
            if metric_kind == "tps":
                raw_pct = ((sb.raw_value - sa.raw_value) / sa.raw_value * 100.0) if sa.raw_value > 0 else 0.0
                norm_pct = ((sb.norm_value - sa.norm_value) / sa.norm_value * 100.0) if sa.norm_value > 0 else 0.0
            else:
                raw_pct = ((sa.raw_value - sb.raw_value) / sa.raw_value * 100.0) if sa.raw_value > 0 else 0.0
                norm_pct = ((sa.norm_value - sb.norm_value) / sa.norm_value * 100.0) if sa.norm_value > 0 else 0.0

            all_raw_pcts.append(raw_pct)
            all_norm_pcts.append(norm_pct)
            if pair_clean:
                idle_raw_pcts.append(raw_pct)
                idle_norm_pcts.append(norm_pct)

            pairs_out.append({
                "pair_idx": pid,
                "status": "IDLE" if pair_clean else "CONTENDED",
                "a_raw": round(sa.raw_value, 4),
                "b_raw": round(sb.raw_value, 4),
                "raw_b_vs_a_gain_pct": round(raw_pct, 3),
                "a_norm": round(sa.norm_value, 4),
                "b_norm": round(sb.norm_value, 4),
                "norm_b_vs_a_gain_pct": round(norm_pct, 3),
                "a_reasons": sa.reasons,
                "b_reasons": sb.reasons,
            })

        abba_summary = {
            "n_pairs_total": len(pairs_out),
            "n_pairs_idle": len(idle_raw_pcts),
            "idle_raw_median_gain_pct": round(statistics.median(idle_raw_pcts), 3) if idle_raw_pcts else None,
            "idle_norm_median_gain_pct": round(statistics.median(idle_norm_pcts), 3) if idle_norm_pcts else None,
            "all_raw_median_gain_pct": round(statistics.median(all_raw_pcts), 3) if all_raw_pcts else None,
            "all_norm_median_gain_pct": round(statistics.median(all_norm_pcts), 3) if all_norm_pcts else None,
            "pairs": pairs_out,
        }

    return {
        "mode": mode,
        "metric_kind": metric_kind,
        "norm_unit": "tok/s/GHz" if metric_kind == "tps" else "ms*GHz",
        "thresholds": dataclasses.asdict(thresholds),
        "n_runs": len(samples),
        "n_idle": sum(1 for s in samples if s.status == "IDLE"),
        "n_contended": sum(1 for s in samples if s.status == "CONTENDED"),
        "n_failed": sum(1 for s in samples if s.status == "FAILED"),
        "by_arm": by_arm,
        "abba": abba_summary,
        "samples": [dataclasses.asdict(s) for s in samples],
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render clean Markdown summary separating IDLE vs CONTENDED & A-B-B-A deltas."""
    kind = report["metric_kind"]
    raw_u = "tok/s" if kind == "tps" else "ms"
    norm_u = report["norm_unit"]
    lines: list[str] = []

    lines.append(f"## Benchmark Normalization Report (`mode={report['mode']}`, `metric={raw_u}`, `norm={norm_u}`)")
    lines.append("")
    lines.append(
        f"- **Samples:** `{report['n_runs']}` total (`{report['n_idle']}` `IDLE`, "
        f"`{report['n_contended']}` `CONTENDED`, `{report['n_failed']}` `FAILED`)"
    )
    th = report["thresholds"]
    lines.append(
        f"- **Contention Rules:** `screen=Awake`, `GPU>{th['max_gpu_pct']:.1f}%`, "
        f"`otherCPU>{th['max_other_cpu_pct']:.1f}%`, `pgmajfault>{th['max_pgmajfault_delta']}`, "
        f"`MemAvail<{th['min_mem_avail_mb']:.0f} MiB`"
    )
    lines.append("")

    # Per-arm summary table
    lines.append("### Arm Summary (`IDLE`-only vs `ALL`)")
    lines.append("")
    lines.append(
        f"| Arm | Slice | N | Raw Med ({raw_u}) | Raw IQR | Best ({raw_u}) | "
        f"Norm Med ({norm_u}) | Norm IQR | Mean GHz | Mean ΔT (°C) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm, info in report["by_arm"].items():
        for sl_name in ("idle", "contended", "all"):
            g = info[sl_name]
            if g["count"] == 0 and sl_name == "contended":
                continue
            def _f(v: Any, fmt: str = "{:.2f}") -> str:
                return "-" if v is None else fmt.format(v)
            lines.append(
                f"| `{arm}` | `{sl_name.upper()}` | {g['count']} | {_f(g['raw_median'])} | "
                f"{_f(g['raw_iqr'])} | {_f(g['raw_best'])} | {_f(g['norm_median'])} | "
                f"{_f(g['norm_iqr'])} | {_f(g['mean_cpu_ghz'], '{:.3f}')} | {_f(g['mean_delta_t_c'], '{:+.2f}')} |"
            )
    lines.append("")

    # A-B-B-A paired comparison
    if report.get("abba"):
        ab = report["abba"]
        lines.append("### Interleaved A-B-B-A Paired Delta (`B` vs `A`, positive = `B` faster)")
        lines.append("")
        def _fp(v: Any) -> str:
            return "N/A" if v is None else f"{v:+.2f}%"
        lines.append(
            f"- **Clean `IDLE` pairs (`{ab['n_pairs_idle']}/{ab['n_pairs_total']}`):** "
            f"raw median **`{_fp(ab['idle_raw_median_gain_pct'])}`**, "
            f"freq-normalized median **`{_fp(ab['idle_norm_median_gain_pct'])}`**"
        )
        lines.append(
            f"- **All pairs (`{ab['n_pairs_total']}`):** "
            f"raw median `{_fp(ab['all_raw_median_gain_pct'])}`, "
            f"freq-normalized median `{_fp(ab['all_norm_median_gain_pct'])}`"
        )
        lines.append("")

    # Per-run table
    lines.append("### Per-Run Telemetry")
    lines.append("")
    lines.append(
        f"| Run | Arm | Pair | Status | Raw ({raw_u}) | Norm ({norm_u}) | "
        f"CPU GHz (Perf/Prime) | ΔT (°C) | GPU% | OtherCPU% | MajFlt | MemAvail (MiB) | Screen | Reasons |"
    )
    lines.append("|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|")
    for s in report["samples"]:
        t = s["telemetry"]
        th_t = t["thermal"]
        perf_g = t["perf_ghz"]["mean_ghz"]
        prime_g = t["prime_ghz"]["mean_ghz"]
        reasons = ", ".join(s["reasons"]) if s["reasons"] else "-"
        lines.append(
            f"| {s['run_idx']} | `{s['arm']}` | {s['pair_idx']} | `{s['status']}` | "
            f"{s['raw_value']:.2f} | {s['norm_value']:.2f} | "
            f"{t['cpu_ghz']:.2f} ({perf_g:.2f}/{prime_g:.2f}) | {th_t['delta_t_c']:+.2f} | "
            f"{t['adreno_gpu_pct']:.1f} | {t['other_cpu_pct']:.1f} | {t['pgmajfault_delta']} | "
            f"{t['mem_avail_mb']:.0f} | `{t['screen_state']}` | {reasons} |"
        )
    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 5. Android 16 Remote Shell Telemetry Runner (Unrooted ADB Shell)
# ============================================================================

# Single self-contained POSIX sh snippet: emits one structured telemetry tick
_SHELL_SAMPLE_FN = r"""
emit_tick() {
  _tpid="${1:-0}"
  _chk_scr="${2:-0}"
  _now_ms=$(( $(date +%s 2>/dev/null || echo 0) * 1000 ))
  echo "===TICK ${_now_ms} ${_tpid}==="
  if [ "${_chk_scr}" = "1" ]; then
    _scr=$(dumpsys power 2>/dev/null | grep -m1 'mWakefulness=' || true)
    echo "SCREEN ${_scr}"
  fi
  if [ -r /sys/class/kgsl/kgsl-3d0/gpubusy ]; then
    echo "GPU $(cat /sys/class/kgsl/kgsl-3d0/gpubusy 2>/dev/null)"
  fi
  _cpu=$(head -n1 /proc/stat 2>/dev/null || true)
  echo "STAT ${_cpu}"
  for _p in /sys/devices/system/cpu/cpufreq/policy*; do
    [ -r "${_p}/scaling_cur_freq" ] || continue
    _pname=${_p##*/}
    _cur=$(cat "${_p}/scaling_cur_freq" 2>/dev/null || echo 0)
    _max=$(cat "${_p}/cpuinfo_max_freq" 2>/dev/null || echo 0)
    _nc=$(wc -w < "${_p}/related_cpus" 2>/dev/null || echo 1)
    echo "POLICY ${_pname} ${_cur} ${_max} ${_nc}"
  done
  if [ "${_scr_chk}" = "1" ]; then
    for _z in /sys/class/thermal/thermal_zone*; do
      [ -r "${_z}/temp" ] || continue
      _zt=$(cat "${_z}/type" 2>/dev/null || echo unknown)
      _zv=$(cat "${_z}/temp" 2>/dev/null || echo 0)
      echo "THERM ${_zt} ${_zv}"
    done
  fi
  grep -E '^(MemAvailable|SwapFree):' /proc/meminfo 2>/dev/null | while IFS= read -r _ml; do echo "MEM ${_ml}"; done
  grep -E '^(pgmajfault|pswpin) ' /proc/vmstat 2>/dev/null | while IFS= read -r _vl; do echo "VM ${_vl}"; done
  if [ "${_tpid}" -gt 0 ] 2>/dev/null && [ -r "/proc/${_tpid}/stat" ]; then
    _sl=$(cat "/proc/${_tpid}/stat" 2>/dev/null || true)
    [ -n "${_sl}" ] && echo "PSTAT ${_sl}"
  fi
  echo "===ENDTICK==="
}
"""


def find_adb(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for name in ("adb", "adb.exe"):
        found = shutil.which(name)
        if found:
            return found
    return "adb"


def run_adb_shell(adb: str, serial: Optional[str], script: str, timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
    import os
    import tempfile
    base = [adb] + (["-s", serial] if serial else [])
    lf_script = script.replace("\r\n", "\n")
    if not lf_script.endswith("\n"):
        lf_script += "\n"
    remote_sh = f"/data/local/tmp/_q4bn_s_{os.getpid()}_{int(time.time() * 1000) & 0xFFFFF}.sh"
    fd, local_sh = tempfile.mkstemp(prefix="q4bn_", suffix=".sh")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(lf_script.encode("utf-8"))
        subprocess.run(base + ["push", local_sh, remote_sh], text=True, capture_output=True, timeout=30.0, check=True)
        return subprocess.run(
            base + ["shell", f"sh {remote_sh}; _erc=$?; rm -f {remote_sh}; exit $_erc"],
            text=True, capture_output=True, timeout=timeout, check=False,
        )
    finally:
        try:
            os.unlink(local_sh)
        except OSError:
            pass


def probe_remote_snapshot(adb: str, serial: Optional[str]) -> TelemetryTick:
    cp = run_adb_shell(adb, serial, _SHELL_SAMPLE_FN + "\nemit_tick 0 1\n", timeout=30.0)
    ticks = parse_telemetry_stream(cp.stdout)
    return ticks[0] if ticks else TelemetryTick()


def wait_for_mem_guard(
    adb: str,
    serial: Optional[str],
    min_mem_avail_mb: float,
    wait_sec: float,
    poll_sec: float = 2.0,
) -> TelemetryTick:
    """Pre-run MemAvailable safety guard to avoid triggering Android lmkd on user apps."""
    snap = probe_remote_snapshot(adb, serial)
    if min_mem_avail_mb <= 0.0 or snap.mem_avail_kb <= 0:
        return snap
    avail_mb = snap.mem_avail_kb / 1024.0
    if avail_mb >= min_mem_avail_mb:
        return snap

    print(
        f"[bench_norm] WARN: MemAvailable={avail_mb:.0f} MiB < --min-mem-avail-mb "
        f"{min_mem_avail_mb:.0f} MiB (risk of Android lmkd killing user apps!)",
        file=sys.stderr,
    )
    if wait_sec <= 0.0:
        return snap

    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        time.sleep(min(poll_sec, max(0.1, deadline - time.monotonic())))
        snap = probe_remote_snapshot(adb, serial)
        avail_mb = snap.mem_avail_kb / 1024.0
        if avail_mb >= min_mem_avail_mb:
            print(f"[bench_norm] MemAvailable recovered to {avail_mb:.0f} MiB; proceeding.", file=sys.stderr)
            return snap
        print(f"[bench_norm] Waiting for MemAvailable ({avail_mb:.0f} / {min_mem_avail_mb:.0f} MiB)...", file=sys.stderr)

    print(
        f"[bench_norm] WARN: MemAvailable still {avail_mb:.0f} MiB after {wait_sec:.0f}s; "
        f"run will be flagged CONTENDED.",
        file=sys.stderr,
    )
    return snap


def execute_remote_bench_run(
    adb: str,
    serial: Optional[str],
    cmd_str: str,
    run_idx: int,
    arm: str,
    pair_idx: int,
    thresholds: ContentionThresholds,
    sample_interval_s: float = 0.25,
    metric_field: str = "auto",
    metric_regex: Optional[str] = None,
    metric_kind: Optional[str] = None,
    wait_mem_sec: float = 0.0,
    strict_mem: bool = False,
) -> BenchSample:
    """Execute one benchmark command on Android with 250 ms remote telemetry sampling."""
    pre_guard = wait_for_mem_guard(adb, serial, thresholds.min_mem_avail_mb, wait_mem_sec)
    if (
        strict_mem
        and thresholds.min_mem_avail_mb > 0.0
        and pre_guard.mem_avail_kb > 0
        and (pre_guard.mem_avail_kb / 1024.0) < thresholds.min_mem_avail_mb
    ):
        raise RuntimeError(
            f"Aborted due to --strict-mem: MemAvailable={pre_guard.mem_avail_kb / 1024.0:.0f} MiB "
            f"< {thresholds.min_mem_avail_mb:.0f} MiB"
        )

    tag = f"q4bn_{int(time.time())}_{run_idx}"
    cmd_out = f"/data/local/tmp/{tag}.out"
    tel_out = f"/data/local/tmp/{tag}.tel"
    meta_out = f"/data/local/tmp/{tag}.meta"
    done_flag = f"/data/local/tmp/{tag}.done"
    # Runs pre-snapshot, isolated subshell capturing exact reaped target tree CPU jiffies,
    # 250 ms remote sampler loop while alive (checked via done sentinel to avoid Linux zombie kill -0 loop!),
    # and post-snapshot.
    inner_sh = (
        f"( {cmd_str} ) > {shlex.quote(cmd_out)} 2>&1; _R=$?; "
        f"echo \"CHILD_RC=$_R\" > {shlex.quote(meta_out)}; "
        f"echo \"CHILD_STAT $(cat /proc/$$/stat 2>/dev/null)\" >> {shlex.quote(meta_out)}; "
        f"touch {shlex.quote(done_flag)}; exit $_R"
    )
    remote_script = (
        _SHELL_SAMPLE_FN
        + f"""
_OUT={shlex.quote(cmd_out)}
_TEL={shlex.quote(tel_out)}
_META={shlex.quote(meta_out)}
_DONE={shlex.quote(done_flag)}
rm -f "$_OUT" "$_TEL" "$_META" "$_DONE"
emit_tick 0 1 > "$_TEL"
_T0=$(date +%s%N 2>/dev/null || echo 0)
sh -c {shlex.quote(inner_sh)} &
_TPID=$!
_N=0
while [ ! -f "$_DONE" ] && kill -0 "$_TPID" 2>/dev/null; do
  _SCR_CHK=0
  if [ $(( _N % 8 )) -eq 0 ]; then _SCR_CHK=1; fi
  emit_tick "$_TPID" "$_SCR_CHK" >> "$_TEL"
  _N=$(( _N + 1 ))
  sleep {sample_interval_s:.3f}
done
wait "$_TPID"
_RC=$?
_T1=$(date +%s%N 2>/dev/null || echo 0)
emit_tick 0 1 >> "$_TEL"
echo "===Q4BN_META rc=${{_RC}} t0=${{_T0}} t1=${{_T1}}==="
cat "$_META" 2>/dev/null || true
echo "===Q4BN_OUT_START==="
cat "$_OUT" 2>/dev/null || true
echo ""
echo "===Q4BN_OUT_END==="
echo "===Q4BN_TEL_START==="
cat "$_TEL" 2>/dev/null || true
echo "===Q4BN_TEL_END==="
rm -f "$_OUT" "$_TEL" "$_META" "$_DONE"
"""
    )

    t_host0 = time.monotonic()
    cp = run_adb_shell(adb, serial, remote_script, timeout=1200.0)
    host_wall_ms = (time.monotonic() - t_host0) * 1000.0

    stdout = cp.stdout
    rc_m = re.search(r"===Q4BN_META rc=(\d+) t0=(\d+) t1=(\d+)===", stdout)
    exit_code = int(rc_m.group(1)) if rc_m else (cp.returncode if cp.returncode != 0 else 1)
    if rc_m and int(rc_m.group(2)) > 0 and int(rc_m.group(3)) > int(rc_m.group(2)):
        wall_ms = (int(rc_m.group(3)) - int(rc_m.group(2))) / 1_000_000.0
    else:
        wall_ms = host_wall_ms

    out_m = re.search(r"===Q4BN_OUT_START===\n?(.*?)\n?===Q4BN_OUT_END===", stdout, re.DOTALL)
    cmd_stdout = out_m.group(1) if out_m else ""
    tel_m = re.search(r"===Q4BN_TEL_START===\n?(.*?)\n?===Q4BN_TEL_END===", stdout, re.DOTALL)
    tel_text = tel_m.group(1) if tel_m else ""

    ticks = parse_telemetry_stream(tel_text)
    # Fold exact reaped target process tree CPU jiffies (self + reaped children) into post_tick
    cs_m = re.search(r"^CHILD_STAT\s+(.+)$", stdout, re.MULTILINE)
    if cs_m and ticks:
        item = parse_proc_pid_stat_line(cs_m.group(1))
        if item is not None:
            exact_j = item[2] + item[3]
            if exact_j > ticks[-1].target_jiffies:
                ticks[-1].target_jiffies = exact_j
    pre_t = ticks[0] if len(ticks) >= 1 else pre_guard
    post_t = ticks[-1] if len(ticks) >= 2 else None
    mid_t = ticks[1:-1] if len(ticks) >= 3 else []

    summary = summarize_telemetry(pre_t, mid_t, post_t)
    status, reasons = classify_contention(summary, thresholds, exit_code=exit_code)

    try:
        raw_val, kind = extract_metric(
            cmd_stdout, wall_ms,
            metric_field=metric_field,
            metric_regex=metric_regex,
            metric_kind=metric_kind,
        )
    except ValueError as exc:
        raw_val = 0.0
        kind = metric_kind or "ms"
        status = "FAILED"
        reasons.append(f"metric_extract_err={exc}")

    norm_val = normalize_metric(raw_val, kind, summary.cpu_ghz)
    tail = "\n".join(cmd_stdout.strip().splitlines()[-4:])
    return BenchSample(
        run_idx=run_idx,
        arm=arm,
        pair_idx=pair_idx,
        cmd=cmd_str,
        exit_code=exit_code,
        wall_ms=round(wall_ms, 3),
        metric_kind=kind,
        raw_value=raw_val,
        norm_value=norm_val,
        status=status,
        reasons=reasons,
        telemetry=summary,
        stdout_tail=tail,
    )


# ============================================================================
# 6. Offline Re-Analysis Helper & CLI Entrypoint
# ============================================================================

def _sample_from_dict(d: dict[str, Any], thresholds: ContentionThresholds) -> BenchSample:
    td = d["telemetry"]
    summary = RunTelemetrySummary(
        screen_state=td["screen_state"],
        adreno_gpu_pct=float(td["adreno_gpu_pct"]),
        adreno_gpu_peak_pct=float(td.get("adreno_gpu_peak_pct", td["adreno_gpu_pct"])),
        other_cpu_pct=float(td["other_cpu_pct"]),
        target_cpu_pct=float(td.get("target_cpu_pct", 0.0)),
        total_cpu_pct=float(td.get("total_cpu_pct", 0.0)),
        cpu_ghz=float(td["cpu_ghz"]),
        prime_ghz=ClusterFreqSummary(**td["prime_ghz"]),
        perf_ghz=ClusterFreqSummary(**td["perf_ghz"]),
        thermal=ThermalSummary(**td["thermal"]),
        mem_avail_mb=float(td["mem_avail_mb"]),
        mem_avail_start_mb=float(td.get("mem_avail_start_mb", td["mem_avail_mb"])),
        mem_avail_end_mb=float(td.get("mem_avail_end_mb", td["mem_avail_mb"])),
        swap_delta_mb=float(td.get("swap_delta_mb", 0.0)),
        pgmajfault_delta=int(td["pgmajfault_delta"]),
        pswpin_delta=int(td.get("pswpin_delta", 0)),
        n_ticks=int(td.get("n_ticks", 0)),
    )
    exit_code = int(d.get("exit_code", 0))
    status, reasons = classify_contention(summary, thresholds, exit_code=exit_code)
    kind = d["metric_kind"]
    raw_val = float(d["raw_value"])
    norm_val = normalize_metric(raw_val, kind, summary.cpu_ghz)
    return BenchSample(
        run_idx=int(d["run_idx"]),
        arm=str(d["arm"]),
        pair_idx=int(d["pair_idx"]),
        cmd=str(d.get("cmd", "")),
        exit_code=exit_code,
        wall_ms=float(d.get("wall_ms", 0.0)),
        metric_kind=kind,
        raw_value=raw_val,
        norm_value=norm_val,
        status=status,
        reasons=reasons,
        telemetry=summary,
        stdout_tail=str(d.get("stdout_tail", "")),
    )


def build_abba_schedule(pairs: int) -> list[tuple[int, str]]:
    """Build interleaved A-B-B-A schedule: pairs=2 -> [(0,'A'),(0,'B'),(1,'B'),(1,'A')]."""
    sched: list[tuple[int, str]] = []
    for p in range(pairs):
        if p % 2 == 0:
            sched.append((p, "A"))
            sched.append((p, "B"))
        else:
            sched.append((p, "B"))
            sched.append((p, "A"))
    return sched


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Daily-driver contention-aware Android 16 SM8850 benchmark normalizer & A-B-B-A runner.",
    )
    ap.add_argument("--mode", choices=("single", "abba", "reanalyze"), default="single",
                    help="Execution mode: single arm, interleaved A-B-B-A, or offline JSON reanalyze")
    ap.add_argument("--cmd", default=None, help="Remote shell command for --mode single")
    ap.add_argument("--runs", type=int, default=3, help="Number of runs in --mode single (def: 3)")
    ap.add_argument("--cmd-a", default=None, help="Arm A remote shell command for --mode abba")
    ap.add_argument("--cmd-b", default=None, help="Arm B remote shell command for --mode abba")
    ap.add_argument("--pairs", type=int, default=2,
                    help="Matched pairs in --mode abba (pairs=2 -> A,B,B,A; def: 2)")
    ap.add_argument("--analyze-json", default=None,
                    help="Existing JSON report to re-classify/re-normalize offline (--mode reanalyze)")
    ap.add_argument("--adb", default=None, help="Path to adb / adb.exe binary")
    ap.add_argument("--serial", default=None, help="Optional ADB device serial")
    ap.add_argument("--sample-ms", type=int, default=250,
                    help="Remote telemetry polling interval in ms (def: 250)")
    ap.add_argument("--cooldown-sec", type=float, default=1.0,
                    help="Pause between consecutive runs in seconds (def: 1.0)")
    ap.add_argument("--metric-field", choices=("auto", "write", "zero_miss", "read", "vision_ms", "wall_ms"),
                    default="auto", help="Built-in metric extractor (def: auto)")
    ap.add_argument("--metric-regex", default=None,
                    help="Custom regex (group 1 or full match) to extract numeric metric")
    ap.add_argument("--metric-kind", choices=("tps", "ms"), default=None,
                    help="Override metric direction: tps (higher better) or ms (lower better)")
    ap.add_argument("--min-mem-avail-mb", type=float, default=4096.0,
                    help="MemAvailable floor (MiB) before flagging CONTENDED / lmkd warning (def: 4096)")
    ap.add_argument("--wait-mem-sec", type=float, default=0.0,
                    help="Seconds to wait pre-run for MemAvailable recovery (def: 0 = warn only)")
    ap.add_argument("--strict-mem", action="store_true",
                    help="Abort instead of running if MemAvailable stays below --min-mem-avail-mb")
    ap.add_argument("--max-gpu-pct", type=float, default=15.0,
                    help="Adreno GPU busy%% threshold for CONTENDED (def: 15.0)")
    ap.add_argument("--max-other-cpu-pct", type=float, default=15.0,
                    help="Other-process CPU steal%% threshold for CONTENDED (def: 15.0)")
    ap.add_argument("--max-pgmajfault", type=int, default=256,
                    help="Major page fault delta threshold for CONTENDED (def: 256)")
    ap.add_argument("--allow-screen-awake", action="store_true",
                    help="Do not flag CONTENDED solely because screen_state == Awake")
    ap.add_argument("--json-out", default=None, help="Write structured JSON report to path")
    ap.add_argument("--md-out", default=None, help="Write Markdown report to path")
    args = ap.parse_args(argv)

    thresholds = ContentionThresholds(
        max_gpu_pct=args.max_gpu_pct,
        max_other_cpu_pct=args.max_other_cpu_pct,
        max_pgmajfault_delta=args.max_pgmajfault,
        min_mem_avail_mb=args.min_mem_avail_mb,
        flag_screen_awake=not args.allow_screen_awake,
    )

    if args.mode == "reanalyze" or args.analyze_json:
        if not args.analyze_json:
            print("[bench_norm] ERROR: --mode reanalyze requires --analyze-json <path>", file=sys.stderr)
            return 2
        src = json.loads(Path(args.analyze_json).read_text(encoding="utf-8"))
        samples = [_sample_from_dict(s, thresholds) for s in src.get("samples", [])]
        eff_mode = src.get("mode", "single")
        eff_kind = args.metric_kind or src.get("metric_kind") or (samples[0].metric_kind if samples else "tps")
        report = analyze_samples(samples, eff_mode, eff_kind, thresholds)
    else:
        adb = find_adb(args.adb)
        sample_interval_s = max(0.05, args.sample_ms / 1000.0)
        samples = []
        if args.mode == "single":
            if not args.cmd:
                print("[bench_norm] ERROR: --mode single requires --cmd", file=sys.stderr)
                return 2
            for i in range(max(1, args.runs)):
                if i > 0 and args.cooldown_sec > 0:
                    time.sleep(args.cooldown_sec)
                s = execute_remote_bench_run(
                    adb, args.serial, args.cmd, i, "SINGLE", i, thresholds,
                    sample_interval_s=sample_interval_s,
                    metric_field=args.metric_field,
                    metric_regex=args.metric_regex,
                    metric_kind=args.metric_kind,
                    wait_mem_sec=args.wait_mem_sec,
                    strict_mem=args.strict_mem,
                )
                samples.append(s)
        else:
            if not args.cmd_a or not args.cmd_b:
                print("[bench_norm] ERROR: --mode abba requires --cmd-a and --cmd-b", file=sys.stderr)
                return 2
            if args.pairs < 1:
                print("[bench_norm] ERROR: --pairs must be >= 1", file=sys.stderr)
                return 2
            sched = build_abba_schedule(args.pairs)
            for idx, (pair_idx, arm) in enumerate(sched):
                if idx > 0 and args.cooldown_sec > 0:
                    time.sleep(args.cooldown_sec)
                cmd_str = args.cmd_a if arm == "A" else args.cmd_b
                s = execute_remote_bench_run(
                    adb, args.serial, cmd_str, idx, arm, pair_idx, thresholds,
                    sample_interval_s=sample_interval_s,
                    metric_field=args.metric_field,
                    metric_regex=args.metric_regex,
                    metric_kind=args.metric_kind,
                    wait_mem_sec=args.wait_mem_sec,
                    strict_mem=args.strict_mem,
                )
                samples.append(s)

        eff_kind = args.metric_kind or (samples[0].metric_kind if samples else "tps")
        report = analyze_samples(samples, args.mode, eff_kind, thresholds)

    md = render_markdown(report)
    print(md)
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

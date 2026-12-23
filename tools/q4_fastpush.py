#!/usr/bin/env python3
"""
q4_fastpush.py - Dual-link USB + Wi-Fi parallel bonded raw-TCP turbo pusher for Android.

SPDX-License-Identifier: Apache-2.0

Uses only the Python 3.12 standard library. Fully compatible with the existing
on-device `q4-fastrecv` binary (no C rebuild required):
  - Auto Dual-Link Mode (default when both USB and Wi-Fi ADB transports for the
    same device are online): bonds parallel USB `adb forward` TCP streams
    (default 8 streams, 65% of bytes) with parallel direct Wi-Fi TCP streams
    (default 8 streams, 35% of bytes) into a single `q4-fastrecv` instance
    launched over the Wi-Fi ADB shell so USB unplug never kills the receiver.
  - Instant Automatic Wi-Fi Fallback:
      * If USB is absent at start -> pure multi-stream Wi-Fi TCP.
      * If a USB stream fails during connect() -> immediately reconnects the
        same port directly over Wi-Fi into the live receiver (0 wasted passes).
      * If USB disconnects mid-transfer -> lets all Wi-Fi streams finish their
        slices intact, then streams ONLY the failed 4 KiB-aligned USB byte
        ranges over Wi-Fi into a temporary patch file and splices them in-place
        (`dd conv=notrunc`), avoiding re-sending already-landed Wi-Fi slices
        despite `q4-fastrecv` opening its output with O_TRUNC.
  - Clean `adb forward --remove` teardown in `finally:` (no stale port forwards).
  - Local loopback `--selftest` requiring zero ADB devices.

Usage:
    python tools/q4_fastpush.py <local_file> <remote_path>
        [--dual | --usb-only | --wifi-only] [--usb-weight 0.65]
        [--streams N] [--usb-streams 8] [--wifi-streams 8]
        [--port 19100] [--adb <adb>] [--verify]
    python tools/q4_fastpush.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import os
import posixpath
import re
import secrets
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

SOCK_SNDBUF_BYTES = 8 * 1024 * 1024  # 8 MiB
CHUNK_BYTES = 1024 * 1024            # 1 MiB streaming slices
ALIGN_BYTES = 4096                   # 4 KiB UFS/page-aligned slice boundaries
DEFAULT_REMOTE_BIN = "/data/local/tmp/q4/q4-fastrecv"
DEFAULT_DUAL_USB_STREAMS = 8
DEFAULT_DUAL_WIFI_STREAMS = 8
DEFAULT_WIFI_STREAMS = 12
DEFAULT_USB_STREAMS = 8
DEFAULT_USB_WEIGHT = 0.65
FALLBACK_PORT_STRIDE = 64


@dataclass(frozen=True)
class AdbDeviceInfo:
    serial: str
    is_usb: bool
    product: str = ""
    model: str = ""
    device: str = ""


@dataclass(frozen=True)
class StreamTask:
    stream_idx: int
    link: str                  # "usb" or "wifi"
    host: str                  # primary host ("127.0.0.1" for usb forward, phone_ip for wifi)
    port: int
    offset: int
    length: int
    fallback_host: Optional[str] = None  # direct phone_ip for pre-connect fallback
    file_offset: Optional[int] = None    # local read offset if different from remote pwrite offset
    token_bytes: Optional[bytes] = None  # optional 16-byte auth token sent as b"Q4FA" + token_bytes


@dataclass
class StreamResult:
    task: StreamTask
    bytes_sent: int = 0
    succeeded: bool = False
    used_fallback: bool = False
    error: Optional[BaseException] = None


# ---------------------------------------------------------------------------
# ADB Helpers & Same-Device Dual-Transport Detection
# ---------------------------------------------------------------------------

def find_adb(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for name in ("adb", "adb.exe"):
        found = shutil.which(name)
        if found:
            return found
    return "adb"


def run_adb(
    adb: str,
    serial: Optional[str],
    args: list[str],
    check: bool = True,
    capture: bool = True,
    timeout: Optional[float] = 30.0,
) -> subprocess.CompletedProcess[str]:
    cmd = [adb]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
        timeout=timeout,
    )


def parse_adb_devices_l(stdout: str) -> tuple[list[AdbDeviceInfo], list[AdbDeviceInfo]]:
    """Parse `adb devices -l` into (usb_devices, wifi_devices) in online `device` state."""
    usb_devs: list[AdbDeviceInfo] = []
    wifi_devs: list[AdbDeviceInfo] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) < 2 or parts[1] != "device":
            continue
        serial = parts[0]
        extra = parts[2:]
        kv: dict[str, str] = {}
        for tok in extra:
            if ":" in tok:
                k, v = tok.split(":", 1)
                kv[k] = v
        is_usb = ("usb" in kv) or (
            ":" not in serial and "._tcp" not in serial and not serial.startswith("emulator-")
        )
        info = AdbDeviceInfo(
            serial=serial,
            is_usb=is_usb,
            product=kv.get("product", ""),
            model=kv.get("model", ""),
            device=kv.get("device", ""),
        )
        if is_usb:
            usb_devs.append(info)
        else:
            wifi_devs.append(info)
    return usb_devs, wifi_devs


def list_adb_devices(adb: str) -> tuple[list[AdbDeviceInfo], list[AdbDeviceInfo]]:
    cp = run_adb(adb, None, ["devices", "-l"], check=True, capture_output=True, timeout=15.0)
    return parse_adb_devices_l(cp.stdout)


def get_device_serialno(adb: str, serial: str) -> str:
    try:
        cp = run_adb(adb, serial, ["shell", "getprop", "ro.serialno"], check=False, timeout=8.0)
        val = cp.stdout.strip()
        if val:
            return val
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def match_dual_transports(
    usb_devs: list[AdbDeviceInfo],
    wifi_devs: list[AdbDeviceInfo],
    serialno_fn: Callable[[str], str],
    explicit_usb: Optional[str] = None,
    explicit_wifi: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Match a USB transport and Wi-Fi transport belonging to the SAME physical device."""
    if explicit_usb and explicit_wifi:
        return explicit_usb, explicit_wifi

    cand_usb = [d for d in usb_devs if (not explicit_usb or d.serial == explicit_usb)]
    cand_wifi = [d for d in wifi_devs if (not explicit_wifi or d.serial == explicit_wifi)]
    if not cand_usb or not cand_wifi:
        return (explicit_usb or (cand_usb[0].serial if cand_usb else None)), (
            explicit_wifi or (cand_wifi[0].serial if cand_wifi else None)
        )

    # 1. Preferred: exact hardware ro.serialno match
    usb_sn = {d.serial: serialno_fn(d.serial) for d in cand_usb}
    wifi_sn = {d.serial: serialno_fn(d.serial) for d in cand_wifi}
    for u in cand_usb:
        usn = usb_sn[u.serial] or u.serial
        for w in cand_wifi:
            wsn = wifi_sn[w.serial]
            if wsn and (wsn == usn or wsn == u.serial):
                return u.serial, w.serial

    # 2. Fallback: matching (product, model, device) when both transports have metadata
    for u in cand_usb:
        for w in cand_wifi:
            if u.model and w.model and u.model == w.model and (
                not u.product or not w.product or u.product == w.product
            ):
                return u.serial, w.serial

    # Do NOT bond two unrelated devices!
    return cand_usb[0].serial, None


def is_usable_ipv4(ip: str) -> bool:
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return False
    if any(n < 0 or n > 255 for n in nums):
        return False
    if nums[0] in (0, 127) or (nums[0] == 169 and nums[1] == 254):
        return False
    return True


def detect_phone_ip(adb: str, serial: Optional[str]) -> str:
    """Auto-detect phone Wi-Fi IPv4 via `ip route`, `ip addr`, `dumpsys wifi`, or serial."""
    try:
        cp = run_adb(adb, serial, ["shell", "ip", "route"], check=False, timeout=10.0)
        wlan_ip = None
        any_ip = None
        for line in cp.stdout.splitlines():
            m = re.search(r"\bsrc\s+(\d+\.\d+\.\d+\.\d+)\b", line)
            if not m:
                continue
            ip = m.group(1)
            if not is_usable_ipv4(ip):
                continue
            if re.search(r"\bdev\s+s?wlan\d+\b", line):
                wlan_ip = ip
                break
            if any_ip is None:
                any_ip = ip
        if wlan_ip:
            return wlan_ip
        if any_ip:
            return any_ip
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        cp = run_adb(adb, serial, ["shell", "ip", "-4", "addr", "show", "wlan0"], check=False, timeout=10.0)
        m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)/", cp.stdout)
        if m and is_usable_ipv4(m.group(1)):
            return m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        cp = run_adb(adb, serial, ["shell", "dumpsys", "wifi"], check=False, timeout=15.0)
        patterns = (
            r"mWifiInfo[^\n]*?\bIP:\s*/?(\d+\.\d+\.\d+\.\d+)",
            r"\bip_address=(\d+\.\d+\.\d+\.\d+)",
            r"LinkAddresses:\s*\[(\d+\.\d+\.\d+\.\d+)/",
        )
        for pat in patterns:
            for m in re.finditer(pat, cp.stdout):
                if is_usable_ipv4(m.group(1)):
                    return m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    if serial and ":" in serial:
        cand = serial.rsplit(":", 1)[0]
        if is_usable_ipv4(cand):
            return cand

    raise RuntimeError("Could not auto-detect phone Wi-Fi IPv4; pass --host <phone_ip>.")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        buf = bytearray(4 * 1024 * 1024)
        mv = memoryview(buf)
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(mv[:n])
    return h.hexdigest()


def remote_sha256(adb: str, serial: Optional[str], remote_path: str) -> str:
    q = shlex.quote(remote_path)
    cmd = f"(sha256sum {q} 2>/dev/null || toybox sha256sum {q})"
    cp = run_adb(adb, serial, ["shell", cmd], check=True, timeout=600.0)
    m = re.search(r"\b([0-9a-fA-F]{64})\b", cp.stdout)
    if not m:
        raise RuntimeError(f"Failed to parse remote sha256sum output: {cp.stdout!r}")
    return m.group(1).lower()


def remote_file_size(adb: str, serial: Optional[str], remote_path: str) -> Optional[int]:
    q = shlex.quote(remote_path)
    cmd = f"(stat -c %s {q} 2>/dev/null || wc -c < {q} 2>/dev/null)"
    try:
        cp = run_adb(adb, serial, ["shell", cmd], check=False, timeout=15.0)
        m = re.search(r"(\d+)", cp.stdout.strip())
        return int(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


def ensure_remote_receiver(adb: str, serial: Optional[str], remote_bin: str) -> None:
    q_bin = shlex.quote(remote_bin)
    cp = run_adb(adb, serial, ["shell", f"[ -x {q_bin} ] && echo OK || echo MISSING"], check=True, timeout=15.0)
    if "OK" in cp.stdout:
        return
    repo_root = Path(__file__).resolve().parent.parent
    local_bin = repo_root / "src" / "build" / "q4-fastrecv"
    if not local_bin.is_file():
        raise FileNotFoundError(
            f"Remote receiver '{remote_bin}' missing and local '{local_bin}' not found."
        )
    rdir = posixpath.dirname(remote_bin) or "/data/local/tmp/q4"
    run_adb(adb, serial, ["shell", f"mkdir -p {shlex.quote(rdir)}"], check=True, timeout=15.0)
    print(f"[fastpush] Bootstrapping {local_bin.name} -> {remote_bin} ...")
    run_adb(adb, serial, ["push", str(local_bin), remote_bin], check=True, timeout=60.0)
    run_adb(adb, serial, ["shell", f"chmod 755 {q_bin}"], check=True, timeout=15.0)


def setup_usb_forwards(adb: str, usb_serial: str, ports: list[int]) -> list[int]:
    """Establish `adb -s <usb> forward tcp:<p> tcp:<p>` for each USB stream port."""
    established: list[int] = []
    try:
        for p in ports:
            run_adb(adb, usb_serial, ["forward", f"tcp:{p}", f"tcp:{p}"], check=True, timeout=10.0)
            established.append(p)
        return established
    except BaseException:
        remove_usb_forwards(adb, usb_serial, established)
        raise


def remove_usb_forwards(adb: str, usb_serial: Optional[str], ports: list[int]) -> None:
    """Best-effort teardown of all forwarded TCP ports (safe even after USB disconnect)."""
    if not usb_serial or not ports:
        return
    for p in ports:
        try:
            run_adb(adb, usb_serial, ["forward", "--remove", f"tcp:{p}"], check=False, timeout=5.0)
        except (OSError, subprocess.SubprocessError):
            pass


# ---------------------------------------------------------------------------
# 4 KiB-Aligned Single-Link & Proportional Dual-Link Slicing
# ---------------------------------------------------------------------------

def compute_slices_in_range(start_off: int, length: int, requested_streams: int) -> list[tuple[int, int]]:
    """Partition [start_off, start_off + length) into disjoint 4 KiB-aligned non-empty slices."""
    if requested_streams < 1 or requested_streams > 64:
        raise ValueError("streams must be in 1..64")
    if length == 0:
        return [(start_off, 0)]
    max_useful = max(1, length // ALIGN_BYTES)
    n = min(requested_streams, max_useful)
    slices: list[tuple[int, int]] = []
    pos = start_off
    end_limit = start_off + length
    for i in range(n):
        if i == n - 1:
            end = end_limit
        else:
            raw_end = start_off + (length * (i + 1)) // n
            end = (raw_end // ALIGN_BYTES) * ALIGN_BYTES
            if end <= pos:
                end = min(end_limit, pos + ALIGN_BYTES)
            if end > end_limit:
                end = end_limit
        if end > pos:
            slices.append((pos, end - pos))
            pos = end
    if pos < end_limit:
        if slices:
            last_off, last_len = slices[-1]
            slices[-1] = (last_off, last_len + (end_limit - pos))
        else:
            slices.append((pos, end_limit - pos))
    return slices


def compute_slices(total_bytes: int, requested_streams: int) -> list[tuple[int, int]]:
    return compute_slices_in_range(0, total_bytes, requested_streams)


def compute_dual_slices(
    total_bytes: int,
    usb_streams: int,
    wifi_streams: int,
    usb_weight: float = DEFAULT_USB_WEIGHT,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Split [0, total_bytes) proportionally across USB ([0, usb_end)) and Wi-Fi ([usb_end, total)).

    Every USB slice starts and ends on exact 4 KiB boundaries so any failed USB
    slice can be patched in-place over Wi-Fi with `dd bs=4096 conv=notrunc`.
    """
    if not (0.0 < usb_weight < 1.0):
        raise ValueError(f"usb_weight must be strictly in (0, 1), got {usb_weight}")
    if usb_streams < 1 or wifi_streams < 1 or usb_streams + wifi_streams > 64:
        raise ValueError("usb_streams + wifi_streams must be in 2..64")
    if total_bytes < 2 * ALIGN_BYTES:
        return [], [(0, total_bytes)]

    max_usb_aligned = ((total_bytes - 1) // ALIGN_BYTES) * ALIGN_BYTES
    raw_usb = int(total_bytes * usb_weight)
    usb_end = (raw_usb // ALIGN_BYTES) * ALIGN_BYTES
    usb_end = max(ALIGN_BYTES, min(max_usb_aligned, usb_end))

    usb_slices = compute_slices_in_range(0, usb_end, usb_streams)
    wifi_slices = compute_slices_in_range(usb_end, total_bytes - usb_end, wifi_streams)
    return usb_slices, wifi_slices


def merge_contiguous_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and coalesce adjacent/contiguous (offset, length) ranges."""
    clean = sorted((off, ln) for off, ln in ranges if ln > 0)
    if not clean:
        return []
    merged = [clean[0]]
    for off, ln in clean[1:]:
        p_off, p_ln = merged[-1]
        if off == p_off + p_ln:
            merged[-1] = (p_off, p_ln + ln)
        else:
            merged.append((off, ln))
    return merged


# ---------------------------------------------------------------------------
# Multi-Stream Outbound TCP Push Engine (With Per-Stream Fallback Tracking)
# ---------------------------------------------------------------------------

def _connect_with_retry(host: str, port: int, deadline: float, io_timeout: float = 60.0) -> socket.socket:
    last_err: Optional[OSError] = None
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise ConnectionError(f"failed to connect to {host}:{port}: {last_err or 'timeout'}")
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SOCK_SNDBUF_BYTES)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(max(0.1, min(3.0, rem)))
            s.connect((host, port))
            s.settimeout(io_timeout)
            return s
        except OSError as exc:
            s.close()
            last_err = exc
            if time.monotonic() >= deadline:
                raise ConnectionError(f"failed to connect to {host}:{port}: {last_err}") from exc
            time.sleep(min(0.025, max(0.0, deadline - time.monotonic())))


def stream_task_worker(
    task: StreamTask,
    local_path: Path,
    connect_deadline: float,
    progress_lock: threading.Lock,
    progress_by_link: dict[str, int],
    results: list[Optional[StreamResult]],
    res_slot: int,
    io_timeout: float = 60.0,
    primary_timeout: float = 2.5,
) -> None:
    res = StreamResult(task=task)
    sock: Optional[socket.socket] = None
    active_link = task.link
    try:
        try:
            # Give USB streams a short connect budget when a Wi-Fi fallback_host exists
            primary_deadline = (
                min(connect_deadline, time.monotonic() + primary_timeout)
                if task.fallback_host
                else connect_deadline
            )
            sock = _connect_with_retry(task.host, task.port, primary_deadline, io_timeout=io_timeout)
        except OSError:
            if not task.fallback_host:
                raise
            # Receiver listens on INADDR_ANY: reconnect same port directly over Wi-Fi!
            sock = _connect_with_retry(task.fallback_host, task.port, connect_deadline, io_timeout=io_timeout)
            res.used_fallback = True
            active_link = "wifi"

        # Optional 20-byte auth prefix ("Q4FA" + 16-byte session token)
        if task.token_bytes is not None:
            sock.sendall(b"Q4FA" + task.token_bytes)

        # 16-byte little-endian q4-fastrecv header: (remote_offset, length)
        sock.sendall(struct.pack("<QQ", task.offset, task.length))

        read_off = task.file_offset if task.file_offset is not None else task.offset
        if task.length > 0:
            buf = bytearray(min(CHUNK_BYTES, task.length))
            mv = memoryview(buf)
            rem = task.length
            with local_path.open("rb") as f:
                f.seek(read_off)
                while rem > 0:
                    want = rem if rem < len(buf) else len(buf)
                    got = f.readinto(mv[:want])
                    if not got:
                        raise EOFError(
                            f"stream {task.stream_idx}: unexpected local EOF at {read_off + task.length - rem}"
                        )
                    sock.sendall(mv[:got])
                    rem -= got
                    res.bytes_sent += got
                    with progress_lock:
                        progress_by_link[active_link] = progress_by_link.get(active_link, 0) + got

        # Half-close write side and wait for receiver EOF confirming all pwrite() landed
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        while sock.recv(64):
            pass

        res.succeeded = True
    except BaseException as exc:  # noqa: BLE001
        res.error = exc
        res.succeeded = False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        results[res_slot] = res


def execute_stream_tasks(
    local_path: Path,
    total_bytes: int,
    tasks: list[StreamTask],
    verify_async: bool,
    connect_timeout: float = 12.0,
    io_timeout: float = 60.0,
    primary_timeout: float = 2.5,
) -> tuple[float, Optional[str], list[StreamResult], dict[str, int]]:
    """Run all StreamTasks concurrently and return per-stream results without aborting siblings."""
    n = len(tasks)
    results: list[Optional[StreamResult]] = [None] * n
    progress_lock = threading.Lock()
    progress_by_link: dict[str, int] = {"usb": 0, "wifi": 0}

    local_hash_box: list[Optional[str]] = [None]
    hash_err: list[Optional[BaseException]] = [None]
    hash_thread: Optional[threading.Thread] = None
    if verify_async:
        def _hash_worker() -> None:
            try:
                local_hash_box[0] = sha256_file(local_path)
            except BaseException as exc:  # noqa: BLE001
                hash_err[0] = exc

        hash_thread = threading.Thread(target=_hash_worker, name="sha256-local", daemon=True)
        hash_thread.start()

    connect_deadline = time.monotonic() + connect_timeout
    t0 = time.monotonic()
    threads: list[threading.Thread] = []
    for slot, task in enumerate(tasks):
        th = threading.Thread(
            target=stream_task_worker,
            args=(
                task,
                local_path,
                connect_deadline,
                progress_lock,
                progress_by_link,
                results,
                slot,
                io_timeout,
                primary_timeout,
            ),
            name=f"tcp-{task.link}-{task.stream_idx}",
        )
        th.start()
        threads.append(th)

    show_progress = total_bytes >= 32 * 1024 * 1024 and sys.stderr.isatty()
    while any(th.is_alive() for th in threads):
        for th in threads:
            th.join(timeout=0.25)
            if not any(t.is_alive() for t in threads):
                break
        if show_progress:
            with progress_lock:
                u_b = progress_by_link.get("usb", 0)
                w_b = progress_by_link.get("wifi", 0)
            sent = u_b + w_b
            dt = max(1e-6, time.monotonic() - t0)
            pct = min(100.0, 100.0 * sent / max(1, total_bytes))
            mib_s = (sent / (1024.0 * 1024.0)) / dt
            sys.stderr.write(
                f"\r[fastpush] {pct:5.1f}% ({sent / (1024*1024):.1f} MiB, {mib_s:.2f} MB/s"
                f" | usb={u_b / (1024*1024):.1f}M wifi={w_b / (1024*1024):.1f}M)"
            )
            sys.stderr.flush()
    if show_progress:
        sys.stderr.write("\n")
        sys.stderr.flush()

    elapsed = max(1e-6, time.monotonic() - t0)

    if hash_thread is not None:
        hash_thread.join()
        if hash_err[0] is not None:
            raise hash_err[0]

    final_results = [r for r in results if r is not None]
    assert len(final_results) == n
    return elapsed, local_hash_box[0], final_results, dict(progress_by_link)


# ---------------------------------------------------------------------------
# Remote `q4-fastrecv` Session Launcher & In-Place Delta Patch Helper
# ---------------------------------------------------------------------------

def launch_remote_receiver(
    adb: str,
    ctrl_serial: Optional[str],
    remote_bin: str,
    remote_path: str,
    total_bytes: int,
    base_port: int,
    n_streams: int,
    *,
    bind_ip: str = "127.0.0.1",
    token_hex: Optional[str] = None,
    keep_partial: Optional[str] = None,
) -> tuple[subprocess.Popen[str], Optional[int]]:
    rdir = posixpath.dirname(remote_path)
    mkdir_cmd = f"mkdir -p {shlex.quote(rdir)} /data/local/tmp/q4" if rdir else "mkdir -p /data/local/tmp/q4"
    recv_parts = [
        remote_bin,
        remote_path,
        str(total_bytes),
        str(base_port),
        str(n_streams),
        "--bind",
        bind_ip,
    ]
    if token_hex:
        recv_parts += ["--token", token_hex]
    if keep_partial:
        recv_parts += ["--keep-partial", keep_partial]
    recv_cmd = " ".join(shlex.quote(p) for p in recv_parts)
    adb_cmd = [adb]
    if ctrl_serial:
        adb_cmd += ["-s", ctrl_serial]
    # Emit shell PID before exec so we know the exact remote q4-fastrecv PID if a dead USB socket wedges it
    adb_cmd += ["shell", f"echo Q4_RECV_PID=$$ && {mkdir_cmd} && exec {recv_cmd}"]
    proc = subprocess.Popen(
        adb_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    ready_seen = False
    remote_pid: Optional[int] = None
    while True:
        ln = proc.stdout.readline()
        if not ln:
            break
        s_ln = ln.strip()
        if s_ln.startswith("Q4_RECV_PID="):
            pid_s = s_ln.split("=", 1)[1].strip()
            if pid_s.isdigit():
                remote_pid = int(pid_s)
            continue
        if s_ln:
            print(f"[remote] {s_ln}")
        if s_ln.startswith("READY "):
            ready_seen = True
            break
    if not ready_seen:
        proc.wait(timeout=5.0)
        raise RuntimeError(f"remote q4-fastrecv did not become READY (rc={proc.returncode})")
    return proc, remote_pid


def finish_remote_receiver(
    proc: subprocess.Popen[str],
    timeout: float = 30.0,
    *,
    adb: Optional[str] = None,
    ctrl_serial: Optional[str] = None,
    remote_pid: Optional[int] = None,
) -> int:
    try:
        rem_out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if adb and remote_pid:
            try:
                run_adb(adb, ctrl_serial, ["shell", f"kill {remote_pid} 2>/dev/null || true"], check=False, timeout=5.0)
            except (OSError, subprocess.SubprocessError):
                pass
        proc.kill()
        rem_out, _ = proc.communicate(timeout=5.0)
    if rem_out and rem_out.strip():
        for ln in rem_out.strip().splitlines():
            print(f"[remote] {ln}")
    return proc.returncode if proc.returncode is not None else -1


def build_patch_stream_tasks(
    failed_ranges: list[tuple[int, int]],
    wifi_host: str,
    retry_base_port: int,
    wifi_streams: int,
    token_bytes: Optional[bytes] = None,
) -> tuple[list[StreamTask], list[tuple[int, int, int]], int]:
    """Map failed (orig_off, orig_len) ranges onto contiguous patch offsets [0, patch_total).

    Returns:
      - tasks: StreamTask list whose remote `offset` is patch-file offset and `file_offset`
               is the exact original local file offset.
      - patch_map: [(patch_off, dst_off, length), ...] for in-place `dd conv=notrunc` splice.
      - patch_total: total bytes to send over Wi-Fi recovery pass.
    """
    coalesced = merge_contiguous_ranges(failed_ranges)
    patch_map: list[tuple[int, int, int]] = []
    patch_cursor = 0
    for orig_off, orig_len in coalesced:
        patch_map.append((patch_cursor, orig_off, orig_len))
        patch_cursor += orig_len
    patch_total = patch_cursor

    # Split each coalesced range into proportional sub-slices (total streams <= wifi_streams)
    tasks: list[StreamTask] = []
    # Allocate at least 1 stream per coalesced range, distributing remaining streams by length
    n_ranges = len(patch_map)
    if n_ranges == 0:
        return [], [], 0
    budget = min(64, max(n_ranges, wifi_streams))
    alloc = [1] * n_ranges
    rem_slots = budget - n_ranges
    if rem_slots > 0 and patch_total > 0:
        # Proportional distribution
        extras = [int(rem_slots * ln / patch_total) for _, _, ln in patch_map]
        for idx, ex in enumerate(extras):
            alloc[idx] += ex
        leftover = rem_slots - sum(extras)
        order = sorted(range(n_ranges), key=lambda i: patch_map[i][2], reverse=True)
        for i in range(leftover):
            alloc[order[i % n_ranges]] += 1

    s_idx = 0
    for (p_off, d_off, ln), k_streams in zip(patch_map, alloc):
        subs = compute_slices_in_range(0, ln, k_streams)
        for rel_off, sub_len in subs:
            tasks.append(
                StreamTask(
                    stream_idx=s_idx,
                    link="wifi",
                    host=wifi_host,
                    port=retry_base_port + s_idx,
                    offset=p_off + rel_off,
                    length=sub_len,
                    file_offset=d_off + rel_off,
                    token_bytes=token_bytes,
                )
            )
            s_idx += 1
    return tasks, patch_map, patch_total


def splice_patch_local(patch_path: Path, dst_path: Path, patch_map: list[tuple[int, int, int]]) -> None:
    """In-place splice of patch ranges into dst_path (used by local loopback --selftest)."""
    with patch_path.open("rb") as pf, dst_path.open("r+b") as df:
        for p_off, d_off, ln in patch_map:
            pf.seek(p_off)
            df.seek(d_off)
            rem = ln
            while rem > 0:
                buf = pf.read(min(CHUNK_BYTES, rem))
                if not buf:
                    raise EOFError("Truncated patch file during local splice")
                df.write(buf)
                rem -= len(buf)


def splice_patch_remote(
    adb: str,
    wifi_serial: Optional[str],
    patch_remote: str,
    dst_remote: str,
    patch_map: list[tuple[int, int, int]],
) -> None:
    """Splice 4 KiB-aligned ranges from patch_remote into dst_remote on Android via dd conv=notrunc."""
    q_patch = shlex.quote(patch_remote)
    q_dst = shlex.quote(dst_remote)
    cmds: list[str] = []
    for p_off, d_off, ln in patch_map:
        if (p_off % (1024 * 1024) == 0) and (d_off % (1024 * 1024) == 0) and (ln % (1024 * 1024) == 0):
            bs = 1024 * 1024
        elif (p_off % ALIGN_BYTES == 0) and (d_off % ALIGN_BYTES == 0) and (ln % ALIGN_BYTES == 0):
            bs = ALIGN_BYTES
        else:
            raise ValueError(f"Unaligned patch range ({p_off}, {d_off}, {ln}) cannot use aligned dd splice")
        cmds.append(
            f"dd if={q_patch} of={q_dst} bs={bs} skip={p_off // bs} seek={d_off // bs} "
            f"count={ln // bs} conv=notrunc 2>/dev/null"
        )
    cmds.append(f"rm -f {q_patch}")
    full_cmd = " && ".join(cmds)
    run_adb(adb, wifi_serial, ["shell", full_cmd], check=True, timeout=300.0)


# ---------------------------------------------------------------------------
# Local Loopback Mock Receiver & Comprehensive Self-Test (--selftest)
# ---------------------------------------------------------------------------

class _MockFastRecv:
    """Pure-Python faithful replica of tools/q4_fastrecv.c (O_TRUNC + pwrite + disjoint coverage).

    Supports injecting mid-stream socket resets on designated ports to test
    seamless mid-transfer USB-disconnect recovery without needing ADB.
    """

    def __init__(
        self,
        out_path: Path,
        total_bytes: int,
        base_port: int,
        n_streams: int,
        *,
        kill_ports: Optional[set[int]] = None,
        kill_after_bytes: int = 65536,
        refuse_ports: Optional[set[int]] = None,
    ) -> None:
        self.out_path = out_path
        self.total_bytes = total_bytes
        self.base_port = base_port
        self.n_streams = n_streams
        self.kill_ports = set(kill_ports or ())
        self.kill_after_bytes = kill_after_bytes
        self.refuse_ports = set(refuse_ports or ())
        self.token_bytes: Optional[bytes] = None
        self.listen_socks: list[Optional[socket.socket]] = []
        self.fd: int = -1
        self.threads: list[threading.Thread] = []
        self.ranges: list[tuple[int, int]] = []
        self.errors: list[str] = []
        self.lock = threading.Lock()
        self.returncode: int = -1

    def start(self) -> None:
        # Mirror q4_fastrecv.c line 336: O_CREAT | O_RDWR | O_TRUNC + ftruncate
        flags = os.O_CREAT | os.O_RDWR | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        self.fd = os.open(str(self.out_path), flags, 0o644)
        os.ftruncate(self.fd, self.total_bytes)

        for i in range(self.n_streams):
            port = self.base_port + i
            if port in self.refuse_ports:
                self.listen_socks.append(None)
                continue
            ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            ls.bind(("127.0.0.1", port))
            ls.listen(4)
            ls.settimeout(5.0)
            self.listen_socks.append(ls)

        for i in range(self.n_streams):
            ls = self.listen_socks[i]
            if ls is None:
                continue
            th = threading.Thread(target=self._worker, args=(i, self.base_port + i, ls), daemon=True)
            th.start()
            self.threads.append(th)

    def _pwrite_all(self, data: bytes, off: int) -> None:
        with self.lock:
            os.lseek(self.fd, off, os.SEEK_SET)
            mv = memoryview(data)
            written = 0
            while written < len(data):
                n = os.write(self.fd, mv[written:])
                if n <= 0:
                    raise OSError("short write")
                written += n

    def _recv_exact(self, conn: socket.socket, n: int) -> bytes:
        chunks: list[bytes] = []
        got = 0
        while got < n:
            b = conn.recv(n - got)
            if not b:
                raise EOFError("unexpected EOF")
            chunks.append(b)
            got += len(b)
        return b"".join(chunks)

    def _worker(self, idx: int, port: int, ls: socket.socket) -> None:
        conn: Optional[socket.socket] = None
        try:
            conn, _ = ls.accept()
            ls.close()
            conn.settimeout(10.0)
            if self.token_bytes is not None:
                auth_hdr = self._recv_exact(conn, 20)
                if auth_hdr[:4] != b"Q4FA" or auth_hdr[4:] != self.token_bytes:
                    raise PermissionError("bad stream auth token")
            hdr = self._recv_exact(conn, 16)
            off, length = struct.unpack("<QQ", hdr)
            if off > self.total_bytes or length > self.total_bytes - off:
                raise ValueError("range out of bounds")
            rem = length
            cur = off
            recvd = 0
            while rem > 0:
                want = min(65536, rem)
                data = self._recv_exact(conn, want)
                if port in self.kill_ports and recvd + len(data) >= self.kill_after_bytes:
                    # Simulate abrupt mid-transfer USB cable disconnect (RST)
                    try:
                        conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    except OSError:
                        pass
                    conn.close()
                    conn = None
                    raise ConnectionResetError(f"simulated USB disconnect on port {port}")
                self._pwrite_all(data, cur)
                cur += len(data)
                rem -= len(data)
                recvd += len(data)
            with self.lock:
                if length > 0:
                    self.ranges.append((off, length))
        except BaseException as exc:  # noqa: BLE001
            with self.lock:
                self.errors.append(f"stream {idx}: {exc}")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
            try:
                ls.close()
            except OSError:
                pass

    def join(self) -> int:
        for th in self.threads:
            th.join(timeout=15.0)
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        ok = (len(self.errors) == 0) and (len(self.refuse_ports) == 0)
        if ok:
            cursor = 0
            for off, ln in sorted(self.ranges):
                if off != cursor:
                    ok = False
                    break
                cursor += ln
            if cursor != self.total_bytes:
                ok = False
        self.returncode = 0 if ok else 1
        return self.returncode


def _pick_free_port_block(n_ports: int) -> int:
    """Find an unused contiguous range of n_ports TCP ports on 127.0.0.1."""
    for base in range(29000, 58000, max(128, n_ports + 8)):
        socks: list[socket.socket] = []
        ok = True
        for p in range(base, base + n_ports):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.bind(("127.0.0.1", p))
                socks.append(s)
            except OSError:
                s.close()
                ok = False
                break
        for s in socks:
            s.close()
        if ok:
            return base
    raise RuntimeError("No free TCP port block available for selftest")


def run_selftest() -> int:
    print("[SELFTEST] Running q4_fastpush.py dual-link & USB-fallback verification suite...")

    # 1. Weighted 4 KiB-aligned dual-link slicing invariants across edge sizes
    for sz in (0, 1, 4095, 4096, 4097, 8192, 100_000, 16_777_216, 10_500_000_007):
        for w in (0.50, 0.65, 0.80):
            u_sl, w_sl = compute_dual_slices(sz, 8, 8, usb_weight=w)
            combined = u_sl + w_sl
            cursor = 0
            for off, ln in combined:
                assert off == cursor, f"Gap/overlap at sz={sz}: off={off} != cursor={cursor}"
                if off > 0:
                    assert (off % ALIGN_BYTES) == 0, f"Unaligned start off={off}"
                cursor += ln
            assert cursor == sz, f"Incomplete coverage at sz={sz}: {cursor} != {sz}"
            for off, ln in u_sl:
                assert (off % ALIGN_BYTES) == 0 and (ln % ALIGN_BYTES) == 0 and ln > 0
    print("  [PASS] 1. Dual-link 4 KiB-aligned proportional slicing (0 gaps/overlaps across 9 edge sizes)")

    # 2. Same-device matching vs distinct-device non-bonding guard (RFC 5737 TEST-NET-2 IPs)
    sample_adb = (
        "List of devices attached\n"
        "DEVSER001              device usb:1-2 product:devA model:ModelA device:devA\n"
        "198.51.100.50:5555     device product:devA model:ModelA device:devA\n"
        "198.51.100.99:5555     device product:devB model:ModelB device:devB\n"
    )
    u_devs, w_devs = parse_adb_devices_l(sample_adb)
    assert len(u_devs) == 1 and len(w_devs) == 2
    sn_map = {"DEVSER001": "DEVSER001", "198.51.100.50:5555": "DEVSER001", "198.51.100.99:5555": "DIFF999"}
    mu, mw = match_dual_transports(u_devs, w_devs, lambda s: sn_map[s])
    assert (mu, mw) == ("DEVSER001", "198.51.100.50:5555"), f"Bad dual match: {(mu, mw)}"
    # Distinct devices must NOT be bonded
    mu2, mw2 = match_dual_transports(u_devs, [w_devs[1]], lambda s: sn_map[s])
    assert (mu2, mw2) == ("DEVSER001", None), f"Wrongly bonded distinct devices: {(mu2, mw2)}"
    print("  [PASS] 2. Same-device USB+Wi-Fi ro.serialno matching & distinct-device guard")

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        src_path = td / "payload.bin"
        total_bytes = 8 * 1024 * 1024 + 137  # 8 MiB + odd 137 B tail
        src_path.write_bytes(os.urandom(total_bytes))
        src_sha = sha256_file(src_path)

        # 3. Dual-link happy path (8 USB + 8 Wi-Fi parallel loopback with 128-bit auth token)
        base_p = _pick_free_port_block(16)
        u_sl, w_sl = compute_dual_slices(total_bytes, 8, 8, usb_weight=0.65)
        dst1 = td / "dst_dual_ok.bin"
        tok1 = os.urandom(16)
        recv1 = _MockFastRecv(dst1, total_bytes, base_p, len(u_sl) + len(w_sl))
        recv1.token_bytes = tok1
        recv1.start()
        tasks1: list[StreamTask] = []
        for i, (off, ln) in enumerate(u_sl):
            tasks1.append(StreamTask(i, "usb", "127.0.0.1", base_p + i, off, ln, fallback_host="127.0.0.1", token_bytes=tok1))
        for j, (off, ln) in enumerate(w_sl):
            idx = len(u_sl) + j
            tasks1.append(StreamTask(idx, "wifi", "127.0.0.1", base_p + idx, off, ln, token_bytes=tok1))
        _, local_sha, res1, by_link1 = execute_stream_tasks(src_path, total_bytes, tasks1, verify_async=True)
        rc1 = recv1.join()
        assert rc1 == 0 and all(r.succeeded for r in res1)
        assert local_sha == src_sha and sha256_file(dst1) == src_sha
        usb_frac = by_link1["usb"] / float(total_bytes)
        assert 0.60 <= usb_frac <= 0.70, f"Unexpected USB byte ratio: {usb_frac:.3f}"
        print(f"  [PASS] 3. Dual-link 8 USB + 8 Wi-Fi happy path: 0 errors, usb={usb_frac*100:.1f}%, SHA-256 exact")

        # 4. Simulated mid-transfer USB cable disconnect (3 of 8 USB sockets RST mid-stream!)
        base_p2 = _pick_free_port_block(32)
        retry_p2 = base_p2 + 16
        dst2 = td / "dst_usb_drop.bin"
        killed_ports = {base_p2 + 1, base_p2 + 4, base_p2 + 6}
        recv2 = _MockFastRecv(dst2, total_bytes, base_p2, len(u_sl) + len(w_sl), kill_ports=killed_ports, kill_after_bytes=65536)
        recv2.start()
        tasks2: list[StreamTask] = []
        for i, (off, ln) in enumerate(u_sl):
            tasks2.append(StreamTask(i, "usb", "127.0.0.1", base_p2 + i, off, ln))
        for j, (off, ln) in enumerate(w_sl):
            idx = len(u_sl) + j
            tasks2.append(StreamTask(idx, "wifi", "127.0.0.1", base_p2 + idx, off, ln))
        _, _, res2, _ = execute_stream_tasks(src_path, total_bytes, tasks2, verify_async=False, io_timeout=5.0)
        rc2 = recv2.join()
        assert rc2 == 1, "Expected pass-1 receiver rc=1 after simulated USB RST"
        failed_usb = [(r.task.offset, r.task.length) for r in res2 if not r.succeeded]
        succeeded_wifi = [r for r in res2 if r.succeeded and r.task.link == "wifi"]
        assert len(failed_usb) == 3 and len(succeeded_wifi) == len(w_sl)

        # Automatic Wi-Fi delta patch pass (transfers ONLY the 3 failed USB slices!)
        patch_tasks, patch_map, patch_total = build_patch_stream_tasks(failed_usb, "127.0.0.1", retry_p2, 8)
        assert patch_total < total_bytes * 0.30, f"Delta patch sent too much: {patch_total} / {total_bytes}"
        patch_file = td / "dst_usb_drop.bin.q4patch"
        recv_patch = _MockFastRecv(patch_file, patch_total, retry_p2, len(patch_tasks))
        recv_patch.start()
        _, _, res_p, _ = execute_stream_tasks(src_path, patch_total, patch_tasks, verify_async=False)
        rc_p = recv_patch.join()
        assert rc_p == 0 and all(r.succeeded for r in res_p)
        splice_patch_local(patch_file, dst2, patch_map)
        patch_file.unlink()
        assert sha256_file(dst2) == src_sha, "SHA-256 mismatch after mid-transfer USB->Wi-Fi delta recovery!"
        print(
            f"  [PASS] 4. Mid-transfer USB disconnect recovery (3/8 USB sockets RST): "
            f"delta-patched only {patch_total / 1048576:.2f} / {total_bytes / 1048576:.2f} MiB over Wi-Fi, SHA-256 exact"
        )

        # 5. Pre-connect USB unreachable -> immediate single-pass fallback to Wi-Fi host on same port
        base_p3 = _pick_free_port_block(16)
        dst3 = td / "dst_preconnect_fb.bin"
        recv3 = _MockFastRecv(dst3, total_bytes, base_p3, len(u_sl) + len(w_sl))
        recv3.start()
        tasks3: list[StreamTask] = []
        for i, (off, ln) in enumerate(u_sl):
            # Bogus unroutable localhost port behavior simulated via invalid primary host on stream 0
            prim = "127.0.0.1" if i != 0 else "192.0.2.1"  # TEST-NET-1 unreachable -> falls back to 127.0.0.1
            tasks3.append(StreamTask(i, "usb", prim, base_p3 + i, off, ln, fallback_host="127.0.0.1"))
        for j, (off, ln) in enumerate(w_sl):
            idx = len(u_sl) + j
            tasks3.append(StreamTask(idx, "wifi", "127.0.0.1", base_p3 + idx, off, ln))
        _, _, res3, _ = execute_stream_tasks(
            src_path, total_bytes, tasks3, verify_async=False, connect_timeout=6.0, primary_timeout=0.4
        )
        rc3 = recv3.join()
        assert rc3 == 0 and all(r.succeeded for r in res3) and res3[0].used_fallback
        assert sha256_file(dst3) == src_sha
        print("  [PASS] 5. Pre-connect USB failure -> instant same-port Wi-Fi fallback in 1 pass, SHA-256 exact")

    print("[SELFTEST] ALL q4_fastpush.py CHECKS PASSED!")
    return 0


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def _run_wifi_only_transfer(
    adb: str,
    ctrl_serial: Optional[str],
    phone_ip: str,
    remote_bin: str,
    local_path: Path,
    remote_path: str,
    total_bytes: int,
    base_port: int,
    n_streams: int,
    verify: bool,
    local_sha_precomputed: Optional[str] = None,
) -> tuple[int, float, Optional[str]]:
    slices = compute_slices(total_bytes, n_streams)
    eff_streams = len(slices)
    token_hex = secrets.token_hex(16)
    token_bytes = bytes.fromhex(token_hex)
    print(
        f"[fastpush] Wi-Fi TCP -> {phone_ip}:{base_port}..{base_port + eff_streams - 1} "
        f"({total_bytes / (1024*1024):.2f} MiB, {eff_streams} streams, auth=on)"
    )
    recv_proc, recv_pid = launch_remote_receiver(
        adb, ctrl_serial, remote_bin, remote_path, total_bytes, base_port, eff_streams,
        bind_ip="0.0.0.0", token_hex=token_hex,
    )
    tasks = [
        StreamTask(i, "wifi", phone_ip, base_port + i, off, ln, token_bytes=token_bytes)
        for i, (off, ln) in enumerate(slices)
    ]
    try:
        elapsed, local_sha, results, _ = execute_stream_tasks(
            local_path, total_bytes, tasks, verify_async=(verify and local_sha_precomputed is None)
        )
    except BaseException:
        recv_proc.terminate()
        finish_remote_receiver(recv_proc, timeout=5.0, adb=adb, ctrl_serial=ctrl_serial, remote_pid=recv_pid)
        raise

    rc = finish_remote_receiver(recv_proc, timeout=30.0, adb=adb, ctrl_serial=ctrl_serial, remote_pid=recv_pid)
    failed = [r for r in results if not r.succeeded]
    if failed or rc != 0:
        for r in failed:
            print(f"[fastpush] ERROR: Wi-Fi stream {r.task.stream_idx} failed: {r.error}", file=sys.stderr)
        print(f"[fastpush] ERROR: remote q4-fastrecv exited with rc={rc}", file=sys.stderr)
        return 1, elapsed, local_sha or local_sha_precomputed
    return 0, elapsed, local_sha or local_sha_precomputed


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Dual-link USB + Wi-Fi parallel bonded raw-TCP file pusher for Android.",
    )
    ap.add_argument("local_file", nargs="?", help="Path to local file to push")
    ap.add_argument("remote_path", nargs="?", help="Destination file path on Android device")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--dual", action="store_true",
                          help="Force dual-link USB + Wi-Fi parallel bonding (default ON when both online)")
    mode_grp.add_argument("--usb-only", action="store_true",
                          help="Force USB-only transfer (multi-stream USB TCP via adb forward)")
    mode_grp.add_argument("--wifi-only", action="store_true",
                          help="Force Wi-Fi-only multi-stream TCP even when a USB ADB device is online")
    ap.add_argument("--usb-weight", type=float, default=DEFAULT_USB_WEIGHT,
                    help=f"Fraction of file bytes assigned to USB in dual mode (def: {DEFAULT_USB_WEIGHT})")
    ap.add_argument("--streams", type=int, default=None,
                    help="Total parallel TCP streams (def: 16 in dual mode, 12 Wi-Fi, 8 USB)")
    ap.add_argument("--usb-streams", type=int, default=None,
                    help=f"USB TCP stream count in dual/USB mode (def: {DEFAULT_DUAL_USB_STREAMS})")
    ap.add_argument("--wifi-streams", type=int, default=None,
                    help=f"Wi-Fi TCP stream count in dual/Wi-Fi mode (def: {DEFAULT_DUAL_WIFI_STREAMS})")
    ap.add_argument("--port", type=int, default=19100, help="Base TCP port on phone (def: 19100)")
    ap.add_argument("--adb", default=None, help="Path to adb / adb.exe binary")
    ap.add_argument("--serial", default=None, help="Explicit ADB device serial")
    ap.add_argument("--usb-serial", default=None, help="Explicit USB ADB serial for dual mode")
    ap.add_argument("--wifi-serial", default=None, help="Explicit Wi-Fi ADB serial for dual mode")
    ap.add_argument("--host", default=None, help="Explicit phone Wi-Fi IPv4 (skips IP auto-detection)")
    ap.add_argument("--direct", action="store_true",
                    help="Connect directly to --host:<port> without launching receiver via adb")
    ap.add_argument("--remote-bin", default=DEFAULT_REMOTE_BIN,
                    help=f"Receiver binary path on device (def: {DEFAULT_REMOTE_BIN})")
    ap.add_argument("--verify", dest="verify", action="store_true", default=True,
                    help="Verify exact SHA-256 checksum match after transfer (default: ON)")
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    help="Disable post-transfer SHA-256 verification")
    ap.add_argument("--token", default=None,
                    help="Optional 32-hex auth token for --direct mode")
    ap.add_argument("--selftest", action="store_true",
                    help="Run local loopback dual-link & mid-transfer USB-disconnect self-test (0 ADB)")
    args = ap.parse_args(argv)

    if args.selftest:
        return run_selftest()
    if not args.local_file or not args.remote_path:
        ap.error("local_file and remote_path are required unless --selftest is specified")

    local_path = Path(args.local_file)
    if not local_path.is_file():
        print(f"[fastpush] ERROR: local file not found: {local_path}", file=sys.stderr)
        return 2
    if not (0.05 <= args.usb_weight <= 0.95):
        print("[fastpush] ERROR: --usb-weight must be in [0.05, 0.95]", file=sys.stderr)
        return 2
    if args.port < 1024 or args.port + 64 + 64 > 65535:
        print("[fastpush] ERROR: --port must keep transfer + fallback port ranges within 1024..65535", file=sys.stderr)
        return 2

    total_bytes = local_path.stat().st_size

    # Direct loopback / manual receiver mode (no ADB required)
    if args.direct:
        req_streams = args.streams or DEFAULT_WIFI_STREAMS
        slices = compute_slices(total_bytes, req_streams)
        eff_streams = len(slices)
        host = args.host or "127.0.0.1"
        tok_b = bytes.fromhex(args.token) if args.token else None
        tasks = [StreamTask(i, "wifi", host, args.port + i, off, ln, token_bytes=tok_b) for i, (off, ln) in enumerate(slices)]
        elapsed, local_sha, results, _ = execute_stream_tasks(local_path, total_bytes, tasks, verify_async=args.verify)
        failed = [r for r in results if not r.succeeded]
        if failed:
            raise RuntimeError(f"TCP direct push failed on stream {failed[0].task.stream_idx}: {failed[0].error}")
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
        print(
            f"[fastpush] TCP direct -> {host}:{args.port}..{args.port + eff_streams - 1}: "
            f"{total_bytes} bytes in {elapsed:.3f} s ({mib_s:.2f} MB/s, {eff_streams} streams)"
        )
        if args.verify:
            dst_path = Path(args.remote_path)
            if not dst_path.is_file():
                print(f"[fastpush] ERROR: --verify local target missing: {dst_path}", file=sys.stderr)
                return 1
            dst_sha = sha256_file(dst_path)
            if dst_sha != local_sha:
                print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={dst_sha}", file=sys.stderr)
                return 1
            print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")
        return 0

    adb = find_adb(args.adb)
    usb_devs, wifi_devs = list_adb_devices(adb)
    if not usb_devs and not wifi_devs and not args.serial and not args.usb_serial and not args.wifi_serial:
        print("[fastpush] ERROR: no online adb devices found", file=sys.stderr)
        return 1

    usb_serials = {d.serial for d in usb_devs}
    wifi_serials = {d.serial for d in wifi_devs}
    expl_usb = args.usb_serial or (args.serial if args.serial in usb_serials else None)
    expl_wifi = args.wifi_serial or (args.serial if args.serial in wifi_serials else None)

    matched_usb, matched_wifi = match_dual_transports(
        usb_devs,
        wifi_devs,
        lambda s: get_device_serialno(adb, s),
        explicit_usb=expl_usb,
        explicit_wifi=expl_wifi,
    )

    # Select transport mode
    if args.wifi_only:
        mode = "wifi"
    elif args.usb_only:
        mode = "usb"
    elif args.dual:
        if matched_usb and (matched_wifi or args.host):
            mode = "dual"
        elif matched_wifi or args.host:
            print("[fastpush] NOTE: --dual requested but USB device absent -> falling back to Wi-Fi TCP")
            mode = "wifi"
        else:
            print("[fastpush] ERROR: --dual requires USB and Wi-Fi (or --host <ip>)", file=sys.stderr)
            return 1
    else:
        # Auto Dual-Link Mode ON whenever both USB and Wi-Fi for the same device are detected!
        if matched_usb and matched_wifi and total_bytes >= 2 * ALIGN_BYTES:
            mode = "dual"
        elif matched_usb and not matched_wifi:
            mode = "usb"
        else:
            mode = "wifi"

    # ------------------------------------------------------------------
    # Mode 1: Pure Wi-Fi Multi-Stream TCP
    # ------------------------------------------------------------------
    if mode == "wifi":
        ctrl_serial = matched_wifi or args.serial or matched_usb
        phone_ip = args.host or detect_phone_ip(adb, ctrl_serial)
        ensure_remote_receiver(adb, ctrl_serial, args.remote_bin)
        n_wifi = args.wifi_streams or args.streams or DEFAULT_WIFI_STREAMS
        rc, elapsed, local_sha = _run_wifi_only_transfer(
            adb, ctrl_serial, phone_ip, args.remote_bin, local_path,
            args.remote_path, total_bytes, args.port, n_wifi, args.verify,
        )
        if rc != 0:
            return rc
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
        print(f"[fastpush] DONE (Wi-Fi) -> {args.remote_path}: {total_bytes} bytes in {elapsed:.3f} s ({mib_s:.2f} MB/s)")
        if args.verify:
            local_sha = local_sha or sha256_file(local_path)
            rem_sha = remote_sha256(adb, ctrl_serial, args.remote_path)
            if rem_sha != local_sha:
                print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={rem_sha}", file=sys.stderr)
                return 1
            print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")
        return 0

    # ------------------------------------------------------------------
    # Mode 2: USB-Only Multi-Stream TCP (via adb forward + q4-fastrecv)
    # ------------------------------------------------------------------
    if mode == "usb":
        usb_ser = matched_usb or args.serial
        if not usb_ser:
            print("[fastpush] ERROR: --usb-only requested but no USB ADB device online", file=sys.stderr)
            return 1
        ensure_remote_receiver(adb, usb_ser, args.remote_bin)
        n_usb = args.usb_streams or args.streams or DEFAULT_USB_STREAMS
        slices = compute_slices(total_bytes, n_usb)
        eff = len(slices)
        ports = [args.port + i for i in range(eff)]
        fwds: list[int] = []
        try:
            fwds = setup_usb_forwards(adb, usb_ser, ports)
            token_hex = secrets.token_hex(16)
            token_bytes = bytes.fromhex(token_hex)
            print(
                f"[fastpush] USB TCP -> {usb_ser} (127.0.0.1:{args.port}..{args.port + eff - 1}, "
                f"{total_bytes / (1024*1024):.2f} MiB, {eff} streams, loopback-only, auth=on)"
            )
            recv_proc, recv_pid = launch_remote_receiver(
                adb, usb_ser, args.remote_bin, args.remote_path, total_bytes, args.port, eff,
                bind_ip="127.0.0.1", token_hex=token_hex,
            )
            tasks = [StreamTask(i, "usb", "127.0.0.1", args.port + i, off, ln, token_bytes=token_bytes) for i, (off, ln) in enumerate(slices)]
            try:
                elapsed, local_sha, results, _ = execute_stream_tasks(local_path, total_bytes, tasks, verify_async=args.verify)
            except BaseException:
                recv_proc.terminate()
                finish_remote_receiver(recv_proc, timeout=5.0, adb=adb, ctrl_serial=usb_ser, remote_pid=recv_pid)
                raise
            rc = finish_remote_receiver(recv_proc, timeout=30.0, adb=adb, ctrl_serial=usb_ser, remote_pid=recv_pid)
        finally:
            remove_usb_forwards(adb, usb_ser, fwds)

        failed = [r for r in results if not r.succeeded]
        if failed or rc != 0:
            for r in failed:
                print(f"[fastpush] ERROR: USB stream {r.task.stream_idx} failed: {r.error}", file=sys.stderr)
            return 1
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
        print(f"[fastpush] DONE (USB) -> {args.remote_path}: {total_bytes} bytes in {elapsed:.3f} s ({mib_s:.2f} MB/s, {eff} streams)")
        if args.verify:
            local_sha = local_sha or sha256_file(local_path)
            rem_sha = remote_sha256(adb, usb_ser, args.remote_path)
            if rem_sha != local_sha:
                print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={rem_sha}", file=sys.stderr)
                return 1
            print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")
        return 0

    # ------------------------------------------------------------------
    # Mode 3: Dual-Link USB + Wi-Fi Parallel Bonding + Auto Wi-Fi Fallback
    # ------------------------------------------------------------------
    assert matched_usb is not None
    # Control channel MUST prefer wifi_serial so USB disconnect never SIGHUPs q4-fastrecv!
    ctrl_serial = matched_wifi or matched_usb
    phone_ip = args.host or detect_phone_ip(adb, ctrl_serial)
    ensure_remote_receiver(adb, ctrl_serial, args.remote_bin)

    if args.usb_streams is not None or args.wifi_streams is not None:
        req_u = args.usb_streams or DEFAULT_DUAL_USB_STREAMS
        req_w = args.wifi_streams or DEFAULT_DUAL_WIFI_STREAMS
    elif args.streams is not None:
        req_u = max(1, args.streams // 2)
        req_w = max(1, args.streams - req_u)
    else:
        req_u = DEFAULT_DUAL_USB_STREAMS
        req_w = DEFAULT_DUAL_WIFI_STREAMS

    usb_slices, wifi_slices = compute_dual_slices(total_bytes, req_u, req_w, usb_weight=args.usb_weight)
    n_u = len(usb_slices)
    n_w = len(wifi_slices)
    n_tot = n_u + n_w
    usb_ports = [args.port + i for i in range(n_u)]

    # Attempt USB port forwards; if USB already vanished before launch, fall back to pure Wi-Fi immediately
    fwds: list[int] = []
    try:
        fwds = setup_usb_forwards(adb, matched_usb, usb_ports)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[fastpush] USB forward failed ({exc}) -> instant fallback to pure Wi-Fi TCP")
        rc, elapsed, local_sha = _run_wifi_only_transfer(
            adb, ctrl_serial, phone_ip, args.remote_bin, local_path,
            args.remote_path, total_bytes, args.port, req_w + req_u, args.verify,
        )
        if rc != 0:
            return rc
        if args.verify:
            local_sha = local_sha or sha256_file(local_path)
            rem_sha = remote_sha256(adb, ctrl_serial, args.remote_path)
            if rem_sha != local_sha:
                print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={rem_sha}", file=sys.stderr)
                return 1
            print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")
        return 0

    usb_bytes = sum(ln for _, ln in usb_slices)
    wifi_bytes = sum(ln for _, ln in wifi_slices)
    print(
        f"[fastpush] DUAL-LINK -> USB({matched_usb}: {n_u} streams, {usb_bytes / 1048576:.1f} MiB) + "
        f"Wi-Fi({phone_ip}: {n_w} streams, {wifi_bytes / 1048576:.1f} MiB) | "
        f"ports {args.port}..{args.port + n_tot - 1} | ctrl={ctrl_serial}"
    )

    t_overall = time.monotonic()
    local_sha: Optional[str] = None
    usb_dropped = False
    dual_token_hex = secrets.token_hex(16)
    dual_token_bytes = bytes.fromhex(dual_token_hex)
    dual_partial_remote = f"{args.remote_path}.q4fasttmp"

    try:
        recv_proc, recv_pid = launch_remote_receiver(
            adb, ctrl_serial, args.remote_bin, args.remote_path, total_bytes, args.port, n_tot,
            bind_ip="0.0.0.0", token_hex=dual_token_hex, keep_partial=dual_partial_remote,
        )
        tasks: list[StreamTask] = []
        for i, (off, ln) in enumerate(usb_slices):
            tasks.append(StreamTask(i, "usb", "127.0.0.1", args.port + i, off, ln, fallback_host=phone_ip, token_bytes=dual_token_bytes))
        for j, (off, ln) in enumerate(wifi_slices):
            idx = n_u + j
            tasks.append(StreamTask(idx, "wifi", phone_ip, args.port + idx, off, ln, token_bytes=dual_token_bytes))

        try:
            elapsed1, local_sha, results1, by_link1 = execute_stream_tasks(
                local_path, total_bytes, tasks, verify_async=args.verify
            )
        except BaseException:
            recv_proc.terminate()
            finish_remote_receiver(recv_proc, timeout=5.0, adb=adb, ctrl_serial=ctrl_serial, remote_pid=recv_pid)
            raise

        # If any USB stream failed, wait briefly (2s) so we do not block 60s on a wedged USB socket
        # (all succeeded Wi-Fi streams already observed receiver EOF after pwrite_all() returned)
        any_failed_pass1 = any(not r.succeeded for r in results1)
        rc1 = finish_remote_receiver(
            recv_proc,
            timeout=2.0 if any_failed_pass1 else 30.0,
            adb=adb,
            ctrl_serial=ctrl_serial,
            remote_pid=recv_pid,
        )
    finally:
        remove_usb_forwards(adb, matched_usb, fwds)

    failed_results = [r for r in results1 if not r.succeeded]
    failed_wifi = [r for r in failed_results if r.task.link == "wifi"]
    failed_usb = [r for r in failed_results if r.task.link == "usb"]

    if not failed_results and rc1 == 0:
        elapsed = max(1e-6, time.monotonic() - t_overall)
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
        fb_n = sum(1 for r in results1 if r.used_fallback)
        fb_note = f", {fb_n} pre-connect Wi-Fi fallbacks" if fb_n else ""
        print(
            f"[fastpush] DONE (DUAL-LINK) -> {args.remote_path}: {total_bytes} bytes in {elapsed:.3f} s "
            f"({mib_s:.2f} MB/s | usb={by_link1['usb'] / 1048576:.1f} MiB, "
            f"wifi={by_link1['wifi'] / 1048576:.1f} MiB{fb_note})"
        )
    elif failed_usb and not failed_wifi and matched_wifi:
        # Seamless mid-transfer USB-disconnect recovery over Wi-Fi ONLY!
        usb_dropped = True
        landed_bytes = sum(r.task.length for r in results1 if r.succeeded)
        failed_ranges = [(r.task.offset, r.task.length) for r in failed_usb]
        missing_bytes = sum(ln for _, ln in failed_ranges)
        print(
            f"[fastpush] USB disconnect detected ({len(failed_usb)}/{n_u} USB streams failed; "
            f"{landed_bytes / 1048576:.1f} MiB already landed) -> recovering "
            f"{missing_bytes / 1048576:.1f} MiB over Wi-Fi ({phone_ip})..."
        )
        retry_port = args.port + FALLBACK_PORT_STRIDE
        rem_sz = remote_file_size(adb, matched_wifi, dual_partial_remote)
        all_aligned = all((off % ALIGN_BYTES == 0) and (ln % ALIGN_BYTES == 0) for off, ln in failed_ranges)
        if landed_bytes > 0 and rem_sz == total_bytes and all_aligned:
            patch_remote = f"{args.remote_path}.q4patch"
            patch_token_hex = secrets.token_hex(16)
            patch_token_bytes = bytes.fromhex(patch_token_hex)
            patch_tasks, patch_map, patch_total = build_patch_stream_tasks(
                failed_ranges, phone_ip, retry_port, max(req_w, DEFAULT_WIFI_STREAMS),
                token_bytes=patch_token_bytes,
            )
            p_proc, p_pid = launch_remote_receiver(
                adb, matched_wifi, args.remote_bin, patch_remote, patch_total, retry_port, len(patch_tasks),
                bind_ip="0.0.0.0", token_hex=patch_token_hex,
            )
            try:
                _, _, res_p, _ = execute_stream_tasks(local_path, patch_total, patch_tasks, verify_async=False)
            except BaseException:
                p_proc.terminate()
                finish_remote_receiver(p_proc, timeout=5.0, adb=adb, ctrl_serial=matched_wifi, remote_pid=p_pid)
                raise
            rc_p = finish_remote_receiver(p_proc, timeout=30.0, adb=adb, ctrl_serial=matched_wifi, remote_pid=p_pid)
            if rc_p != 0 or any(not r.succeeded for r in res_p):
                print(f"[fastpush] ERROR: Wi-Fi delta-patch pass failed (rc={rc_p})", file=sys.stderr)
                return 1
            splice_patch_remote(adb, matched_wifi, patch_remote, dual_partial_remote, patch_map)
            run_adb(
                adb, matched_wifi,
                ["shell", f"sync && mv -f {shlex.quote(dual_partial_remote)} {shlex.quote(args.remote_path)}"],
                timeout=30.0,
            )
        else:
            run_adb(
                adb, matched_wifi,
                ["shell", f"rm -f {shlex.quote(dual_partial_remote)}"],
                check=False, timeout=10.0,
            )
            # Remote target missing/unsized or 0 bytes landed -> clean full-file Wi-Fi retry
            rc_w, _, local_sha = _run_wifi_only_transfer(
                adb, matched_wifi, phone_ip, args.remote_bin, local_path,
                args.remote_path, total_bytes, retry_port, max(req_w, DEFAULT_WIFI_STREAMS),
                verify=False, local_sha_precomputed=local_sha,
            )
            if rc_w != 0:
                return rc_w
        elapsed = max(1e-6, time.monotonic() - t_overall)
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
        print(
            f"[fastpush] DONE (DUAL-LINK -> WI-FI RECOVERY) -> {args.remote_path}: "
            f"{total_bytes} bytes in {elapsed:.3f} s ({mib_s:.2f} MB/s effective)"
        )
    else:
        for r in failed_results:
            print(f"[fastpush] ERROR: {r.task.link} stream {r.task.stream_idx} failed: {r.error}", file=sys.stderr)
        print(f"[fastpush] ERROR: dual-link transfer failed (rc={rc1})", file=sys.stderr)
        return 1

    if args.verify:
        local_sha = local_sha or sha256_file(local_path)
        verify_serial = matched_wifi if (usb_dropped or matched_wifi) else matched_usb
        try:
            rem_sha = remote_sha256(adb, verify_serial, args.remote_path)
        except (OSError, subprocess.SubprocessError):
            if matched_wifi and verify_serial != matched_wifi:
                rem_sha = remote_sha256(adb, matched_wifi, args.remote_path)
            else:
                raise
        if rem_sha != local_sha:
            print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={rem_sha}", file=sys.stderr)
            return 1
        print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

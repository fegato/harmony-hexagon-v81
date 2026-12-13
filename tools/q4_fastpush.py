#!/usr/bin/env python3
"""
q4_fastpush.py - Multi-stream outbound raw-TCP Wi-Fi turbo pusher for Android.

SPDX-License-Identifier: Apache-2.0

Uses only the Python 3.12 standard library. Connects outbound from host -> phone
to bypass Windows inbound firewall rules, streaming N parallel TCP slices
(SO_SNDBUF=4 MiB, TCP_NODELAY) directly into `q4-fastrecv` via pwrite().

Usage:
    python tools/q4_fastpush.py <local_file> <remote_path>
        [--streams 8] [--port 19100] [--adb <adb.exe>] [--verify]
        [--wifi-only] [--serial <id>] [--host <ip>] [--direct]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import posixpath
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

SOCK_SNDBUF_BYTES = 8 * 1024 * 1024  # 8 MiB
CHUNK_BYTES = 1024 * 1024            # 1 MiB streaming slices
ALIGN_BYTES = 4096                   # 4 KiB UFS/page-aligned slice boundaries
DEFAULT_REMOTE_BIN = "/data/local/tmp/q4/q4-fastrecv"


def find_adb(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    for name in ("adb", "adb.exe"):
        found = shutil.which(name)
        if found:
            return found
    return "adb"


def run_adb(adb: str, serial: Optional[str], args: list[str],
            check: bool = True, capture: bool = True,
            timeout: Optional[float] = 30.0) -> subprocess.CompletedProcess[str]:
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


def list_adb_devices(adb: str) -> tuple[list[str], list[str]]:
    """Return (usb_serials, wifi_serials) for online devices in `device` state."""
    cp = run_adb(adb, None, ["devices", "-l"], check=True, capture=True, timeout=15.0)
    usb_devs: list[str] = []
    wifi_devs: list[str] = []
    for raw in cp.stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("List of devices"):
            continue
        parts = line.split()
        if len(parts) < 2 or parts[1] != "device":
            continue
        serial = parts[0]
        extra = parts[2:]
        is_usb = any(tok.startswith("usb:") for tok in extra) or (
            ":" not in serial and "._tcp" not in serial and not serial.startswith("emulator-")
        )
        if is_usb:
            usb_devs.append(serial)
        else:
            wifi_devs.append(serial)
    return usb_devs, wifi_devs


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
    # 1. `adb shell ip route` (prefer wlan* `src <ip>`)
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

    # 2. `adb shell ip -4 addr show wlan0`
    try:
        cp = run_adb(adb, serial, ["shell", "ip", "-4", "addr", "show", "wlan0"],
                     check=False, timeout=10.0)
        m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)/", cp.stdout)
        if m and is_usable_ipv4(m.group(1)):
            return m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    # 3. `adb shell dumpsys wifi`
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

    # 4. Fallback: IPv4:port ADB serial itself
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


def compute_slices(total_bytes: int, requested_streams: int) -> list[tuple[int, int]]:
    """Partition [0, total_bytes) into disjoint 4 KiB-aligned slices."""
    if requested_streams < 1 or requested_streams > 64:
        raise ValueError("streams must be in 1..64")
    if total_bytes == 0:
        return [(0, 0)]
    max_useful = max(1, total_bytes // ALIGN_BYTES)
    n = min(requested_streams, max_useful)
    slices: list[tuple[int, int]] = []
    pos = 0
    for i in range(n):
        if i == n - 1:
            end = total_bytes
        else:
            raw_end = (total_bytes * (i + 1)) // n
            end = (raw_end // ALIGN_BYTES) * ALIGN_BYTES
            if end < pos:
                end = pos
            if end > total_bytes:
                end = total_bytes
        slices.append((pos, end - pos))
        pos = end
    return slices


def ensure_remote_receiver(adb: str, serial: Optional[str], remote_bin: str) -> None:
    q_bin = shlex.quote(remote_bin)
    cp = run_adb(adb, serial, ["shell", f"[ -x {q_bin} ] && echo OK || echo MISSING"],
                 check=True, timeout=15.0)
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


def stream_slice_worker(
    idx: int,
    host: str,
    port: int,
    local_path: Path,
    offset: int,
    length: int,
    connect_deadline: float,
    progress_lock: threading.Lock,
    progress_state: list[int],
    errors: list[Optional[BaseException]],
) -> None:
    sock: Optional[socket.socket] = None
    try:
        last_err: Optional[OSError] = None
        while True:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SOCK_SNDBUF_BYTES)
                s.settimeout(5.0)
                s.connect((host, port))
                s.settimeout(60.0)
                sock = s
                break
            except OSError as exc:
                s.close()
                last_err = exc
                if time.monotonic() >= connect_deadline:
                    raise TimeoutError(
                        f"stream {idx} failed to connect to {host}:{port}: {last_err}"
                    ) from exc
                time.sleep(0.025)

        sock.sendall(struct.pack("<QQ", offset, length))

        if length > 0:
            buf = bytearray(min(CHUNK_BYTES, length))
            mv = memoryview(buf)
            rem = length
            with local_path.open("rb") as f:
                f.seek(offset)
                while rem > 0:
                    want = rem if rem < len(buf) else len(buf)
                    got = f.readinto(mv[:want])
                    if not got:
                        raise EOFError(
                            f"stream {idx}: unexpected local EOF at offset {offset + length - rem}"
                        )
                    sock.sendall(mv[:got])
                    rem -= got
                    with progress_lock:
                        progress_state[0] += got

        # Half-close write side and wait for receiver EOF so all pwrite() calls have landed
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        while sock.recv(64):
            pass
    except BaseException as exc:  # noqa: BLE001
        errors[idx] = exc
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


def push_over_tcp(
    local_path: Path,
    total_bytes: int,
    host: str,
    base_port: int,
    slices: list[tuple[int, int]],
    verify_async: bool,
) -> tuple[float, Optional[str]]:
    n_streams = len(slices)
    errors: list[Optional[BaseException]] = [None] * n_streams
    progress_lock = threading.Lock()
    progress_state = [0]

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

    connect_deadline = time.monotonic() + 12.0
    t0 = time.monotonic()
    threads: list[threading.Thread] = []
    for i, (off, length) in enumerate(slices):
        th = threading.Thread(
            target=stream_slice_worker,
            args=(
                i, host, base_port + i, local_path, off, length,
                connect_deadline, progress_lock, progress_state, errors,
            ),
            name=f"tcp-push-{i}",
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
                sent = progress_state[0]
            dt = max(1e-6, time.monotonic() - t0)
            pct = 100.0 * sent / total_bytes
            mib_s = (sent / (1024.0 * 1024.0)) / dt
            sys.stderr.write(f"\r[fastpush] {pct:5.1f}% ({sent / (1024*1024):.1f} MiB, {mib_s:.2f} MB/s)")
            sys.stderr.flush()
    if show_progress:
        sys.stderr.write("\n")
        sys.stderr.flush()

    elapsed = max(1e-6, time.monotonic() - t0)

    if hash_thread is not None:
        hash_thread.join()
        if hash_err[0] is not None:
            raise hash_err[0]

    for i, err in enumerate(errors):
        if err is not None:
            raise RuntimeError(f"TCP push failed on stream {i}: {err}") from err

    return elapsed, local_hash_box[0]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Multi-stream outbound raw-TCP Wi-Fi turbo file pusher for Android.",
    )
    ap.add_argument("local_file", help="Path to local file to push")
    ap.add_argument("remote_path", help="Destination file path on Android device")
    ap.add_argument("--streams", type=int, default=12, help="Parallel TCP streams (1..64, def: 12)")
    ap.add_argument("--port", type=int, default=19100, help="Base TCP port on phone (def: 19100)")
    ap.add_argument("--adb", default=None, help="Path to adb / adb.exe binary")
    ap.add_argument("--serial", default=None, help="Explicit ADB device serial")
    ap.add_argument("--host", default=None, help="Explicit phone IPv4 (skips IP auto-detection)")
    ap.add_argument("--wifi-only", action="store_true",
                    help="Force Wi-Fi multi-stream TCP even when a USB ADB device is online")
    ap.add_argument("--direct", action="store_true",
                    help="Connect directly to --host:<port> without launching receiver via adb")
    ap.add_argument("--remote-bin", default=DEFAULT_REMOTE_BIN,
                    help=f"Receiver binary path on device (def: {DEFAULT_REMOTE_BIN})")
    ap.add_argument("--verify", action="store_true",
                    help="Verify exact SHA-256 checksum match after transfer")
    args = ap.parse_args(argv)

    local_path = Path(args.local_file)
    if not local_path.is_file():
        print(f"[fastpush] ERROR: local file not found: {local_path}", file=sys.stderr)
        return 2
    if args.streams < 1 or args.streams > 64:
        print("[fastpush] ERROR: --streams must be in 1..64", file=sys.stderr)
        return 2
    if args.port < 1024 or args.port + args.streams - 1 > 65535:
        print("[fastpush] ERROR: --port range must stay within 1024..65535", file=sys.stderr)
        return 2

    total_bytes = local_path.stat().st_size
    slices = compute_slices(total_bytes, args.streams)
    eff_streams = len(slices)

    # Direct loopback / manual receiver mode (no ADB required)
    if args.direct:
        host = args.host or "127.0.0.1"
        elapsed, local_sha = push_over_tcp(
            local_path, total_bytes, host, args.port, slices, verify_async=args.verify
        )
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
    if not usb_devs and not wifi_devs and not args.serial:
        print("[fastpush] ERROR: no online adb devices found", file=sys.stderr)
        return 1

    # Prefer USB `adb push` whenever a USB device is online (unless --wifi-only is passed)
    use_usb = False
    chosen_serial = args.serial
    if chosen_serial:
        if (not args.wifi_only) and (chosen_serial in usb_devs):
            use_usb = True
    else:
        if usb_devs and not args.wifi_only:
            chosen_serial = usb_devs[0]
            use_usb = True
        elif wifi_devs:
            chosen_serial = wifi_devs[0]
        elif usb_devs:
            chosen_serial = usb_devs[0]

    if use_usb:
        rdir = posixpath.dirname(args.remote_path)
        if rdir:
            run_adb(adb, chosen_serial, ["shell", f"mkdir -p {shlex.quote(rdir)}"],
                    check=True, timeout=15.0)
        local_hash_box: list[Optional[str]] = [None]
        hash_thread: Optional[threading.Thread] = None
        if args.verify:
            hash_thread = threading.Thread(
                target=lambda: local_hash_box.__setitem__(0, sha256_file(local_path)),
                daemon=True,
            )
            hash_thread.start()
        print(f"[fastpush] USB device {chosen_serial} online -> using USB adb push ...")
        t0 = time.monotonic()
        run_adb(adb, chosen_serial, ["push", str(local_path), args.remote_path],
                check=True, capture=False, timeout=None)
        elapsed = max(1e-6, time.monotonic() - t0)
        mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
        print(
            f"[fastpush] USB push -> {args.remote_path}: "
            f"{total_bytes} bytes in {elapsed:.3f} s ({mib_s:.2f} MB/s)"
        )
        if args.verify:
            if hash_thread is not None:
                hash_thread.join()
            local_sha = local_hash_box[0] or sha256_file(local_path)
            rem_sha = remote_sha256(adb, chosen_serial, args.remote_path)
            if rem_sha != local_sha:
                print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={rem_sha}", file=sys.stderr)
                return 1
            print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")
        return 0

    # Wi-Fi multi-stream raw-TCP mode
    phone_ip = args.host or detect_phone_ip(adb, chosen_serial)
    ensure_remote_receiver(adb, chosen_serial, args.remote_bin)

    rdir = posixpath.dirname(args.remote_path)
    mkdir_cmd = f"mkdir -p {shlex.quote(rdir)} /data/local/tmp/q4" if rdir else "mkdir -p /data/local/tmp/q4"
    recv_cmd = (
        f"{shlex.quote(args.remote_bin)} {shlex.quote(args.remote_path)} "
        f"{total_bytes} {args.port} {eff_streams}"
    )
    print(
        f"[fastpush] Wi-Fi TCP -> {phone_ip}:{args.port}..{args.port + eff_streams - 1} "
        f"({total_bytes / (1024*1024):.2f} MiB, {eff_streams} streams)"
    )
    adb_cmd = [adb]
    if chosen_serial:
        adb_cmd += ["-s", chosen_serial]
    adb_cmd += ["shell", f"{mkdir_cmd} && exec {recv_cmd}"]
    recv_proc = subprocess.Popen(
        adb_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    # Wait for receiver's READY banner so all listen sockets are bound before connecting
    ready_seen = False
    early_lines: list[str] = []
    assert recv_proc.stdout is not None
    while True:
        ln = recv_proc.stdout.readline()
        if not ln:
            break
        s_ln = ln.strip()
        if s_ln:
            early_lines.append(s_ln)
            print(f"[remote] {s_ln}")
        if s_ln.startswith("READY "):
            ready_seen = True
            break
    if not ready_seen:
        recv_proc.wait(timeout=5.0)
        print(f"[fastpush] ERROR: remote q4-fastrecv did not become READY (rc={recv_proc.returncode})", file=sys.stderr)
        return 1

    try:
        elapsed, local_sha = push_over_tcp(
            local_path, total_bytes, phone_ip, args.port, slices, verify_async=args.verify
        )
    except BaseException:
        recv_proc.terminate()
        try:
            rem_out, _ = recv_proc.communicate(timeout=5.0)
            if rem_out and rem_out.strip():
                for ln in rem_out.strip().splitlines():
                    print(f"[remote] {ln}", file=sys.stderr)
        except subprocess.TimeoutExpired:
            recv_proc.kill()
        raise

    rem_out, _ = recv_proc.communicate(timeout=30.0)
    if rem_out and rem_out.strip():
        for ln in rem_out.strip().splitlines():
            print(f"[remote] {ln}")

    if recv_proc.returncode != 0:
        print(f"[fastpush] ERROR: remote q4-fastrecv exited with rc={recv_proc.returncode}", file=sys.stderr)
        return 1

    mib_s = (total_bytes / (1024.0 * 1024.0)) / elapsed
    print(
        f"[fastpush] DONE -> {args.remote_path}: "
        f"{total_bytes} bytes in {elapsed:.3f} s ({mib_s:.2f} MB/s, {eff_streams} streams)"
    )

    if args.verify:
        local_sha = local_sha or sha256_file(local_path)
        rem_sha = remote_sha256(adb, chosen_serial, args.remote_path)
        if rem_sha != local_sha:
            print(f"[fastpush] SHA-256 MISMATCH: local={local_sha} remote={rem_sha}", file=sys.stderr)
            return 1
        print(f"[fastpush] SHA-256 VERIFIED: {local_sha}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
wifi_fast_push.py - Zero-dependency, resumable, SHA-256-verified fast LAN file
transfer tool for Redmagic 11 Pro (SM8850 / Android 16) + tools/q4_recv.c.

SPDX-License-Identifier: Apache-2.0

Bypasses Wireless ADB TLS (~5.16 MB/s) using parallel TCP streams:
  - push     : PC connects out to `q4_recv listen` over raw framed binary TCP
               (no inbound Windows Firewall rule required; works over LAN or
               `adb forward` over USB-C!).
  - serve    : PC serves whitelisted files over HTTP/1.1 Range with keep-alive
               and per-chunk `X-Q4-Chunk-SHA256` for `q4_recv pull` (or curl).
  - adb-push : Optional helper that pushes tiny `q4_recv_arm64` via ADB,
               starts `q4_recv listen`, streams files over raw LAN TCP (or
               `--mode forward` / `--mode pull`), verifies SHA-256, and stops
               the listener cleanly. Never calls `adb kill-server`.
  - selftest : Full local loopback test suite against a compiled `q4_recv` binary
               (FIPS KATs, pull/push 1 & 4 streams, 0-byte & unaligned files,
               crash-resume bitmap skip, corrupted-chunk retry, auth rejection,
               path-traversal rejection, and 64 MiB loopback speed check).
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import os
import queue
import re
import secrets
import shlex
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Q4FT_MAGIC = 0x54463451  # "Q4FT"
Q4FT_VERSION = 1

Q4FT_OP_INIT = 1
Q4FT_OP_CHUNK = 2
Q4FT_OP_FINISH = 3
Q4FT_OP_SHUTDOWN = 4

Q4FT_ST_OK = 0
Q4FT_ST_ALREADY = 1
Q4FT_ST_AUTH_FAIL = 2
Q4FT_ST_BAD_REQ = 3
Q4FT_ST_BAD_HASH = 4
Q4FT_ST_IO_ERR = 5
Q4FT_ST_INCOMPLETE = 6

ST_NAMES = {
    Q4FT_ST_OK: "OK",
    Q4FT_ST_ALREADY: "ALREADY_DONE",
    Q4FT_ST_AUTH_FAIL: "AUTH_FAIL",
    Q4FT_ST_BAD_REQ: "BAD_REQ",
    Q4FT_ST_BAD_HASH: "BAD_HASH",
    Q4FT_ST_IO_ERR: "IO_ERR",
    Q4FT_ST_INCOMPLETE: "INCOMPLETE",
}

Q4PART_MAGIC = 0x54503451  # "Q4PT"
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
IO_SLICE = 1 << 20  # 1 MiB


def detect_lan_ip() -> str:
    """Detect local LAN IPv4 address without sending packets."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def is_safe_basename(name: str) -> bool:
    if not name or len(name) > 255 or name in (".", ".."):
        return False
    if "/" in name or "\\" in name or ".." in name or "\x00" in name:
        return False
    return all(0x20 <= ord(c) < 0x7F for c in name)


def tune_socket(sock: socket.socket, buf_mb: int, timeout_s: float) -> None:
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    bsz = max(1, buf_mb) << 20
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, bsz)
        except OSError:
            pass
    if timeout_s > 0:
        sock.settimeout(timeout_s)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:], n - got)
        if r == 0:
            raise ConnectionError(f"EOF after {got}/{n} bytes")
        got += r
    return bytes(buf)


def sha256_file(path: Path, verbose: bool = True) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    t0 = time.monotonic()
    t_last = t0
    buf = bytearray(4 << 20)
    mv = memoryview(buf)
    with path.open("rb") as f:
        while True:
            r = f.readinto(buf)
            if not r:
                break
            h.update(mv[:r])
            done += r
            if verbose and total > (64 << 20):
                tn = time.monotonic()
                if tn - t_last >= 2.0:
                    mbps = done / (1048576.0 * max(tn - t0, 1e-6))
                    print(
                        f"  [sha256 {path.name}] {100.0 * done / total:5.1f}% ({mbps:.0f} MB/s)",
                        file=sys.stderr,
                    )
                    t_last = tn
    return h.hexdigest()


def parse_manifest_sha256(manifest_path: Optional[Path]) -> Dict[str, str]:
    """Parse exact single 64-hex SHA-256 entries from ARTIFACTS_MANIFEST.md or JSON."""
    out: Dict[str, str] = {}
    if not manifest_path or not manifest_path.is_file():
        return out
    text = manifest_path.read_text(encoding="utf-8", errors="replace")
    if manifest_path.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(v, str) and HEX64_RE.match(v):
                    out[os.path.basename(k)] = v.lower()
        return out
    # Markdown table row: | `filename` | ... | `64hex` | ...
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 5:
            continue
        name_m = re.match(r"^`([^`]+)`$", cols[0])
        if not name_m:
            continue
        fname = os.path.basename(name_m.group(1))
        for col in cols[1:]:
            sha_m = re.match(r"^`([0-9a-fA-F]{64})`$", col)
            if sha_m:
                out[fname] = sha_m.group(1).lower()
                break
    return out


def parse_cli_sha_map(items: List[str], manifest_path: Optional[Path]) -> Dict[str, str]:
    out = parse_manifest_sha256(manifest_path)
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            v = v.strip().lower()
            if not HEX64_RE.match(v):
                raise ValueError(f"Invalid SHA-256 for {k}: {v}")
            out[os.path.basename(k.strip())] = v
        else:
            v = item.strip().lower()
            if not HEX64_RE.match(v):
                raise ValueError(f"Invalid SHA-256 hex: {v}")
            out["*"] = v
    return out


def bmap_get(bm: bytes, idx: int) -> bool:
    return bool(bm[idx >> 3] & (1 << (idx & 7)))


# --------------------------------------------------------------------------- #
# Mode 1: HTTP/1.1 Range Server (`serve`)                                     #
# --------------------------------------------------------------------------- #


class FastFileEntry:
    def __init__(self, path: Path, sha256_hex: Optional[str] = None) -> None:
        self.path = path.resolve()
        self.name = path.name
        self.size = self.path.stat().st_size
        self.sha256 = sha256_hex.lower() if sha256_hex else None


class FastHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: Tuple[str, int],
        entries: Dict[str, FastFileEntry],
        token: str,
        sndbuf_mb: int = 4,
        quiet: bool = False,
        fault_once: Optional[Dict[Tuple[str, int], bool]] = None,
    ) -> None:
        self.entries = entries
        self.token = token
        self.sndbuf_mb = sndbuf_mb
        self.quiet = quiet
        self.fault_once = fault_once if fault_once is not None else {}
        self.fault_lock = threading.Lock()
        self.bytes_served = 0
        self.range_requests = 0
        self.stat_lock = threading.Lock()
        super().__init__(server_address, FastRangeHandler)

    def get_request(self) -> Tuple[socket.socket, Tuple[str, int]]:
        sock, addr = super().get_request()
        tune_socket(sock, self.sndbuf_mb, 60.0)
        return sock, addr


class FastRangeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: FastHTTPServer  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: object) -> None:
        if not self.server.quiet:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

    def _check_auth(self) -> bool:
        tok = self.server.token
        if not tok:
            return True
        got = self.headers.get("X-Q4-Token", "")
        if not hmac.compare_digest(got, tok):
            body = b"Forbidden\n"
            self.send_response(403)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return False
        return True

    def _resolve_entry(self) -> Optional[FastFileEntry]:
        parsed = urllib.parse.urlsplit(self.path)
        if not parsed.path.startswith("/files/"):
            return None
        name = urllib.parse.unquote(parsed.path[len("/files/") :])
        if not is_safe_basename(name):
            return None
        return self.server.entries.get(name)

    def do_HEAD(self) -> None:
        if not self._check_auth():
            return
        entry = self._resolve_entry()
        if entry is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(entry.size))
        self.send_header("Accept-Ranges", "bytes")
        if entry.sha256:
            self.send_header("X-Q4-SHA256", entry.sha256)
        self.end_headers()

    def do_GET(self) -> None:
        if not self._check_auth():
            return
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/manifest.json":
            payload = json.dumps(
                {
                    name: {"size": e.size, "sha256": e.sha256}
                    for name, e in self.server.entries.items()
                },
                indent=2,
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        entry = self._resolve_entry()
        if entry is None:
            body = b"Not Found\n"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        rng = self.headers.get("Range")
        start = 0
        end = entry.size - 1
        partial = False
        if rng:
            m = re.match(r"^bytes=(\d+)-(\d*)$", rng.strip())
            if not m:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{entry.size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else entry.size - 1
            if entry.size == 0 or start >= entry.size or end < start or end >= entry.size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{entry.size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            partial = True

        length = 0 if entry.size == 0 else (end - start + 1)

        # For chunked requests <= 64 MiB, read into RAM once, attach X-Q4-Chunk-SHA256,
        # and transmit in a single fast sendall().
        if length <= (64 << 20):
            with entry.path.open("rb") as f:
                if start:
                    f.seek(start)
                data = f.read(length)
            if len(data) != length:
                self.send_error(500, "Short read on source file")
                return
            chunk_sha = hashlib.sha256(data).hexdigest()

            # Optional single-shot corruption injection used only by `selftest`.
            if self.server.fault_once:
                key = (entry.name, start)
                with self.server.fault_lock:
                    if self.server.fault_once.pop(key, False) and length > 0:
                        ba = bytearray(data)
                        ba[length // 2] ^= 0x5A
                        data = bytes(ba)

            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{entry.size}")
            if entry.sha256:
                self.send_header("X-Q4-SHA256", entry.sha256)
            self.send_header("X-Q4-Chunk-SHA256", chunk_sha)
            self.end_headers()
            if length > 0:
                try:
                    self.connection.sendall(data)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
                    return
            with self.server.stat_lock:
                self.server.bytes_served += length
                self.server.range_requests += 1
            return

        # Large un-ranged full-file stream (e.g. curl fallback)
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{entry.size}")
        if entry.sha256:
            self.send_header("X-Q4-SHA256", entry.sha256)
        self.end_headers()
        rem = length
        buf = bytearray(4 << 20)
        mv = memoryview(buf)
        with entry.path.open("rb") as f:
            if start:
                f.seek(start)
            while rem > 0:
                want = min(rem, len(buf))
                r = f.readinto(mv[:want])
                if not r:
                    self.close_connection = True
                    return
                try:
                    self.connection.sendall(mv[:r])
                except (BrokenPipeError, ConnectionResetError, OSError):
                    self.close_connection = True
                    return
                rem -= r
        with self.server.stat_lock:
            self.server.bytes_served += length
            self.server.range_requests += 1


def cmd_serve(args: argparse.Namespace) -> int:
    sha_map = parse_cli_sha_map(args.sha256 or [], Path(args.manifest) if args.manifest else None)
    entries: Dict[str, FastFileEntry] = {}
    for fp in args.files:
        p = Path(fp)
        if not p.is_file():
            print(f"[err] file not found: {p}", file=sys.stderr)
            return 2
        if not is_safe_basename(p.name):
            print(f"[err] unsafe filename: {p.name}", file=sys.stderr)
            return 2
        if p.name in entries:
            print(f"[err] duplicate basename: {p.name}", file=sys.stderr)
            return 2
        s = sha_map.get(p.name) or (sha_map.get("*") if len(args.files) == 1 else None)
        if not s and args.compute_sha256:
            s = sha256_file(p, verbose=True)
        entries[p.name] = FastFileEntry(p, s)

    token = "" if args.no_auth else (args.token or secrets.token_hex(16))
    adv_ip = args.advertise_ip or detect_lan_ip()
    srv = FastHTTPServer(
        (args.bind, args.port),
        entries=entries,
        token=token,
        sndbuf_mb=args.sndbuf_mb,
        quiet=args.quiet,
    )
    actual_port = srv.server_address[1]
    print(f"[serve] listening on {args.bind}:{actual_port} (advertise {adv_ip}:{actual_port})")
    print(f"[serve] auth={'OFF' if not token else 'ON token=' + token}")
    print("[serve] Ready-to-run commands on phone:")
    for name, e in entries.items():
        tok_arg = f" --token {token}" if token else ""
        print(
            f"  /data/local/tmp/q4/q4_recv pull {adv_ip}:{actual_port} {name} "
            f"{args.dest_dir}/{name} --streams 4{tok_arg}"
        )
        if e.sha256:
            print(f"    # size={e.size:,} B  sha256={e.sha256}")
        else:
            print(f"    # size={e.size:,} B  (per-chunk SHA-256 active; pass --sha256 or --compute-sha256 for full check)")
    print("[serve] Ctrl-C to stop.", flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\n[serve] stopping.")
    finally:
        srv.server_close()
    return 0


# --------------------------------------------------------------------------- #
# Mode 2: Raw Framed Binary TCP Client (`push`)                               #
# --------------------------------------------------------------------------- #


def _send_frame(sock: socket.socket, op: int, payload: bytes) -> None:
    hdr = struct.pack("<IHHQ", Q4FT_MAGIC, Q4FT_VERSION, op, len(payload))
    sock.sendall(hdr)
    if payload:
        sock.sendall(payload)


def _recv_resp(sock: socket.socket) -> Tuple[int, bytes]:
    hdr = recv_exact(sock, 12)
    magic, status, extra_len = struct.unpack("<III", hdr)
    if magic != Q4FT_MAGIC:
        raise ProtocolError(f"Bad response magic: 0x{magic:08x}")
    if extra_len > (16 << 20):
        raise ProtocolError(f"Excessive response payload: {extra_len}")
    extra = recv_exact(sock, extra_len) if extra_len else b""
    return status, extra


class ProtocolError(RuntimeError):
    pass


def _connect(host: str, port: int, buf_mb: int, timeout_s: float) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=timeout_s)
    tune_socket(sock, buf_mb, timeout_s)
    return sock


def send_shutdown(host: str, port: int, token: str, timeout_s: float = 10.0) -> None:
    tb = token.encode("utf-8")
    with _connect(host, port, 1, timeout_s) as s:
        _send_frame(s, Q4FT_OP_SHUTDOWN, tb)
        st, _ = _recv_resp(s)
        if st != Q4FT_ST_OK:
            raise ProtocolError(f"SHUTDOWN failed: {ST_NAMES.get(st, st)}")


def push_single_file(
    host: str,
    port: int,
    path: Path,
    token: str = "",
    streams: int = 4,
    chunk_mb: int = 8,
    expected_sha256: Optional[str] = None,
    verify_full: bool = True,
    sndbuf_mb: int = 4,
    retries: int = 5,
    timeout_s: float = 60.0,
    quiet: bool = False,
    remote_name: Optional[str] = None,
    fault_chunk_once: Optional[int] = None,
) -> Dict[str, object]:
    name = remote_name or path.name
    if not is_safe_basename(name):
        raise ValueError(f"Unsafe remote filename: {name}")
    total_size = path.stat().st_size
    chunk_size = max(1, min(64, chunk_mb)) << 20
    tok_b = token.encode("utf-8")
    name_b = name.encode("utf-8")
    has_sha = 1 if expected_sha256 else 0
    sha_b = bytes.fromhex(expected_sha256) if expected_sha256 else (b"\x00" * 32)

    # 1. OP_INIT
    init_body = (
        struct.pack("<QII32sHH", total_size, chunk_size, has_sha, sha_b, len(tok_b), len(name_b))
        + tok_b
        + name_b
    )
    with _connect(host, port, sndbuf_mb, timeout_s) as cs:
        _send_frame(cs, Q4FT_OP_INIT, init_body)
        st, extra = _recv_resp(cs)
    if st == Q4FT_ST_ALREADY:
        if not quiet:
            print(f"[skip] {name} already verified on receiver ({total_size:,} B)")
        return {
            "name": name,
            "bytes": total_size,
            "net_bytes": 0,
            "resumed_chunks": 0,
            "status": "already_done",
            "sha256": expected_sha256 or "",
            "sec": 0.0,
            "mbps": 0.0,
        }
    if st != Q4FT_ST_OK:
        raise ProtocolError(f"INIT {name} failed: {ST_NAMES.get(st, st)}")

    num_chunks, done_chunks = struct.unpack_from("<II", extra, 0)
    bitmap = extra[8:]
    missing = [i for i in range(num_chunks) if not bmap_get(bitmap, i)]
    resumed_bytes = sum(
        min(chunk_size, total_size - i * chunk_size)
        for i in range(num_chunks)
        if bmap_get(bitmap, i)
    )
    if not quiet:
        print(
            f"[push] {name} -> {host}:{port} ({total_size:,} B, {num_chunks} chunks x {chunk_mb} MiB, "
            f"resumed {done_chunks} chunks / {resumed_bytes / 1048576.0:.1f} MiB, streams={streams})"
        )

    # 2. Parallel OP_CHUNK workers
    q: "queue.Queue[int]" = queue.Queue()
    for idx in missing:
        q.put(idx)

    stat_lock = threading.Lock()
    net_bytes = 0
    done_now = 0
    total_retries = 0
    fault_state = {"idx": fault_chunk_once}
    err_box: List[BaseException] = []
    stop_ev = threading.Event()
    t0 = time.monotonic()

    def worker() -> None:
        nonlocal net_bytes, done_now, total_retries
        sock: Optional[socket.socket] = None
        try:
            with path.open("rb") as f:
                while not stop_ev.is_set():
                    try:
                        idx = q.get_nowait()
                    except queue.Empty:
                        break
                    off = idx * chunk_size
                    clen = min(chunk_size, total_size - off)
                    f.seek(off)
                    data = f.read(clen)
                    if len(data) != clen:
                        raise IOError(f"Short read {path} @ {off}")
                    csha = hashlib.sha256(data).digest()
                    meta = (
                        struct.pack("<IIQ32sHH", idx, clen, off, csha, len(tok_b), len(name_b))
                        + tok_b
                        + name_b
                    )
                    fhdr = struct.pack(
                        "<IHHQ", Q4FT_MAGIC, Q4FT_VERSION, Q4FT_OP_CHUNK, len(meta) + clen
                    )

                    sent_ok = False
                    for attempt in range(retries + 1):
                        if stop_ev.is_set():
                            break
                        if attempt > 0:
                            with stat_lock:
                                total_retries += 1
                            time.sleep(0.15 * (2 ** min(attempt - 1, 4)))
                        try:
                            if sock is None:
                                sock = _connect(host, port, sndbuf_mb, timeout_s)
                            send_data = data
                            with stat_lock:
                                if fault_state["idx"] == idx:
                                    fault_state["idx"] = None
                                    ba = bytearray(data)
                                    ba[clen // 2] ^= 0xA5
                                    send_data = bytes(ba)
                            sock.sendall(fhdr)
                            sock.sendall(meta)
                            sock.sendall(send_data)
                            rst, _ = _recv_resp(sock)
                            if rst == Q4FT_ST_OK:
                                with stat_lock:
                                    net_bytes += clen
                                    done_now += 1
                                sent_ok = True
                                break
                            if rst == Q4FT_ST_BAD_HASH:
                                continue
                            raise ProtocolError(
                                f"CHUNK {name}#{idx} rejected: {ST_NAMES.get(rst, rst)}"
                            )
                        except (OSError, ConnectionError):
                            if sock is not None:
                                try:
                                    sock.close()
                                except OSError:
                                    pass
                                sock = None
                    if not sent_ok:
                        raise RuntimeError(f"Chunk {idx} failed after {retries} retries")
        except BaseException as exc:
            err_box.append(exc)
            stop_ev.set()
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    n_workers = min(max(1, streams), len(missing))
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()

    prev_b = 0
    prev_t = t0
    while any(t.is_alive() for t in threads):
        time.sleep(0.05)
        if not quiet:
            tn = time.monotonic()
            if tn - prev_t >= 1.5:
                with stat_lock:
                    nb = net_bytes
                    rt = total_retries
                inst = (nb - prev_b) / (1048576.0 * max(tn - prev_t, 1e-6))
                avg = nb / (1048576.0 * max(tn - t0, 1e-6))
                done_tot = min(total_size, resumed_bytes + nb)
                eta = ((total_size - done_tot) / 1048576.0) / avg if avg > 0.01 else 0.0
                pct = 100.0 * done_tot / total_size if total_size else 100.0
                print(
                    f"  [push] {pct:5.1f}%  {done_tot / 1048576.0:.1f}/{total_size / 1048576.0:.1f} MiB  "
                    f"inst={inst:.1f} avg={avg:.1f} MB/s  ETA={eta:.0f}s  ret={rt}",
                    flush=True,
                )
                prev_b = nb
                prev_t = tn

    for t in threads:
        t.join()
    dt = time.monotonic() - t0
    if err_box:
        raise err_box[0]

    mbps = (net_bytes / 1048576.0) / dt if dt > 1e-6 else 0.0
    if not quiet:
        print(
            f"[xfer] {name}: sent {net_bytes:,} B in {dt:.2f}s ({mbps:.1f} MB/s, retries={total_retries})"
        )

    # 3. OP_FINISH (longer timeout for full-file SHA-256 on 40+ GB files)
    fin_timeout = max(timeout_s, 600.0)
    fin_body = (
        struct.pack("<II32sHH", 1 if verify_full else 0, has_sha, sha_b, len(tok_b), len(name_b))
        + tok_b
        + name_b
    )
    with _connect(host, port, 1, fin_timeout) as fs:
        _send_frame(fs, Q4FT_OP_FINISH, fin_body)
        fst, fextra = _recv_resp(fs)
    got_sha = fextra[:32].hex() if len(fextra) >= 32 else ""
    if fst != Q4FT_ST_OK:
        raise ProtocolError(
            f"FINISH {name} failed: {ST_NAMES.get(fst, fst)} (remote sha256={got_sha})"
        )
    if verify_full and expected_sha256 and got_sha != expected_sha256.lower():
        raise ProtocolError(f"SHA-256 mismatch: expected {expected_sha256}, got {got_sha}")
    if not quiet:
        print(
            f"[OK] {name}: bytes={total_size:,} sha256={got_sha if verify_full else 'skipped'} "
            f"({mbps:.1f} MB/s)"
        )
    return {
        "name": name,
        "bytes": total_size,
        "net_bytes": net_bytes,
        "resumed_chunks": done_chunks,
        "retries": total_retries,
        "status": "ok",
        "sha256": got_sha if verify_full else "",
        "sec": dt,
        "mbps": mbps,
    }


def cmd_push(args: argparse.Namespace) -> int:
    sha_map = parse_cli_sha_map(args.sha256 or [], Path(args.manifest) if args.manifest else None)
    try:
        for fp in args.files:
            p = Path(fp)
            if not p.is_file():
                print(f"[err] file not found: {p}", file=sys.stderr)
                return 2
            s = sha_map.get(p.name) or (sha_map.get("*") if len(args.files) == 1 else None)
            if not s and args.compute_sha256:
                s = sha256_file(p, verbose=not args.quiet)
            push_single_file(
                host=args.host,
                port=args.port,
                path=p,
                token=args.token or "",
                streams=args.streams,
                chunk_mb=args.chunk_mb,
                expected_sha256=s,
                verify_full=not args.skip_final_sha,
                sndbuf_mb=args.sndbuf_mb,
                retries=args.retries,
                timeout_s=args.timeout_s,
                quiet=args.quiet,
            )
        if args.shutdown:
            send_shutdown(args.host, args.port, args.token or "")
            if not args.quiet:
                print("[push] listener shut down cleanly.")
    except BaseException as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- #
# Mode 3: Optional ADB Orchestrator (`adb-push`, explicit user invoke only)   #
# --------------------------------------------------------------------------- #


def _adb_cmd(adb: str, serial: Optional[str], *args: str) -> List[str]:
    cmd = [adb]
    if serial:
        cmd += ["-s", serial]
    cmd += list(args)
    return cmd


def _resolve_adb_serial(adb: str, serial: Optional[str]) -> str:
    if serial:
        return serial
    out = subprocess.check_output([adb, "devices"], text=True, timeout=10)
    devs = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            devs.append(parts[0])
    if len(devs) == 1:
        return devs[0]
    if not devs:
        # Hint from mdns without calling kill-server
        try:
            mdns = subprocess.check_output([adb, "mdns", "services"], text=True, timeout=5)
        except Exception:
            mdns = ""
        raise RuntimeError(
            "No connected ADB device found. Connect USB or run `adb connect <ip:port>`.\n" + mdns
        )
    raise RuntimeError(f"Multiple ADB devices connected ({devs}); pass --serial <id>.")


def _detect_phone_wifi_ip(adb: str, serial: str) -> str:
    # Prefer IP from tcp serial if it's IP:port
    m = re.match(r"^(\d+\.\d+\.\d+\.\d+):\d+$", serial)
    if m:
        return m.group(1)
    out = subprocess.check_output(
        _adb_cmd(adb, serial, "shell", "ip -o -4 addr show wlan0"), text=True, timeout=10
    )
    m2 = re.search(r"inet\s+(\d+\.\d+\.\d+\.\d+)/", out)
    if not m2:
        raise RuntimeError("Could not detect phone wlan0 IPv4; pass --phone-ip or --mode forward.")
    return m2.group(1)


def cmd_adb_push(args: argparse.Namespace) -> int:
    recv_bin = Path(args.recv_bin)
    if not recv_bin.is_file():
        print(f"[err] ARM64 receiver binary not found: {recv_bin}", file=sys.stderr)
        return 2
    serial = _resolve_adb_serial(args.adb, args.serial)
    remote_dir = args.dest_dir.rstrip("/")
    remote_bin = f"{remote_dir}/q4_recv"
    token = secrets.token_hex(16)
    sha_map = parse_cli_sha_map(args.sha256 or [], Path(args.manifest) if args.manifest else None)

    print(f"[adb] serial={serial} mode={args.mode} dest={remote_dir}")
    subprocess.check_call(_adb_cmd(args.adb, serial, "shell", f"mkdir -p {shlex.quote(remote_dir)}"))
    subprocess.check_call(_adb_cmd(args.adb, serial, "push", str(recv_bin), remote_bin))
    subprocess.check_call(_adb_cmd(args.adb, serial, "shell", f"chmod 755 {shlex.quote(remote_bin)}"))

    if args.mode == "pull":
        entries: Dict[str, FastFileEntry] = {}
        for fp in args.files:
            p = Path(fp)
            if not is_safe_basename(p.name):
                raise ValueError(f"Unsafe filename for remote pull: {p.name!r}")
            s = sha_map.get(p.name) or (sha_map.get("*") if len(args.files) == 1 else None)
            if not s and args.compute_sha256:
                s = sha256_file(p, verbose=True)
            entries[p.name] = FastFileEntry(p, s)
        adv_ip = args.advertise_ip or detect_lan_ip()
        srv = FastHTTPServer(("0.0.0.0", args.port), entries, token, sndbuf_mb=args.sndbuf_mb, quiet=True)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            for name in entries:
                cmd_parts = [
                    remote_bin,
                    "pull",
                    f"{adv_ip}:{port}",
                    name,
                    f"{remote_dir}/{name}",
                    "--streams",
                    str(int(args.streams)),
                    "--chunk-mb",
                    str(int(args.chunk_mb)),
                    "--token",
                    token,
                ]
                if args.direct:
                    cmd_parts.append("--direct")
                if args.skip_final_sha:
                    cmd_parts.append("--skip-final-sha")
                rcmd = " ".join(shlex.quote(part) for part in cmd_parts)
                subprocess.check_call(_adb_cmd(args.adb, serial, "shell", rcmd))
        finally:
            srv.shutdown()
            srv.server_close()
        return 0

    # push (LAN direct) or forward (USB-C / adb forward)
    bind_ip = "127.0.0.1" if args.mode == "forward" else "0.0.0.0"
    target_host = "127.0.0.1" if args.mode == "forward" else (args.phone_ip or _detect_phone_wifi_ip(args.adb, serial))
    listen_parts = [
        remote_bin,
        "listen",
        str(int(args.port)),
        remote_dir,
        "--bind",
        bind_ip,
        "--token",
        token,
    ]
    if args.direct:
        listen_parts.append("--direct")
    lcmd = _adb_cmd(
        args.adb,
        serial,
        "shell",
        " ".join(shlex.quote(part) for part in listen_parts),
    )
    proc = subprocess.Popen(lcmd, stdout=subprocess.PIPE, stderr=None, text=True)
    forwarded = False
    try:
        assert proc.stdout is not None
        ready_line = proc.stdout.readline().strip()
        if not ready_line.startswith("READY "):
            raise RuntimeError(f"q4_recv listen failed to start: {ready_line!r}")
        print(f"[adb] phone {ready_line}")
        if args.mode == "forward":
            subprocess.check_call(
                _adb_cmd(args.adb, serial, "forward", f"tcp:{args.port}", f"tcp:{args.port}")
            )
            forwarded = True
        for fp in args.files:
            p = Path(fp)
            s = sha_map.get(p.name) or (sha_map.get("*") if len(args.files) == 1 else None)
            if not s and args.compute_sha256:
                s = sha256_file(p, verbose=True)
            push_single_file(
                host=target_host,
                port=args.port,
                path=p,
                token=token,
                streams=args.streams,
                chunk_mb=args.chunk_mb,
                expected_sha256=s,
                verify_full=not args.skip_final_sha,
                sndbuf_mb=args.sndbuf_mb,
                retries=args.retries,
                timeout_s=args.timeout_s,
            )
        send_shutdown(target_host, args.port, token)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        if forwarded:
            subprocess.call(_adb_cmd(args.adb, serial, "forward", "--remove", f"tcp:{args.port}"))
    return 0


# --------------------------------------------------------------------------- #
# Mode 4: Local Loopback Self-Test (`selftest`)                               #
# --------------------------------------------------------------------------- #


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_deterministic_bytes(size: int, seed: bytes) -> bytes:
    """Fast pseudo-random non-trivial test payload."""
    if size == 0:
        return b""
    block = bytearray()
    ctr = 0
    # Generate 1 MiB unique block from SHA-256 CTR, then repeat with per-MiB XOR
    while len(block) < min(size, 1 << 20):
        block.extend(hashlib.sha256(seed + ctr.to_bytes(4, "little")).digest())
        ctr += 1
    base = bytes(block[: min(size, 1 << 20)])
    if size <= len(base):
        return base[:size]
    out = bytearray(size)
    pos = 0
    idx = 0
    while pos < size:
        take = min(len(base), size - pos)
        out[pos : pos + take] = base[:take]
        out[pos] ^= (idx * 37) & 0xFF
        out[pos + take - 1] ^= (idx * 73 + 11) & 0xFF
        pos += take
        idx += 1
    return bytes(out)


def cmd_selftest(args: argparse.Namespace) -> int:
    recv_bin = Path(args.recv_bin)
    if not recv_bin.is_file():
        print(f"[err] --recv-bin not found: {recv_bin}", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="q4_fastpush_test_"))
    try:
        src_dir = tmp / "src"
        dst_pull = tmp / "dst_pull"
        dst_push = tmp / "dst_push"
        src_dir.mkdir()
        dst_pull.mkdir()
        dst_push.mkdir()

        # 1. FIPS 180-4 SHA-256 KATs + path safety inside C binary
        out = subprocess.check_output([str(recv_bin), "selftest"], text=True).strip()
        assert "SELFTEST PASS" in out, out
        print(f"[1/9] C selftest: {out}")

        # Generate test files: unaligned 11.3 MiB + empty 0 B + 64 MiB bench
        f_unaligned = src_dir / "sample_unaligned.bin"
        unaligned_sz = 11 * (1 << 20) + 12345  # non-4KB multiple
        f_unaligned.write_bytes(_make_deterministic_bytes(unaligned_sz, b"q4-unaligned"))
        sha_unaligned = sha256_file(f_unaligned, verbose=False)

        f_empty = src_dir / "empty.bin"
        f_empty.write_bytes(b"")
        sha_empty = hashlib.sha256(b"").hexdigest()

        bench_mb = args.bench_mb
        f_bench = src_dir / "bench.bin"
        f_bench.write_bytes(_make_deterministic_bytes(bench_mb << 20, b"q4-bench"))
        sha_bench = sha256_file(f_bench, verbose=False)

        # Verify `q4_recv sha256` matches hashlib
        c_sha_out = subprocess.check_output([str(recv_bin), "sha256", str(f_unaligned)], text=True).strip()
        assert c_sha_out.split()[0] == sha_unaligned, c_sha_out
        print(f"[2/9] C sha256 match: {sha_unaligned[:16]}... PASS")

        # 2. HTTP/1.1 Range server + `q4_recv pull` tests
        token = secrets.token_hex(16)
        entries = {
            f_unaligned.name: FastFileEntry(f_unaligned, sha_unaligned),
            f_empty.name: FastFileEntry(f_empty, sha_empty),
            f_bench.name: FastFileEntry(f_bench, sha_bench),
        }
        # Inject 1-byte corruption on 1st fetch of chunk #2 (offset 2 MiB) for unaligned file
        fault_once = {(f_unaligned.name, 2 << 20): True}
        srv = FastHTTPServer(("127.0.0.1", 0), entries, token, sndbuf_mb=4, quiet=True, fault_once=fault_once)
        hport = srv.server_address[1]
        sth = threading.Thread(target=srv.serve_forever, daemon=True)
        sth.start()
        try:
            # 3. Wrong token rejected (HTTP 403)
            bad = subprocess.run(
                [str(recv_bin), "pull", f"127.0.0.1:{hport}", f_unaligned.name, str(dst_pull / "bad.bin"),
                 "--token", "wrongtoken", "--quiet"],
                capture_output=True, text=True,
            )
            assert bad.returncode != 0 and not (dst_pull / "bad.bin").exists()
            print("[3/9] pull auth-reject (wrong token): PASS")

            # 4. Pull 4-stream unaligned WITH injected single-chunk corruption + retry!
            dst1 = dst_pull / "s4.bin"
            p_out = subprocess.check_output(
                [str(recv_bin), "pull", f"127.0.0.1:{hport}", f_unaligned.name, str(dst1),
                 "--token", token, "--streams", "4", "--chunk-mb", "1", "--quiet"],
                text=True,
            ).strip()
            assert sha256_file(dst1, verbose=False) == sha_unaligned
            assert not (dst_pull / "s4.bin.q4part").exists()
            assert not (dst_pull / "s4.bin.q4tmp").exists()
            assert not fault_once, "fault injection was not triggered!"
            print(f"[4/9] pull 4-stream + corrupt-chunk auto-retry: PASS ({p_out.split()[-1][:23]}...)")

            # 5. Pull empty 0-byte file + already-verified skip
            dst_e = dst_pull / "empty.bin"
            subprocess.check_call(
                [str(recv_bin), "pull", f"127.0.0.1:{hport}", f_empty.name, str(dst_e),
                 "--token", token, "--streams", "4", "--quiet"],
                stdout=subprocess.DEVNULL,
            )
            assert dst_e.stat().st_size == 0
            # Re-pull s4.bin -> must skip with 0 range requests
            reqs_before = srv.range_requests
            subprocess.check_call(
                [str(recv_bin), "pull", f"127.0.0.1:{hport}", f_unaligned.name, str(dst1),
                 "--token", token, "--streams", "4", "--chunk-mb", "1", "--quiet"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            assert srv.range_requests == reqs_before
            print("[5/9] pull 0-byte + already-verified skip: PASS")

            # 6. Pull crash-resume test: pre-populate first 6 of 12 chunks in .q4tmp + .q4part
            dst_r = dst_pull / "resumed.bin"
            tmp_r = Path(str(dst_r) + ".q4tmp")
            part_r = Path(str(dst_r) + ".q4part")
            src_bytes = f_unaligned.read_bytes()
            csz = 1 << 20
            nchunks = (unaligned_sz + csz - 1) // csz  # 12
            partial_buf = bytearray(unaligned_sz)
            partial_buf[: 6 * csz] = src_bytes[: 6 * csz]
            tmp_r.write_bytes(partial_buf)
            bm = bytearray((nchunks + 7) // 8)
            for ci in range(6):
                bm[ci >> 3] |= 1 << (ci & 7)
            phdr = struct.pack(
                "<IIQIIII32s", Q4PART_MAGIC, 1, unaligned_sz, csz, nchunks, 1, 0,
                bytes.fromhex(sha_unaligned),
            )
            part_r.write_bytes(phdr + bytes(bm))
            reqs_before = srv.range_requests
            subprocess.check_call(
                [str(recv_bin), "pull", f"127.0.0.1:{hport}", f_unaligned.name, str(dst_r),
                 "--token", token, "--streams", "2", "--chunk-mb", "1", "--quiet"],
                stdout=subprocess.DEVNULL,
            )
            fetched_reqs = srv.range_requests - reqs_before
            assert fetched_reqs == nchunks - 6, f"expected {nchunks - 6} chunks fetched, got {fetched_reqs}"
            assert sha256_file(dst_r, verbose=False) == sha_unaligned
            print(f"[6/9] pull crash-resume (skipped 6/{nchunks}, fetched {fetched_reqs}): PASS")

            # 7. Pull loopback throughput benchmark
            dst_b = dst_pull / "bench.bin"
            tb0 = time.monotonic()
            b_out = subprocess.check_output(
                [str(recv_bin), "pull", f"127.0.0.1:{hport}", f_bench.name, str(dst_b),
                 "--token", token, "--streams", "4", "--chunk-mb", "4", "--quiet"],
                text=True,
            ).strip()
            tb_dt = time.monotonic() - tb0
            assert sha256_file(dst_b, verbose=False) == sha_bench
            print(f"[7/9] pull {bench_mb} MiB loopback (4 streams): PASS ({b_out}, wall={tb_dt:.3f}s)")
        finally:
            srv.shutdown()
            srv.server_close()

        # 8. Raw binary TCP `q4_recv listen` + `push` tests (auth, traversal, fault-retry, resume, already-done, bench)
        lport = _pick_free_port()
        lproc = subprocess.Popen(
            [str(recv_bin), "listen", str(lport), str(dst_push), "--bind", "127.0.0.1",
             "--token", token, "--quiet"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert lproc.stdout is not None
            rline = lproc.stdout.readline().strip()
            assert rline.startswith("READY "), rline

            # Wrong token rejection
            try:
                push_single_file("127.0.0.1", lport, f_unaligned, token="bad", quiet=True)
                raise AssertionError("expected auth failure")
            except ProtocolError as e:
                assert "AUTH_FAIL" in str(e), str(e)

            # Raw path-traversal rejection sent directly on wire
            evil_name = b"../evil.bin"
            tb = token.encode("utf-8")
            evil_init = struct.pack("<QII32sHH", 16, 1 << 20, 0, b"\x00" * 32, len(tb), len(evil_name)) + tb + evil_name
            with _connect("127.0.0.1", lport, 1, 5.0) as es:
                _send_frame(es, Q4FT_OP_INIT, evil_init)
                est, _ = _recv_resp(es)
                assert est == Q4FT_ST_BAD_REQ, est

            # Pre-seed half-completed resume state for unaligned file in dst_push
            p_dst = dst_push / f_unaligned.name
            csz = 1 << 20
            nchunks = (unaligned_sz + csz - 1) // csz
            partial_buf = bytearray(unaligned_sz)
            partial_buf[: 5 * csz] = f_unaligned.read_bytes()[: 5 * csz]
            Path(str(p_dst) + ".q4tmp").write_bytes(partial_buf)
            bm = bytearray((nchunks + 7) // 8)
            for ci in range(5):
                bm[ci >> 3] |= 1 << (ci & 7)
            phdr = struct.pack(
                "<IIQIIII32s", Q4PART_MAGIC, 1, unaligned_sz, csz, nchunks, 1, 0,
                bytes.fromhex(sha_unaligned),
            )
            Path(str(p_dst) + ".q4part").write_bytes(phdr + bytes(bm))

            res = push_single_file(
                "127.0.0.1", lport, f_unaligned, token=token, streams=4, chunk_mb=1,
                expected_sha256=sha_unaligned, quiet=True, fault_chunk_once=7,
            )
            assert res["resumed_chunks"] == 5, res
            assert res["retries"] == 1, res
            assert res["net_bytes"] == unaligned_sz - 5 * csz, res
            assert sha256_file(p_dst, verbose=False) == sha_unaligned

            # Re-push must return already_done with 0 net bytes
            res2 = push_single_file(
                "127.0.0.1", lport, f_unaligned, token=token, streams=4, chunk_mb=1,
                expected_sha256=sha_unaligned, quiet=True,
            )
            assert res2["status"] == "already_done" and res2["net_bytes"] == 0, res2

            # Empty file push
            res_e = push_single_file(
                "127.0.0.1", lport, f_empty, token=token, streams=4, chunk_mb=1,
                expected_sha256=sha_empty, quiet=True,
            )
            assert res_e["status"] == "ok" and (dst_push / f_empty.name).stat().st_size == 0
            print(
                f"[8/9] push auth/traversal/resume(5/{nchunks})/corrupt-retry/skip/0-byte: PASS"
            )

            # 9. Push loopback throughput benchmark + clean OP_SHUTDOWN
            rb = push_single_file(
                "127.0.0.1", lport, f_bench, token=token, streams=4, chunk_mb=4,
                expected_sha256=sha_bench, quiet=True,
            )
            assert sha256_file(dst_push / f_bench.name, verbose=False) == sha_bench
            send_shutdown("127.0.0.1", lport, token)
            rc = lproc.wait(timeout=5)
            assert rc == 0, f"listener exited {rc}"
            print(
                f"[9/9] push {bench_mb} MiB loopback (4 streams): PASS "
                f"(xfer={rb['sec']:.3f}s, {rb['mbps']:.1f} MB/s, clean shutdown rc=0)"
            )
        finally:
            if lproc.poll() is None:
                lproc.kill()
                lproc.wait(timeout=5)

        print("ALL 9/9 LOOPBACK SELFTESTS PASSED.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    default_manifest = script_dir.parent / "models" / "meta" / "ARTIFACTS_MANIFEST.md"
    default_arm64 = script_dir / "q4_recv_arm64"

    p = argparse.ArgumentParser(
        description="Fast zero-dependency resumable LAN file transfer for q4_recv."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="Serve whitelisted files over HTTP/1.1 Range for `q4_recv pull`.")
    sp.add_argument("files", nargs="+", help="Explicit file paths to serve.")
    sp.add_argument("--bind", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=19400)
    sp.add_argument("--advertise-ip", default="", help="LAN IP printed in sample commands.")
    sp.add_argument("--dest-dir", default="/data/local/tmp/q4")
    sp.add_argument("--token", default="", help="Auth token (random 128-bit hex if omitted).")
    sp.add_argument("--no-auth", action="store_true", help="Disable X-Q4-Token check.")
    sp.add_argument("--sha256", action="append", help="Pre-verified SHA-256 (`name=hex` or `hex`).")
    sp.add_argument("--manifest", default=str(default_manifest) if default_manifest.is_file() else "")
    sp.add_argument("--compute-sha256", action="store_true", help="Compute full SHA-256 before serving.")
    sp.add_argument("--sndbuf-mb", type=int, default=4)
    sp.add_argument("--quiet", action="store_true")
    sp.set_defaults(func=cmd_serve)

    pp = sub.add_parser("push", help="Push files to `q4_recv listen` over raw framed binary TCP.")
    pp.add_argument("files", nargs="+", help="Local files to push.")
    pp.add_argument("--host", required=True, help="Receiver IP/hostname (e.g. phone Wi-Fi IP or 127.0.0.1).")
    pp.add_argument("--port", type=int, default=19400)
    pp.add_argument("--token", default="")
    pp.add_argument("--streams", type=int, default=4)
    pp.add_argument("--chunk-mb", type=int, default=8)
    pp.add_argument("--sndbuf-mb", type=int, default=4)
    pp.add_argument("--retries", type=int, default=5)
    pp.add_argument("--timeout-s", type=float, default=60.0)
    pp.add_argument("--sha256", action="append", help="Pre-verified SHA-256 (`name=hex` or `hex`).")
    pp.add_argument("--manifest", default=str(default_manifest) if default_manifest.is_file() else "")
    pp.add_argument("--compute-sha256", action="store_true", help="Compute local SHA-256 before pushing.")
    pp.add_argument("--skip-final-sha", action="store_true", help="Rely on per-chunk SHA-256 only.")
    pp.add_argument("--shutdown", action="store_true", help="Stop remote `q4_recv listen` when done.")
    pp.add_argument("--quiet", action="store_true")
    pp.set_defaults(func=cmd_push)

    ap = sub.add_parser("adb-push", help="Bootstrap q4_recv_arm64 via ADB and transfer over fast LAN TCP.")
    ap.add_argument("files", nargs="+", help="Local files to transfer.")
    ap.add_argument("--mode", choices=("push", "pull", "forward"), default="push")
    ap.add_argument("--adb", default="adb")
    ap.add_argument("--serial", default="", help="ADB serial (auto-detected if single device).")
    ap.add_argument("--phone-ip", default="", help="Override phone Wi-Fi IP for push mode.")
    ap.add_argument("--advertise-ip", default="", help="Override PC LAN IP for pull mode.")
    ap.add_argument("--port", type=int, default=19400)
    ap.add_argument("--dest-dir", default="/data/local/tmp/q4")
    ap.add_argument("--recv-bin", default=str(default_arm64))
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--sndbuf-mb", type=int, default=4)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--timeout-s", type=float, default=60.0)
    ap.add_argument("--sha256", action="append")
    ap.add_argument("--manifest", default=str(default_manifest) if default_manifest.is_file() else "")
    ap.add_argument("--compute-sha256", action="store_true")
    ap.add_argument("--direct", action="store_true", help="Enable O_DIRECT on phone receiver.")
    ap.add_argument("--skip-final-sha", action="store_true")
    ap.set_defaults(func=cmd_adb_push)

    tp = sub.add_parser("selftest", help="Run 9-part local loopback verification against q4_recv.")
    tp.add_argument("--recv-bin", required=True, help="Path to native host-runnable q4_recv binary.")
    tp.add_argument("--bench-mb", type=int, default=64)
    tp.set_defaults(func=cmd_selftest)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

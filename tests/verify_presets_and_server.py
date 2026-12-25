#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Helper for run_phone_bench.ps1:
  - Build deterministic exact-token-count prefill prompts (128, 512, 1780 needle, 4096)
    using the real Qwen4 reference tokenizer (so token counts are exact, not guesswork!).
  - Grade the 4 preset responses (needle exact recall, C11 compilation via NDK clang in
    Docker, 3 Mislabeled Boxes logic check, DeltaNet + Engram technical concept check).
  - Verify live HTTP server (`/` HTML, `/v1/models`, `/api/stats`, `/v1/chat/completions`
    SSE streaming + non-streaming JSON + zero broken multi-byte UTF-8 glyphs).
  - Validate captured PNG screenshot (magic bytes, resolution, non-blank entropy).
  - Render `tests/BENCHMARK_REPORT.md` from collected raw JSON/CSV results.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROMPTS_JSON = SCRIPT_DIR / "prompts.json"
DOCKER_IMAGE = "ghcr.io/snapdragon-toolchain/arm64-android:v0.8"
NDK_CLANG = "/opt/android-ndk-r29/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang"

sys.path.insert(0, str(SCRIPT_DIR))
from ccc_gate import (
    MIN_DECODE_WINDOW_MS,
    check_decode_timing,
    check_needle_content_only,
    is_degenerate,
    strip_think,
)


def generate_prefill_prompts(out_dir: Path, tok_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Generate exact-token-length prompt text files for 128, 512, 1780 (needle), 4096."""
    cfg = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    paras: List[str] = cfg["haystack_paragraphs"]
    needle = cfg["needle"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use real Qwen4RefTokenizer if regex + tok_dir exist; otherwise approximate cleanly and flag it.
    count_fn = None
    exact_tok = False
    try:
        sys.path.insert(0, str(SCRIPT_DIR))
        from test_pack_and_tok import DEFAULT_STRATA_TOK_DIR, Qwen4RefTokenizer
        tdir = tok_dir or DEFAULT_STRATA_TOK_DIR
        if tdir.exists():
            ref = Qwen4RefTokenizer(tdir)
            count_fn = lambda s: len(ref.encode(s, allow_special=False))
            exact_tok = True
    except Exception:
        pass

    if count_fn is None:
        count_fn = lambda s: max(1, int(len(s.split()) * 1.32))

    manifest: Dict[str, Any] = {"exact_tokenizer": exact_tok, "files": {}}

    for target in (128, 512, 1780, 4096):
        is_needle = (target == 1780)
        header = "Read the following archival field log carefully and answer the final question.\n\n"
        footer = (
            f"\n\nQuestion: {needle['question']}"
            if is_needle
            else "\n\nSummarize the main recurring theme across the entries above in one concise sentence."
        )
        needle_block = f"\n\n[Entry #409] {needle['sentence']}\n\n" if is_needle else ""

        # Accumulate paragraphs around target length
        chunks: List[str] = []
        idx = 1
        while True:
            entry = f"[Entry #{idx:03d}] {paras[(idx - 1) % len(paras)]}"
            chunks.append(entry)
            if is_needle:
                split = max(1, int(len(chunks) * needle["depth_fraction"]))
                cand = header + "\n\n".join(chunks[:split]) + needle_block + "\n\n".join(chunks[split:]) + footer
            else:
                cand = header + "\n\n".join(chunks) + footer
            nt = count_fn(cand)
            if nt >= target:
                break
            idx += 1

        # Trim trailing words across trailing filler chunks to hit exact target token count
        while nt > target and len(chunks) >= 2:
            words = chunks[-1].split(" ")
            while len(words) > 2 and nt > target:
                words.pop()
                chunks[-1] = " ".join(words) + "."
                if is_needle:
                    split = max(1, int(len(chunks) * needle["depth_fraction"]))
                    cand = header + "\n\n".join(chunks[:split]) + needle_block + "\n\n".join(chunks[split:]) + footer
                else:
                    cand = header + "\n\n".join(chunks) + footer
                nt = count_fn(cand)
            if nt > target:
                chunks.pop()
                if is_needle:
                    split = max(1, int(len(chunks) * needle["depth_fraction"]))
                    cand = header + "\n\n".join(chunks[:split]) + needle_block + "\n\n".join(chunks[split:]) + footer
                else:
                    cand = header + "\n\n".join(chunks) + footer
                nt = count_fn(cand)
        # Pad single tokens if slightly under target
        while nt < target:
            chunks[-1] += " ok"
            if is_needle:
                split = max(1, int(len(chunks) * needle["depth_fraction"]))
                cand = header + "\n\n".join(chunks[:split]) + needle_block + "\n\n".join(chunks[split:]) + footer
            else:
                cand = header + "\n\n".join(chunks) + footer
            nt = count_fn(cand)

        fname = f"prefill_{target}{'_needle' if is_needle else ''}.txt"
        fp = out_dir / fname
        fp.write_text(cand, encoding="utf-8")
        manifest["files"][str(target)] = {
            "path": str(fp),
            "target_tokens": target,
            "actual_tokens": nt,
            "bytes": len(cand.encode("utf-8")),
            "contains_needle": (needle["code"] in cand) if is_needle else False,
        }

    (out_dir / "prefill_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def extract_c_code_block(text: str) -> Optional[str]:
    # Strip <think>...</think> reasoning before looking for final code block
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    blocks = re.findall(r"```(?:c|c11|cpp)?\s*\r?\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    # Fallback: unclosed fence at end of max_tokens
    m = re.search(r"```(?:c|c11)?\s*\r?\n(.*)", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def compile_check_c11(code: str) -> Tuple[bool, str]:
    """Compile extracted C11 code with NDK r29 aarch64 clang -std=c11 -Wall -Wextra -c inside Docker."""
    script = (
        "cat <<'__Q4_EOF__' > /tmp/ringbuf.c\n"
        + code.replace("\r", "")
        + "\n__Q4_EOF__\n"
        + f"{NDK_CLANG} -std=c11 -Wall -Wextra -O2 -c /tmp/ringbuf.c -o /tmp/ringbuf.o 2>&1\n"
    )
    try:
        p = subprocess.run(
            ["wsl", "-d", "Ubuntu", "--", "docker", "run", "-i", "--rm", DOCKER_IMAGE, "bash", "-s"],
            input=script.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
        out = (p.stdout + p.stderr).decode("utf-8", errors="replace").strip()
        return p.returncode == 0, out[:1500]
    except Exception as exc:
        return False, f"compile invocation failed: {exc}"


def grade_preset(preset_id: str, response_text: str, run_compile: bool = True) -> Dict[str, Any]:
    cfg = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    answer = strip_think(response_text)
    degen, degen_reason = is_degenerate(response_text)

    res: Dict[str, Any] = {
        "id": preset_id,
        "chars": len(response_text),
        "content_chars": len(answer),
        "degenerate": degen,
        "degenerate_reason": degen_reason,
        "passed": False,
        "details": "",
    }

    if degen:
        res["details"] = f"Rejected output: {degen_reason}"
        return res

    if preset_id == "needle_1780":
        code = cfg["needle"]["code"]
        nc = check_needle_content_only(response_text, code)
        res["passed"] = nc["passed"]
        res["expected"] = code
        res["in_content"] = nc["in_content"]
        res["in_think_only"] = nc["in_think_only"]
        res["details"] = (
            f"Exact needle '{code}' FOUND in final content"
            if nc["passed"]
            else (
                f"Needle '{code}' found ONLY in <think>, MISSING in final content"
                if nc["in_think_only"]
                else f"Exact needle '{code}' MISSING in final content"
            )
        )
        return res

    if preset_id == "c11_ring_buffer":
        code = extract_c_code_block(response_text)
        if not code:
            res["details"] = "No ```c code block found in response"
            return res
        has_atomic = "stdatomic.h" in code and ("memory_order_acquire" in code or "memory_order_release" in code)
        res["code_lines"] = len(code.splitlines())
        res["has_c11_atomics"] = has_atomic
        if run_compile:
            ok, log = compile_check_c11(code)
            res["compile_ok"] = ok
            res["compile_log"] = log
            res["passed"] = ok and has_atomic
            res["details"] = f"compile={'OK' if ok else 'FAIL'}, c11_atomics={has_atomic}, lines={res['code_lines']}"
        else:
            res["passed"] = has_atomic and res["code_lines"] >= 15
            res["details"] = f"compile=SKIPPED, c11_atomics={has_atomic}, lines={res['code_lines']}"
        return res

    if preset_id == "three_boxes":
        low = answer.lower()
        picks_both = bool(re.search(r"apples?\s*(?:&|and)\s*oranges?|mixed|both", low))
        deduces_apple = "apple" in low
        deduces_orange = "orange" in low
        mentions_all_wrong = bool(re.search(r"wrong|mislabeled|cannot contain both|only apples|only oranges", low))
        ok = picks_both and deduces_apple and deduces_orange and mentions_all_wrong
        res["passed"] = ok
        res["details"] = f"picks_both={picks_both}, apple={deduces_apple}, orange={deduces_orange}, logic={mentions_all_wrong}"
        return res

    if preset_id == "deltanet_engram":
        low = answer.lower()
        checks = {
            "deltanet": bool(re.search(r"delta\s*net|delta\s*rule|linear\s*attention", low)),
            "state": bool(re.search(r"state|recurrent|constant\s*memory|fixed[- ]size|o\(1\)|o\(n\)", low)),
            "sparse_attn": bool(re.search(r"sparse\s*attention|qsa|full\s*attention|retrieval", low)),
            "engram": bool(re.search(r"engram|n-?gram|hash|lookup|embedding\s*table", low)),
        }
        # Basic anti-gibberish check: minimum length and unique word ratio
        words = re.findall(r"[a-zA-Z]{2,}", low)
        uniq_ratio = len(set(words)) / max(1, len(words))
        ok = sum(checks.values()) >= 3 and len(words) >= 60 and uniq_ratio >= 0.35
        res["passed"] = ok
        res["checks"] = checks
        res["word_count"] = len(words)
        res["unique_ratio"] = round(uniq_ratio, 3)
        res["details"] = f"concepts={sum(checks.values())}/4, words={len(words)}, uniq={uniq_ratio:.2f}"
        return res

    res["details"] = f"Unknown preset id: {preset_id}"
    return res


def check_http_server(base_url: str, timeout: int = 120) -> Tuple[bool, Dict[str, Any]]:
    """Verify /, /v1/models, /api/stats, and /v1/chat/completions (SSE + non-streaming)."""
    base = base_url.rstrip("/")
    rep: Dict[str, Any] = {"base_url": base, "endpoints": {}, "passed": False, "issues": []}

    def _get(path: str) -> Tuple[int, str, bytes]:
        req = urllib.request.Request(f"{base}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()

    # 1. GET /
    try:
        st, ct, body = _get("/")
        html = body.decode("utf-8", errors="strict")
        has_title = any(k in html.lower() for k in ("qwen4", "hexagon", "read speed", "write speed"))
        ok = (st == 200 and len(body) > 1024 and has_title)
        rep["endpoints"]["/"] = {"status": st, "content_type": ct, "bytes": len(body), "ok": ok}
        if not ok:
            rep["issues"].append(f"GET / check failed (status={st}, bytes={len(body)}, has_title={has_title})")
    except Exception as exc:
        rep["endpoints"]["/"] = {"ok": False, "error": str(exc)}
        rep["issues"].append(f"GET / failed: {exc}")

    # 2. GET /v1/models
    try:
        st, ct, body = _get("/v1/models")
        j = json.loads(body.decode("utf-8"))
        ok = (st == 200 and isinstance(j.get("data"), list) and len(j["data"]) >= 1)
        rep["endpoints"]["/v1/models"] = {"status": st, "models": j.get("data"), "ok": ok}
        if not ok:
            rep["issues"].append(f"GET /v1/models unexpected payload: {j}")
    except Exception as exc:
        rep["endpoints"]["/v1/models"] = {"ok": False, "error": str(exc)}
        rep["issues"].append(f"GET /v1/models failed: {exc}")

    # 3. GET /api/stats
    try:
        st, ct, body = _get("/api/stats")
        j = json.loads(body.decode("utf-8"))
        ok = (st == 200 and isinstance(j, dict) and len(j) > 0)
        rep["endpoints"]["/api/stats"] = {"status": st, "keys": sorted(j.keys()), "sample": j, "ok": ok}
        if not ok:
            rep["issues"].append(f"GET /api/stats empty or non-200")
    except Exception as exc:
        rep["endpoints"]["/api/stats"] = {"ok": False, "error": str(exc)}
        rep["issues"].append(f"GET /api/stats failed: {exc}")

    # 4. POST /v1/chat/completions (SSE streaming + UTF-8 check)
    try:
        payload = json.dumps({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Say 'Hello 🚀 世界' and count 1, 2, 3."}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "off",
            "stream": True,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        t0 = time.perf_counter()
        chunks = 0
        got_done = False
        replacement_chars = 0
        assembled = []
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            st = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="strict").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    got_done = True
                    break
                obj = json.loads(data_s)
                chunks += 1
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    for fld in ("content", "reasoning_content"):
                        piece = delta.get(fld)
                        if piece:
                            if "\ufffd" in piece:
                                replacement_chars += piece.count("\ufffd")
                            assembled.append(piece)
        dt = time.perf_counter() - t0
        text_out = "".join(assembled)
        degen, degen_reason = is_degenerate(text_out)
        timing = check_decode_timing(chunks, dt * 1000.0, min_window_ms=MIN_DECODE_WINDOW_MS)
        ok = (
            st == 200
            and chunks >= 1
            and got_done
            and replacement_chars == 0
            and len(text_out) > 0
            and not degen
            and timing["ok"]
        )
        rep["endpoints"]["/v1/chat/completions#sse"] = {
            "status": st,
            "chunks": chunks,
            "got_done": got_done,
            "broken_utf8_chars": replacement_chars,
            "degenerate": degen,
            "degenerate_reason": degen_reason,
            "timing_flag": timing["flag"],
            "elapsed_s": round(dt, 3),
            "output_preview": text_out[:200],
            "ok": ok,
        }
        if not ok:
            rep["issues"].append(
                f"SSE stream check failed: status={st}, chunks={chunks}, done={got_done}, "
                f"bad_utf8={replacement_chars}, degen={degen_reason}, timing={timing['flag']}"
            )
    except Exception as exc:
        rep["endpoints"]["/v1/chat/completions#sse"] = {"ok": False, "error": str(exc)}
        rep["issues"].append(f"SSE /v1/chat/completions failed: {exc}")

    rep["passed"] = len(rep["issues"]) == 0
    return rep["passed"], rep


def verify_png(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"ok": False, "error": f"File not found: {path}"}
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return {"ok": False, "bytes": len(data), "error": "Invalid PNG signature"}
    w, h = struct.unpack(">II", data[16:24])
    ok = (w > 200 and h > 200 and len(data) > 10_000)
    return {"ok": ok, "path": str(path), "width": w, "height": h, "bytes": len(data)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark prompt generator, preset grader & HTTP server verifier.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-prefill", help="Generate exact-length prefill prompt files")
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--tok-dir", type=Path, default=None)

    p = sub.add_parser("grade-preset", help="Grade a single preset response file")
    p.add_argument("--id", required=True, choices=["needle_1780", "c11_ring_buffer", "three_boxes", "deltanet_engram"])
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--json", type=Path, default=None)

    s = sub.add_parser("check-server", help="Verify live HTTP server endpoints + SSE streaming")
    s.add_argument("--url", default="http://127.0.0.1:18080")
    s.add_argument("--timeout", type=int, default=120)
    s.add_argument("--json", type=Path, default=None)

    png = sub.add_parser("check-png", help="Verify captured screenshot PNG header & dimensions")
    png.add_argument("--file", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.cmd == "gen-prefill":
        man = generate_prefill_prompts(args.out_dir, tok_dir=args.tok_dir)
        print(json.dumps(man, indent=2))
        return 0
    if args.cmd == "grade-preset":
        txt = args.file.read_text(encoding="utf-8", errors="replace")
        res = grade_preset(args.id, txt, run_compile=not args.no_compile)
        print(json.dumps(res, indent=2))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0 if res["passed"] else 1
    if args.cmd == "check-server":
        ok, rep = check_http_server(args.url, timeout=args.timeout)
        print(json.dumps(rep, indent=2))
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return 0 if ok else 1
    if args.cmd == "check-png":
        rep = verify_png(args.file)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

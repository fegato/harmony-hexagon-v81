#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server (vLLM, SGLang, llama.cpp server,
TabbyAPI, MLX-LM server, Harmony q4-npu --serve, etc.). Standard library only.

  python3 bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6] [--run-id ID]
  python3 bench.py show [ledger.jsonl]

Patched from sybil-solutions/inference-optimisation-skill (MIT, fda968e) with:
  - PR #9:  MIN_DECODE_WINDOW (50 ms) COALESCED guard, degenerate() character-alphabet check
            (catches '!!!!' floods invisible to word-based looping()), IMPLAUSIBLE cap.
  - PR #11: 4-probe linear tokenizer prompt-sizing calibration (tokens_per_word).
  - PR #14: Arabic Tatweel/diacritic + CJK character-shingle loop normalization.
  - PR #16: Optional `api_key_env` Bearer auth header (never logged).
  - PR #26: on_ac() ignores peripheral batteries (scope=Device, type=Battery) and only fails
            when require_ac is enabled.
  - PR #28: Natural-stop prompts (no output cap by default; requires finish_reason == "stop"
            and server usage), needles checked in final `content` ONLY (not reasoning_content),
            and non-zero exit code on failed runs.
"""
import glob
import json
import os
import random
import re
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_DECODE_WINDOW = 0.05  # seconds; below this a decode rate is unmeasurable (PR #9)

PROMPTS = [  # fixed panel: acceptance and speed depend on content, so never randomise these
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()

SIZING = [1.6, 0.0]  # prompt_tokens ~= SIZING[0] * words + SIZING[1]; fitted by calibrate() (PR #11)
_AR_DIACRITICS = re.compile(r"[\u0640\u064B-\u065F\u0670]")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8000").rstrip("/")
        self.headers = {}
        env_key = cfg.get("api_key_env")
        if env_key:
            val = os.environ.get(env_key, "").strip()
            if not val:
                sys.exit(f"api_key_env={env_key} is unset or empty")
            self.headers["Authorization"] = f"Bearer {val}"

    def get(self, path, timeout=5):
        req = urllib.request.Request(self.base + path, headers=self.headers)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self):
        try:
            return bool(self.get("/v1/models").get("data"))
        except Exception:
            return False

    def chat(self, prompt, max_tokens=None, temperature=None, timeout=7200, require_natural_stop=True):
        """Stream one chat completion. Returns ttft, decode tok/s, usage, finish_reason, answer."""
        body = {
            "model": self.cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        body.update(self.cfg.get("extra_body", {}))
        if require_natural_stop:
            for key in ("max_tokens", "max_completion_tokens", "max_new_tokens"):
                if key in body:
                    raise ValueError(f"{key} caps benchmark output (PR #28)")
        hdrs = {"Content-Type": "application/json", **self.headers}
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=hdrs
        )
        t0 = time.monotonic()
        t_first = None
        text = []
        answer = []
        usage = {}
        finish_reason = None
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    finish_reason = ch.get("finish_reason") or finish_reason
                    d = ch.get("delta") or {}
                    content = d.get("content") or ""
                    piece = content + (d.get("reasoning_content") or d.get("reasoning") or "")
                    if piece:
                        if t_first is None:
                            t_first = time.monotonic()
                        text.append(piece)
                    if content:
                        answer.append(content)
        t_end = time.monotonic()
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if t_first is None:
            t_first = t_end
        window = t_end - t_first
        coalesced = bool(ct and ct > 1 and window < MIN_DECODE_WINDOW)
        decode = (ct - 1) / window if ct and ct > 1 and not coalesced else None
        return {
            "ttft": t_first - t0,
            "decode": decode,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "finish_reason": finish_reason,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "text": "".join(text),
            "answer": "".join(answer),
            "decode_window": window,
            "coalesced": coalesced,
        }


def degenerate(text, min_chars=16, dominant=0.85):
    """Character-alphabet degenerate check (PR #9): catches '!' x 64 floods invisible to word n-grams."""
    compact = "".join(ch for ch in text if not ch.isspace())
    if len(compact) < min_chars:
        return False
    distinct = len(set(compact))
    if distinct <= 2:
        return True
    top = max(compact.count(ch) for ch in set(compact))
    return (top / len(compact)) >= dominant


def looping(text, n=8, thresh=0.5):
    """Degenerate-output flag: word n-gram repeat ratio (PR #14 normalized) + CJK char-shingle check."""
    norm = _AR_DIACRITICS.sub("", text)
    w = norm.split()
    grams = [tuple(w[i : i + n]) for i in range(max(0, len(w) - n))]
    if len(grams) > 50 and 1.0 - len(set(grams)) / len(grams) > thresh:
        return True
    compact = "".join(ch for ch in norm if not ch.isspace())
    if len(compact) > 200 and len(w) < len(compact) / 10:  # CJK / no-whitespace script
        cgrams = [compact[i : i + 12] for i in range(len(compact) - 12)]
        if len(cgrams) > 50 and 1.0 - len(set(cgrams)) / len(cgrams) > thresh:
            return True
    return False


def document(tokens, seed, needles=3, n_words=None):
    """Unique filler document of ~`tokens` prompt tokens with `needles` retrieval codes at spread depths."""
    rng = random.Random(seed)
    if n_words is None:
        n_words = max(needles + 1, int((tokens - SIZING[1]) / SIZING[0]))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns()}] "
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def calibrate(srv):
    """Fit prompt_tokens = slope * words + intercept via 4 small probes on this server (PR #11)."""
    pts = []
    for n_w, seed in ((64, 1), (64, 2), (256, 3), (256, 4)):
        try:
            prompt, _ = document(0, seed=seed, needles=3, n_words=n_w)
            r = srv.chat(prompt, max_tokens=1, temperature=0.0, require_natural_stop=False)
            if r["prompt_tokens"]:
                pts.append((n_w, r["prompt_tokens"]))
        except Exception:
            return None
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in pts) / denom
    intercept = my - slope * mx
    if 0.3 <= slope <= 6.0:
        SIZING[0], SIZING[1] = slope, intercept
        return round(slope, 3)
    return None


def on_ac():
    """Return True if on mains power; ignores peripheral batteries like wireless mice (PR #26)."""
    try:
        if sys.platform == "darwin":
            return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        if sys.platform.startswith("win"):
            return True

        def rd(d, fn):
            p = os.path.join(d, fn)
            return open(p, encoding="utf-8", errors="ignore").read().strip() if os.path.exists(p) else ""

        vals = [
            rd(d, "online")
            for d in glob.glob("/sys/class/power_supply/*")
            if rd(d, "scope") != "Device" and rd(d, "type") != "Battery" and rd(d, "online")
        ]
        return not vals or "1" in vals
    except Exception:
        return True


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg = mcfg
        self.on_trip = on_trip
        self.peak = 0
        self.tripped = False
        self.stop = threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        while not self.stop.wait(self.mcfg.get("interval_s", 3)):
            try:
                out = subprocess.run(self.mcfg["probe"], capture_output=True, text=True, timeout=30).stdout.strip()
                b = int(out or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6, run_id=None):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    srv = Server(cfg)
    res = {"name": run_id or cfg["name"], "config_name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    flags = []
    require_ac = bool(cfg.get("require_ac", False))
    if require_ac and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")

    def stop_server():
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None
    if cfg.get("launch"):
        stop_server()
        t0 = time.monotonic()
        subprocess.run(cfg["launch"], check=True, capture_output=True)
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch, require_ac)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()

    try:
        srv.chat("Say hello.", max_tokens=16, require_natural_stop=False)
        tpw = calibrate(srv)
        if tpw is not None:
            res["tokens_per_word"] = tpw
        r = srv.chat("Reply with the single word: ready", max_tokens=8, require_natural_stop=False)
        res["ttft_short_ms"] = round(r["ttft"] * 1000.0, 1)

        c1_all = []
        c1_valid = []
        max_tps = float(cfg.get("max_plausible_tps", 2000.0))
        allow_cap = cfg.get("max_tokens")
        for i in range(reps):
            r = srv.chat(
                PROMPTS[i % len(PROMPTS)],
                max_tokens=allow_cap,
                require_natural_stop=(allow_cap is None),
            )
            bad = False
            if r["completion_tokens"] is None:
                flags.append("NO_USAGE")
                bad = True
            if allow_cap is None and r["finish_reason"] != "stop":
                flags.append("NON_STOP")
                bad = True
            if r.get("coalesced"):
                flags.append("COALESCED")
                bad = True
            if degenerate(r["text"]):
                flags.append("DEGENERATE")
                bad = True
            if looping(r["text"]):
                flags.append("LOOP")
                bad = True
            val = round(r["decode"], 2) if r["decode"] is not None else None
            c1_all.append(val)
            if val is not None and val > max_tps:
                flags.append("IMPLAUSIBLE")
                bad = True
            if not bad and val is not None:
                c1_valid.append(val)
        res["c1_decode"] = round(statistics.median(c1_valid), 2) if c1_valid else None
        res["c1_all"] = c1_all
        log("c1 median", res["c1_decode"], c1_all)

        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            with ThreadPoolExecutor(n) as ex:
                rs = list(
                    ex.map(
                        lambda i: srv.chat(
                            PROMPTS[i % len(PROMPTS)],
                            max_tokens=allow_cap,
                            require_natural_stop=(allow_cap is None),
                        ),
                        range(n),
                    )
                )
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"])

        for L in cfg.get("prefill_lengths", [4096, 32768]):
            prompt, _ = document(L, seed=L)
            r = srv.chat(prompt, max_tokens=1, temperature=0.0, require_natural_stop=False)
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            log(f"prefill ~{L}", res[f"prefill_{L}"], "tok/s over", r["prompt_tokens"], "tokens")

        if long_ctx:
            prompt, codes = document(long_ctx, seed=7)
            r = srv.chat(prompt, max_tokens=allow_cap, temperature=0.0, require_natural_stop=(allow_cap is None))
            # PR #28: count needles ONLY in final `answer` (content), never in reasoning_content!
            hits = sum(c in r["answer"] for c in codes)
            if hits < len(codes):
                flags.append("RETRIEVAL_FAIL")
            res["long"] = {
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": round(r["ttft"], 1),
                "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                "decode": round(r["decode"], 2) if r["decode"] is not None else None,
                "retrieval": f"{hits}/{len(codes)}",
            }
            log("long", res["long"])
        res["ok"] = not bool(
            set(flags) & {"NO_USAGE", "NON_STOP", "COALESCED", "DEGENERATE", "LOOP", "IMPLAUSIBLE", "RETRIEVAL_FAIL"}
        )
    except Exception as e:
        res.update(ok=False, error=repr(e))
        flags.append("REQ_FAIL")
    return finish(res, flags, watch, require_ac)


def finish(res, flags, watch, require_ac=False):
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        if watch.tripped:
            flags.append("MEM_CAP")
            res["ok"] = False
    if require_ac and not on_ac():
        flags.append("ON_BATTERY")
        res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def show(path="ledger.jsonl"):
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "startup_s", "mem_peak_gib"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(
            d["name"][:24].ljust(24)
            + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys)
            + "  "
            + ",".join(d.get("flags", []))
        )


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        print(__doc__.strip())
        sys.exit(0)
    if a[0] not in ("run", "show"):
        sys.exit(__doc__)
    if a[0] == "show":
        show(*(a[1:2]))
    else:
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        out = run(
            a[1],
            long_ctx=int(opt("--long")) if opt("--long") else None,
            skip_cn="--skip-cN" in a,
            reps=int(opt("--reps", 6)),
            run_id=opt("--run-id"),
        )
        if not out.get("ok"):
            sys.exit(1)

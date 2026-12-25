#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A/A noise floor analyzer (from PR #11 of sybil-solutions/inference-optimisation-skill, MIT).

Measures how often an unchanged control beats both neighboring runs purely by chance (~33%)
and outputs the minimum margin a real candidate must clear over max(C1, C2).

  python3 aa.py [ledger.jsonl] [--name ctl] [--metric c1_decode]
"""
import json
import math
import sys


def quantile(v, p):
    s = sorted(v)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def analyse(vals):
    """vals: consecutive runs of one unchanged config."""
    n = len(vals)
    med = quantile(vals, 0.5)
    mid = range(1, n - 1)
    wins = [i for i in mid if vals[i] > vals[i - 1] and vals[i] > vals[i + 1]]
    over = [vals[i] / max(vals[i - 1], vals[i + 1]) - 1.0 for i in mid]
    floor_pct = 100.0 * max(over) if over else 0.0
    rec_margin = max(math.ceil(max(floor_pct, 0.0) * 10.0) / 10.0, 2.0)
    return {
        "runs": n,
        "median": med,
        "min": min(vals),
        "max": max(vals),
        "spread_p10_p90_pct": 100.0 * (quantile(vals, 0.9) - quantile(vals, 0.1)) / med if med else 0.0,
        "triplets": len(mid),
        "false_wins": len(wins),
        "false_win_runs": [i + 1 for i in wins],
        "floor_pct": floor_pct,
        "recommended_margin_pct": rec_margin,
    }


def main(argv):
    if any(x in ("-h", "--help") for x in argv):
        print(__doc__.strip())
        return
    opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
    flagged = {i for k in ("--name", "--metric") if k in argv for i in (argv.index(k), argv.index(k) + 1)}
    pos = [a for i, a in enumerate(argv) if i not in flagged]
    path = pos[0] if pos else "ledger.jsonl"
    name = opt("--name", "")
    metric = opt("--metric", "c1_decode")
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    rows = [r for r in rows if r.get("name", "").startswith(name) and r.get("ok") and r.get(metric) is not None]
    if len(rows) < 5:
        sys.exit(f"need at least 5 ok runs with {metric} (found {len(rows)}); 10 or more is better")
    a = analyse([r[metric] for r in rows])
    print(
        f"{a['runs']} runs of the same config, {metric}: median {a['median']:.2f} "
        f"(min {a['min']:.2f}, max {a['max']:.2f}, p10-p90 spread {a['spread_p10_p90_pct']:.1f}%)"
    )
    print(
        f"no-change runs that beat both neighbours: {a['false_wins']} of {a['triplets']} "
        f"({100.0 * a['false_wins'] / a['triplets']:.0f}%; chance alone gives ~33%)"
    )
    print(f"noise floor (largest no-change win over better neighbour): {a['floor_pct']:.2f}%")
    print(
        f"=> accept a candidate only if it beats max(C1, C2) by > {a['recommended_margin_pct']:.1f}%"
    )


if __name__ == "__main__":
    main(sys.argv[1:])

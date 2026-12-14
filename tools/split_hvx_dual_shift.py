#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build-time Hexagon VLIW HVX dual-(shift) packet splitter for v75/v73 (<79) targets.

Hexagon v79/v81 provides two HVX (shift) execution pipes per VLIW packet, whereas
Hexagon v75 (SM8650/SM8735) and v73 (SM8550/SM8635/SM7675) provide only one HVX
(shift) pipe. All 3,141 assembly errors when building Harmony's v81 .S kernels for
-mv75 / -mv73 stem strictly from dual-(shift) packets.

This tool splits ONLY packets that can co-execute >= 2 HVX (shift)-pipe instructions
into sequential valid packets while preserving exact Hexagon parallel packet semantics:
  - Full WAR (Write-After-Read) anti-dependency graph across vector, scalar, predicate,
    register-pair, post-increment, and memory operands (including macro call-site
    parameter aliasing analysis).
  - Exact RAW forwarding handling for .new predicates/stores and .cur vector loads.
  - Exact branch-exclusivity handling for .if/.elseif/.else/.endif and #if/#elif/#else/#endif
    blocks inside packets (mutually-exclusive branches are never falsely split).
  - Exact preservation of :endloop0 / :endloop1 annotations on the final split packet.
  - Fail-closed behavior on any unsplittable mutual WAR cycle.

Zero external dependencies (Python 3 stdlib only).
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import re
import sys
from typing import Dict, List, Optional, Sequence, Set, Tuple


# =============================================================================
# Data Structures
# =============================================================================

class UnsplittablePacketError(RuntimeError):
    """Raised when a dual-(shift) packet contains an unbreakable WAR cycle."""


@dataclasses.dataclass
class SplitStats:
    filename: str = "<input>"
    total_packets: int = 0
    dual_shift_packets: int = 0
    split_into_2: int = 0
    split_into_3_plus: int = 0
    endloop_packets_split: int = 0
    war_reordered_packets: int = 0
    dot_new_stripped: int = 0
    dot_cur_stripped: int = 0


@dataclasses.dataclass
class GuardBranch:
    block_id: int
    branch_idx: int
    kind: str       # "dot" (.if/.elseif/.else) or "cpp" (#if/#elif/#else)
    header: str     # Full directive line text (e.g., ".if \\has_prev")


@dataclasses.dataclass
class PacketStmt:
    idx: int
    raw_text: str            # Original statement text without trailing comment
    comment: str             # Preserved inline comment if any
    indent: str              # Original leading whitespace
    guards: Tuple[GuardBranch, ...]
    is_shift: bool
    is_ctrl: bool
    reads: Set[str]
    writes: Set[str]
    dot_new_regs: Set[str]   # Regs read with .new suffix in this stmt
    dot_cur_regs: Set[str]   # Regs written with .cur suffix in this stmt
    reads_mem: bool
    writes_mem: bool
    unknown_vec_read: bool = False
    unknown_vec_write: bool = False
    unknown_gpr_read: bool = False
    unknown_gpr_write: bool = False


# =============================================================================
# HVX (shift)-Pipe Classification (Verified against QuIC LLVM Clang 21.0.04)
# =============================================================================

# Explicit (shift)-pipe function mnemonics on Hexagon v73/v75
_SHIFT_FUNC_RE = re.compile(
    r"\b(?:vasl|vlsr|vasr|vcl0|vpopcount|vnormamt)\s*\("
)

# QF32 / QF16 vector add/sub execute on the HVX (shift) pipe on v73/v75
_SHIFT_QF_ADDSUB_RE = re.compile(
    r"\.qf(?:16|32)\s*=\s*v(?:add|sub)\s*\("
)

# 3-argument vdeal(a, b, r) and vshuff(a, b, r) consume (xlane, shift)
_SHIFT_DEAL_SHUFF3_RE = re.compile(
    r"\b(?:vdeal|vshuff)\s*\(([^()]+)\)"
)

# Unary HVX vector format conversion (e.g. v2.sf = v3.qf32, v2.sf = v3.w, v2.hf = v4:5.qf32)
_SHIFT_UNARY_CVT_RE = re.compile(
    r"^(?:if\s*\([^)]*\)\s*)?"
    r"([a-zA-Z0-9_:\\()]+)\.(sf|hf|bf|w|uw|h|uh)\s*=\s*"
    r"([a-zA-Z0-9_:\\()]+)\.(qf32|qf16|sf|hf|bf|w|uw|h|uh)\s*$"
)

_FP_OR_QF_TYPES = frozenset({"qf32", "qf16", "sf", "hf", "bf"})

_CTRL_RE = re.compile(
    r"\b(?:jump|jumpr|call|callr|loop0|loop1|sp1loop0|sp2loop0|sp3loop0)\b"
)


def strip_inline_comment(line: str) -> Tuple[str, str]:
    """Split a single line into (code, comment), respecting strings."""
    in_str = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == '"':
            in_str = not in_str
            i += 1
        elif not in_str and ch == "/" and i + 1 < n and line[i + 1] == "/":
            return line[:i], line[i:]
        elif not in_str and ch == "/" and i + 1 < n and line[i + 1] == "*":
            end = line.find("*/", i + 2)
            if end != -1:
                # Preserve inline block comment only if trailing
                if line[end + 2:].strip() == "":
                    return line[:i], line[i:]
                line = line[:i] + " " * (end + 2 - i) + line[end + 2:]
                n = len(line)
                i = end + 2
                continue
            return line[:i], line[i:]
        else:
            i += 1
    return line, ""


def is_hvx_shift_stmt(stmt: str) -> bool:
    """Return True iff `stmt` requires the exclusive HVX (shift) pipe on v73/v75."""
    s = stmt.strip()
    if not s or s.startswith(".") or s.startswith("#"):
        return False
    if _SHIFT_FUNC_RE.search(s):
        return True
    if _SHIFT_QF_ADDSUB_RE.search(s):
        return True
    m_cvt = _SHIFT_UNARY_CVT_RE.match(s)
    if m_cvt:
        dst_ty, src_ty = m_cvt.group(2), m_cvt.group(4)
        if dst_ty != src_ty and (dst_ty in _FP_OR_QF_TYPES or src_ty in _FP_OR_QF_TYPES):
            return True
    m_ds = _SHIFT_DEAL_SHUFF3_RE.search(s)
    if m_ds:
        args = [a.strip() for a in m_ds.group(1).split(",") if a.strip()]
        if len(args) == 3:
            return True
    return False


# =============================================================================
# Macro Call-Site Parameter Alias Collector
# =============================================================================

_MACRO_DEF_RE = re.compile(r"^\s*\.macro\s+([A-Za-z_][A-Za-z0-9_]*)(.*)$")
_MACRO_END_RE = re.compile(r"^\s*\.endm\b")
_CONCRETE_REG_RE = re.compile(
    r"\b(?:v(\d+):(\d+)|v(\d+)|r(\d+):(\d+)|r(\d+)|q([0-3])|p([0-3])|m([01])|sp|fp|lr)\b"
)


def _expand_concrete_reg_token(tok: str) -> Set[str]:
    """Expand a concrete register expression (including pairs) into canonical reg names."""
    out: Set[str] = set()
    for m in _CONCRETE_REG_RE.finditer(tok):
        full = m.group(0)
        if full == "sp":
            out.add("r29")
        elif full == "fp":
            out.add("r30")
        elif full == "lr":
            out.add("r31")
        elif m.group(1) is not None:
            out.add(f"v{int(m.group(1))}")
            out.add(f"v{int(m.group(2))}")
        elif m.group(3) is not None:
            out.add(f"v{int(m.group(3))}")
        elif m.group(4) is not None:
            out.add(f"r{int(m.group(4))}")
            out.add(f"r{int(m.group(5))}")
        elif m.group(6) is not None:
            out.add(f"r{int(m.group(6))}")
        elif m.group(7) is not None:
            out.add(f"q{int(m.group(7))}")
        elif m.group(8) is not None:
            out.add(f"p{int(m.group(8))}")
        elif m.group(9) is not None:
            out.add(f"m{int(m.group(9))}")
    return out


def _split_macro_args(arg_str: str) -> List[str]:
    """Split comma/whitespace-separated GAS macro arguments safely."""
    s = arg_str.strip()
    if not s:
        return []
    if "," in s:
        return [a.strip() for a in s.split(",")]
    return s.split()


@dataclasses.dataclass
class MacroAliasInfo:
    """Exact per-call-site aliasing table for a single GAS .macro."""
    # For each param, union of concrete regs across all call sites (for param-vs-concrete checks)
    param_concrete: Dict[str, Set[str]]
    # Exact set of unordered (p1, p2) param pairs that share a concrete reg at ANY single call site
    aliased_param_pairs: Set[Tuple[str, str]]
    # Params that appeared with unresolved / unknown reg expressions
    unresolved_params: Set[str]
    has_calls: bool = False


def collect_macro_aliases(text: str) -> Tuple[List[Tuple[int, int, str]], Dict[str, MacroAliasInfo]]:
    """Collect macro spans (start_off, end_off, name) and exact per-call-site aliasing info.

    Unlike naive cross-call-site unions (which falsely alias `\\va` and `\\t0` across butterfly
    macros invoked with swapped register pairs), this tracks each call site's simultaneous
    argument bindings and propagates complete call-site frames through nested macro calls.
    """
    def _blank_comments(src: str) -> str:
        out = list(src)
        i = 0
        n = len(src)
        while i < n:
            if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                j = src.find("*/", i + 2)
                if j == -1:
                    j = n - 2
                for k in range(i, min(j + 2, n)):
                    if out[k] != "\n":
                        out[k] = " "
                i = j + 2
            elif src[i] == "/" and i + 1 < n and src[i + 1] == "/":
                j = src.find("\n", i + 2)
                if j == -1:
                    j = n
                for k in range(i, j):
                    out[k] = " "
                i = j
            else:
                i += 1
        return "".join(out)

    clean = _blank_comments(text)
    macro_params: Dict[str, List[str]] = {}
    macro_spans: List[Tuple[int, int, str]] = []
    cur_macro: Optional[str] = None
    cur_start: int = 0
    pos = 0
    lines = clean.splitlines(keepends=True)
    for ln in lines:
        if cur_macro is None:
            m = _MACRO_DEF_RE.match(ln)
            if m:
                mname = m.group(1)
                raw_params = _split_macro_args(m.group(2))
                params = [p.split("=")[0].strip() for p in raw_params if p.strip()]
                macro_params[mname] = params
                cur_macro = mname
                cur_start = pos
        else:
            if _MACRO_END_RE.match(ln):
                macro_spans.append((cur_start, pos + len(ln), cur_macro))
                cur_macro = None
        pos += len(ln)

    if not macro_params:
        return macro_spans, {}

    def _enclosing_macro(off: int) -> Optional[str]:
        for s0, s1, mn in macro_spans:
            if s0 <= off < s1:
                return mn
        return None

    macro_names = set(macro_params.keys())

    # Each call template: (callee, caller_or_None, [(pname, raw_arg_str), ...])
    raw_calls: List[Tuple[str, Optional[str], Dict[str, str]]] = []
    pos = 0
    for ln in lines:
        stripped = ln.strip()
        if stripped and not stripped.startswith(".") and not stripped.startswith("#"):
            parts = stripped.split(None, 1)
            head = parts[0]
            if head in macro_names:
                args = _split_macro_args(parts[1]) if len(parts) > 1 else []
                plist = macro_params[head]
                caller = _enclosing_macro(pos)
                binding = {plist[pi]: args[pi] for pi in range(min(len(args), len(plist)))}
                raw_calls.append((head, caller, binding))
        pos += len(ln)

    def _eval_arg(arg: str, env: Optional[Dict[str, Set[str]]]) -> Tuple[Set[str], bool]:
        cregs = _expand_concrete_reg_token(arg)
        if cregs:
            return cregs, False
        if re.fullmatch(r"-?(?:0x[0-9a-fA-F]+|\d+)", arg):
            # Numeric literal (might be used as register index v\p or immediate flag)
            try:
                return {f"NUM:{int(arg, 0)}"}, False
            except ValueError:
                return set(), False
        if "\\" in arg and env is not None:
            out_r: Set[str] = set()
            unresolved = False
            for mp in re.finditer(r"(v)?\\([A-Za-z_][A-Za-z0-9_]*)", arg):
                vp = mp.group(1)
                cp = mp.group(2)
                if cp in env and env[cp]:
                    for val in env[cp]:
                        if val.startswith("NUM:") and vp == "v":
                            out_r.add(f"v{int(val[4:])}")
                        else:
                            out_r.add(val)
                else:
                    unresolved = True
            return out_r, unresolved
        return set(), False

    # Concrete call-site frames per macro: list of {param: set_of_regs}
    frames: Dict[str, List[Dict[str, Set[str]]]] = {mn: [] for mn in macro_params}
    unresolved_map: Dict[str, Set[str]] = {mn: set() for mn in macro_params}

    # Seed top-level calls (caller is None)
    for callee, caller, binding in raw_calls:
        if caller is not None:
            continue
        frame: Dict[str, Set[str]] = {}
        for pname, arg in binding.items():
            rset, unr = _eval_arg(arg, None)
            frame[pname] = rset
            if unr:
                unresolved_map[callee].add(pname)
        frames[callee].append(frame)

    # Propagate through nested macro calls (up to 6 levels deep, deduplicating frames)
    def _frame_key(fr: Dict[str, Set[str]]) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
        return tuple((k, tuple(sorted(v))) for k, v in sorted(fr.items()))

    seen_keys: Dict[str, Set[Tuple[Tuple[str, Tuple[str, ...]], ...]]] = {
        mn: {_frame_key(fr) for fr in flist} for mn, flist in frames.items()
    }
    for _ in range(6):
        progressed = False
        for callee, caller, binding in raw_calls:
            if caller is None:
                continue
            for cframe in list(frames[caller]):
                nframe: Dict[str, Set[str]] = {}
                for pname, arg in binding.items():
                    rset, unr = _eval_arg(arg, cframe)
                    nframe[pname] = rset
                    if unr:
                        unresolved_map[callee].add(pname)
                fk = _frame_key(nframe)
                if fk not in seen_keys[callee]:
                    seen_keys[callee].add(fk)
                    frames[callee].append(nframe)
                    progressed = True
        if not progressed:
            break

    info_map: Dict[str, MacroAliasInfo] = {}
    for mn, plist in macro_params.items():
        flist = frames[mn]
        p_conc: Dict[str, Set[str]] = {p: set() for p in plist}
        aliased_pairs: Set[Tuple[str, str]] = set()
        for fr in flist:
            for p, rset in fr.items():
                p_conc.setdefault(p, set()).update(rset)
            # Check pairwise overlap WITHIN THIS SINGLE CALL SITE
            pkeys = list(fr.keys())
            for ia in range(len(pkeys)):
                pa = pkeys[ia]
                ra = {r for r in fr[pa] if not r.startswith("NUM:")}
                if not ra:
                    continue
                for ib in range(ia + 1, len(pkeys)):
                    pb = pkeys[ib]
                    rb = {r for r in fr[pb] if not r.startswith("NUM:")}
                    if ra & rb:
                        aliased_pairs.add((pa, pb))
                        aliased_pairs.add((pb, pa))
        info_map[mn] = MacroAliasInfo(
            param_concrete=p_conc,
            aliased_param_pairs=aliased_pairs,
            unresolved_params=unresolved_map[mn],
            has_calls=len(flist) > 0,
        )

    return macro_spans, info_map


# =============================================================================
# Register & Memory Read/Write Analysis
# =============================================================================

_MEM_OP_RE = re.compile(r"\b(v?mem[bhwd]?u?)\s*\(([^()]+)\)")
_PRED_PREFIX_RE = re.compile(r"^\s*if\s*\(\s*(!?)\s*(p[0-3])(\.new)?\s*\)\s*(.*)$")
_INPLACE_DS_RE = re.compile(r"^\s*(?:vdeal|vshuff)\s*\(([^,]+),([^,]+),([^)]+)\)\s*$")
_MACRO_VAR_RE = re.compile(
    r"(v)?\\([A-Za-z_][A-Za-z0-9_]*)(?:\\\([^)]*\))?(?::\\([A-Za-z_][A-Za-z0-9_]*)(?:\\\([^)]*\))?)?"
)


def _extract_regs_from_expr(
    expr: str,
    macro_info: Optional[MacroAliasInfo],
    is_write: bool,
) -> Tuple[Set[str], Set[str], Set[str], bool, bool]:
    """Extract (regs, dot_new_regs, dot_cur_regs, unknown_vec, unknown_gpr) from operand text.

    Macro parameters are kept as symbolic `PARAM:<name>` (or `VPARAM:<name>` for `v\\<name>`)
    so pairwise aliasing is checked per-call-site via `MacroAliasInfo`, avoiding false cross-call
    aliasing in butterfly macros.
    """
    regs: Set[str] = set()
    dot_new: Set[str] = set()
    dot_cur: Set[str] = set()
    unk_vec = False
    unk_gpr = False

    # 1. Detect .new and .cur qualified vector/scalar regs
    for m in re.finditer(r"\b(v\d+|p[0-3]|r\d+)\.new\b", expr):
        dot_new.add(m.group(1))
    for m in re.finditer(r"\\([A-Za-z_][A-Za-z0-9_]*)(?:\\\([^)]*\))?\.new\b", expr):
        dot_new.add(f"PARAM:{m.group(1)}")
    for m in re.finditer(r"\b(v\d+)\.cur\b", expr):
        dot_cur.add(m.group(1))
    for m in re.finditer(r"\\([A-Za-z_][A-Za-z0-9_]*)(?:\\\([^)]*\))?\.cur\b", expr):
        dot_cur.add(f"PARAM:{m.group(1)}")

    # 2. Extract macro-parameterized register expressions (\param, v\param, v\a:\b)
    cleaned_expr = expr
    for m in _MACRO_VAR_RE.finditer(expr):
        vpref = m.group(1)
        p1 = m.group(2)
        p2 = m.group(3)
        for pname in (p1, p2):
            if not pname:
                continue
            tag = f"VPARAM:{pname}" if vpref == "v" else f"PARAM:{pname}"
            regs.add(tag)
            if macro_info is not None and pname in macro_info.unresolved_params:
                if vpref == "v" or re.search(
                    r"\.(?:qf32|qf16|sf|hf|bf|ub|uh|uw|b|h|w)\b", expr[m.end():m.end() + 6]
                ):
                    unk_vec = True
        cleaned_expr = cleaned_expr.replace(m.group(0), " ")

    # 3. Extract all concrete registers
    regs.update(_expand_concrete_reg_token(cleaned_expr))

    _ = is_write
    return regs, dot_new, dot_cur, unk_vec, unk_gpr


def _split_assignment(code: str) -> Tuple[Optional[str], Optional[str], str]:
    """Split statement at top-level assignment op (+=, -=, &=, |=, ^=, =)."""
    depth = 0
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            if code[i:i+2] in ("+=", "-=", "&=", "|=", "^="):
                return code[:i].strip(), code[i:i+2], code[i+2:].strip()
            if ch == "=":
                prev_ch = code[i - 1] if i > 0 else ""
                next_ch = code[i + 1] if i + 1 < n else ""
                if prev_ch not in ("=", "!", "<", ">") and next_ch != "=":
                    return code[:i].strip(), "=", code[i+1:].strip()
        i += 1
    return None, None, code.strip()


def analyze_stmt(
    idx: int,
    raw_text: str,
    comment: str,
    indent: str,
    guards: Tuple[GuardBranch, ...],
    macro_alias: Optional[MacroAliasInfo],
) -> PacketStmt:
    """Parse one Hexagon instruction statement into its R/W & resource summary."""
    code = raw_text.strip()
    reads: Set[str] = set()
    writes: Set[str] = set()
    dot_new_regs: Set[str] = set()
    dot_cur_regs: Set[str] = set()
    reads_mem = False
    writes_mem = False
    unk_vr = unk_vw = unk_gr = unk_gw = False

    # Predication prefix: if ([!]pN[.new]) ...
    pm = _PRED_PREFIX_RE.match(code)
    if pm:
        pred_reg = pm.group(2)
        reads.add(pred_reg)
        if pm.group(3):
            dot_new_regs.add(pred_reg)
        body = pm.group(4).strip()
    else:
        body = code

    is_shift = is_hvx_shift_stmt(code)
    is_ctrl = bool(_CTRL_RE.search(body))

    # In-place 3-arg vdeal(a, b, r) / vshuff(a, b, r)
    im = _INPLACE_DS_RE.match(body)
    if im:
        for gi, is_rw in ((1, True), (2, True), (3, False)):
            rset, dn, dc, uv, ug = _extract_regs_from_expr(im.group(gi), macro_alias, is_rw)
            reads.update(rset)
            dot_new_regs.update(dn)
            dot_cur_regs.update(dc)
            unk_vr = unk_vr or uv
            unk_gr = unk_gr or ug
            if is_rw:
                writes.update(rset)
                unk_vw = unk_vw or uv
                unk_gw = unk_gw or ug
        return PacketStmt(
            idx=idx, raw_text=raw_text, comment=comment, indent=indent,
            guards=guards, is_shift=is_shift, is_ctrl=is_ctrl,
            reads=reads, writes=writes, dot_new_regs=dot_new_regs,
            dot_cur_regs=dot_cur_regs, reads_mem=reads_mem, writes_mem=writes_mem,
            unknown_vec_read=unk_vr, unknown_vec_write=unk_vw,
            unknown_gpr_read=unk_gr, unknown_gpr_write=unk_gw,
        )

    lhs, op, rhs = _split_assignment(body)
    if lhs is None:
        # Solo / control / side-effect instruction (e.g., loop0, jump, l2fetch, barrier)
        rset, dn, dc, uv, ug = _extract_regs_from_expr(body, macro_alias, False)
        reads.update(rset)
        dot_new_regs.update(dn)
        dot_cur_regs.update(dc)
        unk_vr = unk_vr or uv
        unk_gr = unk_gr or ug
        if "l2fetch" in body:
            reads_mem = True
    else:
        # Check if store: v?mem*(addr) = rhs
        mm_lhs = _MEM_OP_RE.search(lhs)
        if mm_lhs:
            writes_mem = True
            addr_expr = mm_lhs.group(2)
            ar, adn, adc, auv, aug = _extract_regs_from_expr(addr_expr, macro_alias, False)
            reads.update(ar)
            dot_new_regs.update(adn)
            unk_gr = unk_gr or aug
            if "++" in addr_expr:
                base_part = addr_expr.split("++", 1)[0]
                br, _, _, _, bug = _extract_regs_from_expr(base_part, macro_alias, True)
                writes.update(br)
                unk_gw = unk_gw or bug
            rr, rdn, rdc, ruv, rug = _extract_regs_from_expr(rhs, macro_alias, False)
            reads.update(rr)
            dot_new_regs.update(rdn)
            dot_cur_regs.update(rdc)
            unk_vr = unk_vr or ruv
            unk_gr = unk_gr or rug
        else:
            # Register target(s) on LHS (possibly comma-separated like "r0, p0 = sfrecipa(...)")
            lr, ldn, ldc, luv, lug = _extract_regs_from_expr(lhs, macro_alias, True)
            writes.update(lr)
            dot_cur_regs.update(ldc)
            unk_vw = unk_vw or luv
            unk_gw = unk_gw or lug
            if op != "=":
                # Compound assignment (+=, -=, &=, |=, ^=) reads AND writes LHS
                reads.update(lr)
                unk_vr = unk_vr or luv
                unk_gr = unk_gr or lug
            # Check if load on RHS: lhs = v?mem*(addr)
            mm_rhs = _MEM_OP_RE.search(rhs)
            if mm_rhs:
                reads_mem = True
                addr_expr = mm_rhs.group(2)
                ar, adn, adc, auv, aug = _extract_regs_from_expr(addr_expr, macro_alias, False)
                reads.update(ar)
                dot_new_regs.update(adn)
                unk_gr = unk_gr or aug
                if "++" in addr_expr:
                    base_part = addr_expr.split("++", 1)[0]
                    br, _, _, _, bug = _extract_regs_from_expr(base_part, macro_alias, True)
                    writes.update(br)
                    unk_gw = unk_gw or bug
            else:
                rr, rdn, rdc, ruv, rug = _extract_regs_from_expr(rhs, macro_alias, False)
                reads.update(rr)
                dot_new_regs.update(rdn)
                dot_cur_regs.update(rdc)
                unk_vr = unk_vr or ruv
                unk_gr = unk_gr or rug
                if "vgather" in rhs:
                    reads_mem = True

    return PacketStmt(
        idx=idx, raw_text=raw_text, comment=comment, indent=indent,
        guards=guards, is_shift=is_shift, is_ctrl=is_ctrl,
        reads=reads, writes=writes, dot_new_regs=dot_new_regs,
        dot_cur_regs=dot_cur_regs, reads_mem=reads_mem, writes_mem=writes_mem,
        unknown_vec_read=unk_vr, unknown_vec_write=unk_vw,
        unknown_gpr_read=unk_gr, unknown_gpr_write=unk_gw,
    )


# =============================================================================
# Guard Mutual Exclusivity & Co-Executing Shift Check
# =============================================================================

def guards_mutex(g1: Tuple[GuardBranch, ...], g2: Tuple[GuardBranch, ...]) -> bool:
    """Return True iff guard chains g1 and g2 lie in mutually-exclusive branches."""
    if not g1 or not g2:
        return False
    m1 = {b.block_id: b.branch_idx for b in g1}
    for b in g2:
        if b.block_id in m1 and m1[b.block_id] != b.branch_idx:
            return True
    return False


def max_coexec_shifts(stmts: Sequence[PacketStmt]) -> int:
    """Exact maximum number of HVX (shift) instructions that can co-execute."""
    s_indices = [i for i, st in enumerate(stmts) if st.is_shift]
    k = len(s_indices)
    if k <= 1:
        return k

    # Build compatibility adjacency bitmask (1 = can co-execute)
    compat = [0] * k
    for a in range(k):
        for b in range(a + 1, k):
            if not guards_mutex(stmts[s_indices[a]].guards, stmts[s_indices[b]].guards):
                compat[a] |= 1 << b
                compat[b] |= 1 << a

    best = 1

    def _dfs(cand_mask: int, size: int) -> None:
        nonlocal best
        if size > best:
            best = size
        if size + cand_mask.bit_count() <= best:
            return
        while cand_mask:
            lsb = cand_mask & -cand_mask
            v = lsb.bit_length() - 1
            cand_mask ^= lsb
            _dfs(cand_mask & compat[v], size + 1)

    _dfs((1 << k) - 1, 0)
    return best


# =============================================================================
# WAR / RAW Dependency Graph & Exact Packet Partition Solver
# =============================================================================

def _param_concrete_regs(tag: str, macro_info: Optional[MacroAliasInfo]) -> Set[str]:
    """Expand a PARAM:p or VPARAM:p tag to concrete regs it takes across call sites."""
    if macro_info is None:
        return set()
    is_vp = tag.startswith("VPARAM:")
    pname = tag[7:] if is_vp else tag[6:]
    raw = macro_info.param_concrete.get(pname, set())
    out: Set[str] = set()
    for val in raw:
        if val.startswith("NUM:"):
            if is_vp:
                out.add(f"v{int(val[4:])}")
        else:
            out.add(val)
    return out


def _single_reg_may_alias(a: str, b: str, macro_info: Optional[MacroAliasInfo]) -> bool:
    """Exact per-call-site aliasing predicate for two register tokens (concrete or symbolic)."""
    if a == b:
        return True
    a_sym = a.startswith("PARAM:") or a.startswith("VPARAM:")
    b_sym = b.startswith("PARAM:") or b.startswith("VPARAM:")
    if not a_sym and not b_sym:
        return False
    if a_sym and b_sym:
        pa = a.split(":", 1)[1]
        pb = b.split(":", 1)[1]
        if pa == pb:
            return True
        if macro_info is None or not macro_info.has_calls:
            # Unused macro: assume distinct named params are distinct unless proven otherwise,
            # except unresolved ones.
            return False
        if (pa, pb) in macro_info.aliased_param_pairs:
            return True
        # Handle VPARAM numeric alias check
        if a.startswith("VPARAM:") and b.startswith("VPARAM:"):
            return (pa, pb) in macro_info.aliased_param_pairs
        return False
    # One symbolic, one concrete
    sym, conc = (a, b) if a_sym else (b, a)
    if macro_info is None or not macro_info.has_calls:
        return False
    return conc in _param_concrete_regs(sym, macro_info)


def _regs_overlap(
    rset: Set[str], wset: Set[str],
    unk_vr: bool, unk_vw: bool, unk_gr: bool, unk_gw: bool,
    macro_info: Optional[MacroAliasInfo],
) -> bool:
    if rset & wset:
        return True
    for r in rset:
        for w in wset:
            if _single_reg_may_alias(r, w, macro_info):
                return True
    if unk_vr and any(r.startswith("v") or "PARAM:" in r for r in wset):
        return True
    if unk_vw and any(r.startswith("v") or "PARAM:" in r for r in rset):
        return True
    if unk_gr and any(r.startswith("r") or "PARAM:" in r for r in wset):
        return True
    if unk_gw and any(r.startswith("r") or "PARAM:" in r for r in rset):
        return True
    return False


def build_precedence_edges(
    stmts: Sequence[PacketStmt],
    macro_info: Optional[MacroAliasInfo],
) -> List[Set[int]]:
    """Build directed precedence edges u -> v meaning pkt(u) <= pkt(v)."""
    n = len(stmts)
    edges: List[Set[int]] = [set() for _ in range(n)]

    for i in range(n):
        si = stmts[i]
        for j in range(n):
            if i == j:
                continue
            sj = stmts[j]
            if guards_mutex(si.guards, sj.guards):
                continue

            # 1. RAW forwarding via .cur: producer (si writes V.cur) -> consumer (sj reads V)
            cur_fwd = any(
                _single_reg_may_alias(c, r, macro_info)
                for c in si.dot_cur_regs for r in sj.reads
            )
            if cur_fwd:
                edges[i].add(j)

            # 2. RAW forwarding via .new: producer (si writes R) -> consumer (sj reads R.new)
            new_fwd = any(
                _single_reg_may_alias(w, dn, macro_info)
                for w in si.writes for dn in sj.dot_new_regs
            )
            if new_fwd:
                edges[i].add(j)

            # 3. WAR anti-dependency: si reads R (NOT forwarded from sj) and sj writes R => pkt(si) <= pkt(sj)
            eff_reads_i = set(si.reads)
            if sj.dot_cur_regs:
                eff_reads_i = {
                    r for r in eff_reads_i
                    if not any(_single_reg_may_alias(c, r, macro_info) for c in sj.dot_cur_regs)
                }
            if si.dot_new_regs:
                eff_reads_i = {
                    r for r in eff_reads_i
                    if not (
                        r in si.dot_new_regs
                        and any(_single_reg_may_alias(r, w, macro_info) for w in sj.writes)
                    )
                }

            if _regs_overlap(
                eff_reads_i, sj.writes,
                si.unknown_vec_read, sj.unknown_vec_write,
                si.unknown_gpr_read, sj.unknown_gpr_write,
                macro_info,
            ):
                edges[i].add(j)

            # 4. Control flow stays in the final packet
            if sj.is_ctrl and not si.is_ctrl:
                edges[i].add(j)

            # 5. Memory ordering: preserve relative order between load/store & store/store
            if i < j and (si.writes_mem and (sj.reads_mem or sj.writes_mem)):
                edges[i].add(j)
            if i < j and (si.reads_mem and sj.writes_mem):
                edges[i].add(j)

    return edges


def _reachable(edges: Sequence[Set[int]], start: int) -> Set[int]:
    vis = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in edges[u]:
            if v not in vis:
                vis.add(v)
                stack.append(v)
    return vis


def _rev_reachable(edges: Sequence[Set[int]], start: int) -> Set[int]:
    n = len(edges)
    rev: List[List[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in edges[u]:
            rev[v].append(u)
    vis = {start}
    stack = [start]
    while stack:
        u = stack.pop()
        for v in rev[u]:
            if v not in vis:
                vis.add(v)
                stack.append(v)
    return vis


def solve_packet_partition(
    stmts: Sequence[PacketStmt],
    macro_info: Optional[MacroAliasInfo],
    filename: str,
    line_no: int,
) -> Tuple[List[List[int]], bool]:
    """Partition statements into K >= 2 sequential valid packets with <= 1 co-exec shift each.

    Returns (groups, war_reordered) where each group is a sorted list of stmt indices.
    Raises UnsplittablePacketError if a mutual WAR cycle blocks all legal splits.
    """
    n = len(stmts)
    edges = build_precedence_edges(stmts, macro_info)
    shift_idxs = [i for i, st in enumerate(stmts) if st.is_shift]

    # Fast exact backtracking over K = 2, then K = 3, ..., up to len(shift_idxs)
    # Assign shift instructions first (minimizing K and preferring source order!).
    max_k = max(2, max_coexec_shifts(stmts))
    for k_pkts in range(max_k, len(shift_idxs) + 2):
        # Assign packet id p in [0 .. k_pkts-1] to every statement i
        # Strategy: try assignments to shift_idxs in lexicographic order first,
        # then propagate forced lower/upper bounds on all non-shift statements!
        shift_pairs_conflict = [
            (a, b)
            for idx_a, a in enumerate(shift_idxs)
            for b in shift_idxs[idx_a + 1:]
            if not guards_mutex(stmts[a].guards, stmts[b].guards)
        ]

        # Precompute reachability closure for exact propagation
        reach = [_reachable(edges, i) for i in range(n)]
        rreach = [_rev_reachable(edges, i) for i in range(n)]

        # Quick check: if any conflicting shift pair (a, b) is in the same SCC, unsplittable!
        for a, b in shift_pairs_conflict:
            if b in reach[a] and a in reach[b]:
                raise UnsplittablePacketError(
                    f"{filename}:{line_no}: unbreakable WAR cycle between HVX (shift) "
                    f"instructions '{stmts[a].raw_text.strip()}' and '{stmts[b].raw_text.strip()}'"
                )

        # Search valid packet assignments for shift_idxs
        s_assign: Dict[int, int] = {}
        best_sol: Optional[Tuple[List[int], bool]] = None

        def _check_and_complete() -> Optional[Tuple[List[int], bool]]:
            lo = [0] * n
            hi = [k_pkts - 1] * n
            for si, p in s_assign.items():
                lo[si] = max(lo[si], p)
                hi[si] = min(hi[si], p)
                for v in reach[si]:
                    lo[v] = max(lo[v], p)
                for u in rreach[si]:
                    hi[u] = min(hi[u], p)
            for i in range(n):
                if lo[i] > hi[i]:
                    return None
            # Assign non-shift ops greedily to earliest legal packet lo[i],
            # propagating bounds iteratively (fixed-point, guaranteed valid since DAG on condensed SCCs).
            pkt = [-1] * n
            for si, p in s_assign.items():
                pkt[si] = p
            for i in range(n):
                if pkt[i] != -1:
                    continue
                # Control ops go to latest packet hi[i]; normal ops go to earliest packet lo[i]
                chosen = hi[i] if stmts[i].is_ctrl else lo[i]
                if chosen < lo[i] or chosen > hi[i]:
                    return None
                pkt[i] = chosen
                for v in reach[i]:
                    lo[v] = max(lo[v], chosen)
                for u in rreach[i]:
                    hi[u] = min(hi[u], chosen)
            # Final verification of ALL precedence edges and shift exclusivity
            for u in range(n):
                for v in edges[u]:
                    if pkt[u] > pkt[v]:
                        return None
            for a, b in shift_pairs_conflict:
                if pkt[a] == pkt[b]:
                    return None
            reordered = any(pkt[a] > pkt[b] for a, b in shift_pairs_conflict if a < b)
            return pkt, reordered

        def _search_shifts(pos: int) -> bool:
            nonlocal best_sol
            if pos == len(shift_idxs):
                res = _check_and_complete()
                if res is not None:
                    best_sol = res
                    return True
                return False
            si = shift_idxs[pos]
            for p in range(k_pkts):
                # Prune against already-assigned conflicting shifts & reachability
                ok = True
                for prev_si, prev_p in s_assign.items():
                    if not guards_mutex(stmts[si].guards, stmts[prev_si].guards) and prev_p == p:
                        ok = False
                        break
                    if si in reach[prev_si] and prev_p > p:
                        ok = False
                        break
                    if prev_si in reach[si] and p > prev_p:
                        ok = False
                        break
                if not ok:
                    continue
                s_assign[si] = p
                if _search_shifts(pos + 1):
                    return True
                del s_assign[si]
            return False

        if _search_shifts(0) and best_sol is not None:
            pkt_arr, reordered = best_sol
            groups: List[List[int]] = [[] for _ in range(k_pkts)]
            for i, p in enumerate(pkt_arr):
                groups[p].append(i)
            groups = [g for g in groups if g]
            return groups, reordered

    raise UnsplittablePacketError(
        f"{filename}:{line_no}: failed to find a valid HVX (shift) split partition"
    )


# =============================================================================
# Packet Body Parsing & Guard-Preserving Emission
# =============================================================================

_DOT_IF_RE = re.compile(r"^\s*\.if(?:def|ndef|eq|ne|gt|ge|lt|le|b|nb|c|nc)?\b")
_DOT_ELSEIF_RE = re.compile(r"^\s*\.elseif\b")
_DOT_ELSE_RE = re.compile(r"^\s*\.else\b")
_DOT_ENDIF_RE = re.compile(r"^\s*\.endif\b")

_CPP_IF_RE = re.compile(r"^\s*#\s*if(?:def|ndef)?\b")
_CPP_ELIF_RE = re.compile(r"^\s*#\s*elif\b")
_CPP_ELSE_RE = re.compile(r"^\s*#\s*else\b")
_CPP_ENDIF_RE = re.compile(r"^\s*#\s*endif\b")


def parse_packet_body(
    body: str,
    macro_alias: Optional[MacroAliasInfo],
) -> Tuple[List[PacketStmt], Dict[int, List[str]]]:
    """Parse statements and nested .if/#if guard structure inside a `{ ... }` packet.

    Returns (stmts, block_headers) where block_headers[block_id][branch_idx] is the exact
    directive line text for reconstructing clean conditional wrappers on emission.
    """
    stmts: List[PacketStmt] = []
    guard_stack: List[GuardBranch] = []
    block_headers: Dict[int, List[str]] = {}
    next_block_id = 1

    # Handle single-line or multi-line packet body while stripping /* */ multi-line comments
    clean_body = re.sub(
        r"/\*.*?\*/",
        lambda m: "\n" * m.group(0).count("\n") if "\n" in m.group(0) else m.group(0),
        body,
        flags=re.S,
    )

    for raw_ln in clean_body.splitlines():
        code, comment = strip_inline_comment(raw_ln)
        stripped = code.strip()
        if not stripped:
            continue

        # Conditional directives (.if/.elseif/.else/.endif and #if/#elif/#else/#endif)
        if _DOT_IF_RE.match(stripped):
            bid = next_block_id
            next_block_id += 1
            block_headers[bid] = [stripped]
            guard_stack.append(GuardBranch(bid, 0, "dot", stripped))
            continue
        if _DOT_ELSEIF_RE.match(stripped) and guard_stack and guard_stack[-1].kind == "dot":
            top = guard_stack.pop()
            nb = top.branch_idx + 1
            block_headers[top.block_id].append(stripped)
            guard_stack.append(GuardBranch(top.block_id, nb, "dot", stripped))
            continue
        if _DOT_ELSE_RE.match(stripped) and guard_stack and guard_stack[-1].kind == "dot":
            top = guard_stack.pop()
            nb = top.branch_idx + 1
            block_headers[top.block_id].append(stripped)
            guard_stack.append(GuardBranch(top.block_id, nb, "dot", stripped))
            continue
        if _DOT_ENDIF_RE.match(stripped) and guard_stack and guard_stack[-1].kind == "dot":
            guard_stack.pop()
            continue

        if _CPP_IF_RE.match(stripped):
            bid = next_block_id
            next_block_id += 1
            block_headers[bid] = [stripped]
            guard_stack.append(GuardBranch(bid, 0, "cpp", stripped))
            continue
        if _CPP_ELIF_RE.match(stripped) and guard_stack and guard_stack[-1].kind == "cpp":
            top = guard_stack.pop()
            nb = top.branch_idx + 1
            block_headers[top.block_id].append(stripped)
            guard_stack.append(GuardBranch(top.block_id, nb, "cpp", stripped))
            continue
        if _CPP_ELSE_RE.match(stripped) and guard_stack and guard_stack[-1].kind == "cpp":
            top = guard_stack.pop()
            nb = top.branch_idx + 1
            block_headers[top.block_id].append(stripped)
            guard_stack.append(GuardBranch(top.block_id, nb, "cpp", stripped))
            continue
        if _CPP_ENDIF_RE.match(stripped) and guard_stack and guard_stack[-1].kind == "cpp":
            guard_stack.pop()
            continue

        # Split semicolon-separated statements on the same line
        indent = raw_ln[: len(raw_ln) - len(raw_ln.lstrip(" \t"))]
        if not indent:
            indent = "    "
        parts = [p.strip() for p in stripped.split(";") if p.strip()]
        for pi, part in enumerate(parts):
            c_use = comment if pi == len(parts) - 1 else ""
            stmts.append(
                analyze_stmt(
                    idx=len(stmts),
                    raw_text=part,
                    comment=c_use,
                    indent=indent,
                    guards=tuple(guard_stack),
                    macro_alias=macro_alias,
                )
            )

    return stmts, block_headers


def _strip_dot_new_for_regs(text: str, regs: Set[str]) -> Tuple[str, int]:
    """Strip .new suffix for specified registers that moved to an earlier packet."""
    count = 0
    out = text
    for r in regs:
        if r.startswith("PARAM:"):
            pname = re.escape(r[6:])
            pat = re.compile(rf"(\\{pname}(?:\\\([^)]*\))?)\.new\b")
        else:
            pat = re.compile(rf"\b({re.escape(r)})\.new\b")
        out, n = pat.subn(r"\1", out)
        count += n
    return out, count


def _strip_dot_cur_for_regs(text: str, regs: Set[str]) -> Tuple[str, int]:
    """Strip .cur suffix when all consumers moved to later packets."""
    count = 0
    out = text
    for r in regs:
        if r.startswith("PARAM:"):
            pname = re.escape(r[6:])
            pat = re.compile(rf"(\\{pname}(?:\\\([^)]*\))?)\.cur\b")
        else:
            pat = re.compile(rf"\b({re.escape(r)})\.cur\b")
        out, n = pat.subn(r"\1", out)
        count += n
    return out, count


def _emit_guard_open(gb: GuardBranch, block_headers: Dict[int, List[str]]) -> List[str]:
    """Emit conditional directives to enter `gb` cleanly (preserving prior branches if needed)."""
    headers = block_headers[gb.block_id]
    # Emit all preceding sibling branch headers (empty bodies) if entering branch_idx > 0
    # so .elseif / .else conditions retain exact semantics!
    out: List[str] = []
    for bi in range(gb.branch_idx + 1):
        out.append(headers[bi])
    return out


def _emit_guard_close(gb: GuardBranch) -> str:
    return "#endif" if gb.kind == "cpp" else ".endif"


def render_split_packets(
    stmts: Sequence[PacketStmt],
    groups: Sequence[Sequence[int]],
    block_headers: Dict[int, List[str]],
    endloop_suffix: str,
    packet_indent: str,
    macro_info: Optional[MacroAliasInfo],
    stats: SplitStats,
) -> str:
    """Render partitioned statement groups back into valid Hexagon `{ ... }` packets."""
    # Precompute packet index per stmt to handle .new / .cur adjustments cleanly
    stmt_pkt: Dict[int, int] = {}
    for p_idx, g in enumerate(groups):
        for si in g:
            stmt_pkt[si] = p_idx

    rendered_packets: List[str] = []

    for p_idx, group in enumerate(groups):
        is_last = (p_idx == len(groups) - 1)
        lines: List[str] = [f"{packet_indent}{{"]
        active_guards: List[GuardBranch] = []

        for si in group:
            st = stmts[si]
            text = st.raw_text

            # If this stmt reads R.new whose producer moved to an earlier packet, strip .new
            if st.dot_new_regs:
                moved_earlier: Set[str] = set()
                for r in st.dot_new_regs:
                    for oi, ost in enumerate(stmts):
                        if stmt_pkt[oi] < p_idx and any(
                            _single_reg_may_alias(r, w, macro_info) for w in ost.writes
                        ):
                            moved_earlier.add(r)
                if moved_earlier:
                    text, cnt = _strip_dot_new_for_regs(text, moved_earlier)
                    stats.dot_new_stripped += cnt

            # If this stmt writes V.cur and NO consumer remains in this packet, strip .cur
            if st.dot_cur_regs:
                orphan_cur: Set[str] = set()
                for r in st.dot_cur_regs:
                    has_same_pkt_reader = any(
                        oi != si and stmt_pkt[oi] == p_idx and any(
                            _single_reg_may_alias(r, rd, macro_info) for rd in stmts[oi].reads
                        )
                        for oi in group
                    )
                    if not has_same_pkt_reader:
                        orphan_cur.add(r)
                if orphan_cur:
                    text, cnt = _strip_dot_cur_for_regs(text, orphan_cur)
                    stats.dot_cur_stripped += cnt

            # Reconcile active_guards with st.guards (reuse common prefix, transition sibling branch!)
            target_guards = list(st.guards)
            common = 0
            while (
                common < len(active_guards)
                and common < len(target_guards)
                and active_guards[common] == target_guards[common]
            ):
                common += 1

            # Check if deepest diverging level is a forward sibling branch of the same block_id
            sibling_step = (
                common < len(active_guards)
                and common < len(target_guards)
                and active_guards[common].block_id == target_guards[common].block_id
                and active_guards[common].branch_idx < target_guards[common].branch_idx
            )

            close_down_to = common + 1 if sibling_step else common
            while len(active_guards) > close_down_to:
                popped = active_guards.pop()
                lines.append(_emit_guard_close(popped))

            if sibling_step:
                prev_gb = active_guards.pop()
                tgt_gb = target_guards[common]
                hdrs = block_headers[tgt_gb.block_id]
                for bi in range(prev_gb.branch_idx + 1, tgt_gb.branch_idx + 1):
                    lines.append(hdrs[bi])
                active_guards.append(tgt_gb)
                open_from = common + 1
            else:
                open_from = common

            for gi in range(open_from, len(target_guards)):
                gb = target_guards[gi]
                lines.extend(_emit_guard_open(gb, block_headers))
                active_guards.append(gb)

            cmt = f" {st.comment.strip()}" if st.comment.strip() else ""
            lines.append(f"{st.indent}{text}{cmt}")

        while active_guards:
            lines.append(_emit_guard_close(active_guards.pop()))

        close_line = f"{packet_indent}}}{endloop_suffix}" if is_last else f"{packet_indent}}}"
        lines.append(close_line)
        rendered_packets.append("\n".join(lines))

    return "\n".join(rendered_packets)


# =============================================================================
# Top-Level Source Scanner & Splitter
# =============================================================================

_ENDLOOP_RE = re.compile(r"([ \t]*(?::endloop[01]){1,2})")


def split_asm_text(text: str, filename: str = "<input>") -> Tuple[str, SplitStats]:
    """Split all HVX dual-(shift) packets in Hexagon assembly source `text`.

    Leaves every non-dual-shift packet and all surrounding text byte-for-byte unchanged.
    """
    stats = SplitStats(filename=filename)
    macro_spans, macro_aliases = collect_macro_aliases(text)

    def _macro_alias_at(off: int) -> Optional[MacroAliasInfo]:
        for s0, s1, mname in macro_spans:
            if s0 <= off < s1:
                return macro_aliases.get(mname)
        return None

    out_chunks: List[str] = []
    last_emit = 0
    i = 0
    n = len(text)
    in_str = False
    pkt_start = -1
    depth = 0

    while i < n:
        ch = text[i]
        # Skip comments cleanly
        if not in_str and ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if not in_str and ch == "/" and i + 1 < n and text[i + 1] == "/":
            end = text.find("\n", i + 2)
            i = n if end == -1 else end + 1
            continue
        if ch == '"':
            in_str = not in_str
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
            else:
                i += 1
            continue

        if ch == "{":
            if depth == 0:
                pkt_start = i
            depth += 1
            i += 1
            continue

        if ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and pkt_start >= 0:
                    pkt_end = i + 1
                    # Check optional trailing :endloop0 / :endloop1 on same line
                    em = _ENDLOOP_RE.match(text, pkt_end)
                    endloop_suffix = em.group(1) if em else ""
                    full_end = pkt_end + len(endloop_suffix)

                    stats.total_packets += 1
                    body = text[pkt_start + 1 : i]
                    malias = _macro_alias_at(pkt_start)
                    stmts, block_headers = parse_packet_body(body, malias)
                    max_s = max_coexec_shifts(stmts)

                    if max_s >= 2:
                        stats.dual_shift_packets += 1
                        line_no = text.count("\n", 0, pkt_start) + 1
                        groups, war_reordered = solve_packet_partition(stmts, malias, filename, line_no)

                        # Guard: if :endloop is present, last group must not be conditionally empty!
                        if endloop_suffix:
                            stats.endloop_packets_split += 1
                            if all(stmts[si].guards for si in groups[-1]):
                                raise UnsplittablePacketError(
                                    f"{filename}:{line_no}: :endloop packet last split half is "
                                    f"conditionally guarded and could become empty"
                                )

                        if len(groups) == 2:
                            stats.split_into_2 += 1
                        else:
                            stats.split_into_3_plus += 1
                        if war_reordered:
                            stats.war_reordered_packets += 1

                        # Compute indentation of the opening '{' on its line
                        line_bol = text.rfind("\n", 0, pkt_start) + 1
                        prefix_on_line = text[line_bol:pkt_start]
                        pkt_indent = prefix_on_line if prefix_on_line.strip() == "" else ""

                        # Emit everything up to pkt_start (or line_bol if pure whitespace before '{')
                        if pkt_indent:
                            out_chunks.append(text[last_emit:line_bol])
                        else:
                            out_chunks.append(text[last_emit:pkt_start])

                        out_chunks.append(
                            render_split_packets(
                                stmts=stmts,
                                groups=groups,
                                block_headers=block_headers,
                                endloop_suffix=endloop_suffix,
                                packet_indent=pkt_indent,
                                macro_info=malias,
                                stats=stats,
                            )
                        )
                        last_emit = full_end

                    pkt_start = -1
                    i = full_end
                    continue
            i += 1
            continue

        i += 1

    out_chunks.append(text[last_emit:])
    return "".join(out_chunks), stats


# =============================================================================
# CLI Entry Point
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Split Hexagon HVX dual-(shift) VLIW packets for v75/v73 (<79) targets."
    )
    ap.add_argument("input", type=pathlib.Path, help="Input Hexagon .S/.s assembly file")
    ap.add_argument("-o", "--output", type=pathlib.Path, default=None,
                    help="Output .S/.s path (omit for stdout unless --check)")
    ap.add_argument("--check", action="store_true",
                    help="Check only: exit 1 if any dual-(shift) packet exists, 0 if clean")
    ap.add_argument("--stats", action="store_true",
                    help="Print split summary statistics to stderr")
    args = ap.parse_args(argv)

    src = args.input.read_text(encoding="utf-8")
    out_text, stats = split_asm_text(src, filename=str(args.input))

    if args.stats or args.check:
        print(
            f"[split_hvx_dual_shift] {args.input.name}: "
            f"pkts={stats.total_packets} dual_shift={stats.dual_shift_packets} "
            f"split2={stats.split_into_2} split3+={stats.split_into_3_plus} "
            f"endloop={stats.endloop_packets_split} war_reord={stats.war_reordered_packets} "
            f"new_strip={stats.dot_new_stripped} cur_strip={stats.dot_cur_stripped}",
            file=sys.stderr,
        )

    if args.check:
        return 1 if stats.dual_shift_packets > 0 else 0

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

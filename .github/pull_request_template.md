## Summary
<!-- What does this PR change, and why? Link the claimed GitHub Issue. -->
- Closes / Refs: #
- Scope: `feat` | `fix` | `perf` | `quant` | `docs`
- Wiring status: <!-- Wired into live execution | Standalone / offline component -->

## Contributor & AI Agent Attribution
<!-- Check all that apply and note provider/model/role for cross-provider accountability. -->
- [ ] Human contributor (`@handle` — role: )
- [ ] AI coding agent participated:
  - Provider / Model: <!-- e.g., OpenAI Codex / gpt-5, Anthropic Claude Code / claude-..., Google Gemini / gemini-..., GitHub Copilot -->
  - Role(s): <!-- Planner | Author | Reviewer | Offline Test | Hardware Verification -->

## Cross-Provider Handoff Notes (if applicable)
<!-- Leave concise facts so another human or AI can review or continue cleanly without chat history. -->
- **Completed:**
- **Explicitly unverified in this environment:**
- **Risks / dead ends encountered:**
- **Next step after merge:**

## Evidence & Full-System Cost Accounting
<!-- Required for perf, kernel, or codec PRs. Clearly label OFFLINE SIMULATOR vs. LIVE SILICON vs. REPLICATED HARNESS. Never use synthetic-only inputs as perf justification. -->
- **Real-data ceiling check:**
- **Metric A/B (idle hardware, stock clocks first, include `tok/s/GHz` & battery/SoC `ΔT`):**
- **Compute vs. DMA contention:**
- **Memory delta (`dma_buf` / VRAM / host RAM / `VmRSS`):**
- **Sync / blocking stalls introduced or removed:**
- **Batch / interconnect scaling notes:**
- **Quality / parity check (golden `cos`, `top1`, `top5`, `rollback_exact`, `KLD`, `max_abs`):**

## Verification Checklist
- [ ] Read [`AGENTS.md`](../AGENTS.md) and checked [`BUGS_AND_SILICON_ERRATA.md`](../BUGS_AND_SILICON_ERRATA.md) & [`docs/NO_GO_GRAVEYARD.md`](../docs/NO_GO_GRAVEYARD.md).
- [ ] Focused diff scoped strictly to the claimed Issue (no unrelated refactors or overwritten immutable baselines).
- [ ] Host CPU build & unit tests pass across touched pillars (`src/`, `src_img/`, `src_ocr/`, `src_audio/`, `src_reflex/`) — or N/A (`docs`).
- [ ] Android ARM64 Play JNI `.so` libraries have `0` warnings, `16 KB` `PT_LOAD` (`0x4000`), `0` vendor `DT_NEEDED`, `0` `RPATH`/`RUNPATH`, and matching frozen JNI exports; standalone `q4-npu` CLI has exact `4 NEEDED` (`libcdsprpc.so`, `libdl.so`, `libm.so`, `libc.so`) — or N/A.
- [ ] Hexagon `v85`/`v81`/`v79` DSP skeletons have `0` warnings, exact `e_flags`, `0 DT_NEEDED`, `0/0/0/0/0` hazards, `allocframe <= 4096 B` (`tests/check_asm.py --strict-needed --strict-qf32-phi --max-frame-bytes 4096`), and `test_golden_host --unit-only` passes — or N/A.
- [ ] Container/IPC ABI v1.0 remains backward-compatible (or breaking change was pre-approved by a maintainer).
- [ ] License clean: `SPDX-License-Identifier: Apache-2.0` on new files, `NOTICE` updated if reusing permissive code/specs, **zero** GPL/AGPL/LGPL/OOML/CC-BY-NC/unlicensed code or weights.
- [ ] DCO sign-off included on commits (`Signed-off-by:`).
- [ ] Pre-push privacy scan clean: zero binaries/weights, secrets/tokens, local absolute paths, OS usernames, hostnames, MACs, private LAN IPs, device serials, ADB mDNS IDs, or cloud proxy URLs/IDs.
- [ ] `HANDOFF.md` updated *only* if a project-wide milestone or baseline changed; provider stubs (`CLAUDE.md`, `GEMINI.md`, `.github/copilot-instructions.md`) kept thin.

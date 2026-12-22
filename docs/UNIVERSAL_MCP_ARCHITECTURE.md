<!-- SPDX-License-Identifier: Apache-2.0 -->
# Harmony Universal MCP Architecture (Cross-Repo Specification)

This document specifies Harmony's bidirectional **Universal Model Context Protocol (MCP)** architecture across all three decoupled repositories:

1. **Inference Engine (`harmony-hexagon-v81`, *this repo*):** Prefix-cache-stable tool declarations (`mcp__<handle>__<tool>`), token-exact `Q4V1` `448×256` (`112`-token) screen perception, and bare-metal `Waraqa v1` Arabic OCR (`< 30 MB` RAM).
2. **Android 16 Mobile Client (`harmony-android`):** Bidirectional MCP node acting simultaneously as the on-device **`@me` local `/mcp` server** and a universal **remote MCP client** (`@pc`, `@mac`, `@server`, `@<any>`).
3. **Desktop / Server Companion (`midhatn/harmony_mcp` `v1.1.0` LIVE):** Pure-Go (`CGO_ENABLED=0`) cross-platform Windows/macOS/Linux companion server (`5/5` OS/arch, `72/72` Windows / `43` Linux `-race` PASS), Set-of-Mark GUI controller, pure-Go VP8L WebP encoder, and embedded `stdio` MCP Hub.

---

## 1. End-to-End Bidirectional Topology

```mermaid
flowchart LR
    subgraph Phone["Android 16 Snapdragon Flagship (harmony-android + harmony-hexagon-v81)"]
        ENG["Qwen4-35B-A3B Engine\n(sorted mcp__<handle>__<tool>\n+ Q4V1 112-tok ViT + Waraqa OCR)"]
        CLIENT["Universal MCP Client\n(3-era auto-negotiation,\nOAuth 2.1 PKCE + PIN,\nSHA-256 rug-pull quarantine)"]
        ME["@me Local /mcp Server\n(Origin/Host 403 guard,\nchunked HTTP/1.1 bodies)"]
        ENG <--> CLIENT
        ENG <--> ME
    end

    subgraph Companion["Desktop / Server Companion (midhatn/harmony_mcp, CGO_ENABLED=0)"]
        TLS["--lan ECDSA P-256 TLS + TOFU + mDNS\nOR --tunnel tailscale-serve"]
        GUI["GUI & Vision Tools\n(448x256 112-vtok, 64-bit dHash,\nSet-of-Mark ui_click, Job/PGID cancel)"]
        HUB["Embedded stdio MCP Hub\n(/mcp/s/{name} + 3-tool meta-router)"]
        TLS --> GUI
        TLS --> HUB
    end

    EXT["External Local / Remote MCP Clients\n(IDE, CLI, Agent Frameworks)"] <-->|"Streamable HTTP / SSE"| ME
    CLIENT <-->|"Private LAN TLS or Tailscale Serve\n(followRedirects=false)"| TLS
    HUB <-->|"Lazy-spawned stdio child processes"| STDIO["Local stdio MCP Servers\n(Git, DB, Browser, Filesystem, ...)"]
```

---

## 2. Pillar 1 — Inference Engine (`harmony-hexagon-v81`)

### 2.1 Prefix-Cache-Stable Sorted `mcp__<handle>__<tool>` Namespacing

Every remote MCP tool exposed to `Qwen4-35B-A3B` is normalized to the immutable namespace:

```text
mcp__<handle>__<tool>
```

- **Deterministic Lexicographic Ordering:** Tools across all connected servers (`@pc`, `@mac`, `@server`, `@<any>`) are sorted deterministically by `(handle, tool_name)` before formatting the system prompt and tool schema block.
- **Sticky `L0` Prefix Cache Preservation:** Because `src/prefix_cache.c` keys sticky `Q4_PC_ANCHOR_SYSTEM` (`L0`) checkpoints by exact SHA-256 over the system-prompt token sequence, stable lexicographic tool ordering guarantees **byte-identical system prefixes** across multi-turn sessions — avoiding costly prompt re-prefill whenever tool catalogs remain unchanged.
- **Collision & Spoofing Prevention:** Prefixing with the server's unique handle slug prevents a remote server from shadowing built-in local tools or impersonating another server's tool name.

### 2.2 Token-Exact `Q4V1` `448×256` (`112`-Token) Perception & `Waraqa` OCR

- **`Q4V1` 27-Layer `Q8_0` ViT (`src/vision_enc.c`):** Harmony's native vision tower operates on `32×32` merged visual patches. A `1920×1080` desktop capture resized cleanly to **`448×256`** maps to an exact **`14 × 8 = 112` visual tokens** (`target_tokens=112`), eliminating aspect-distortion padding waste while keeping multimodal screen turns fast and low-latency.
- **Co-Resident `Waraqa` Arabic OCR (`src_ocr/`):** When a captured desktop window or zoomed ROI contains dense Arabic or bilingual document text, `libharmony_ocr_engine.so` (`302 KB`, ARM64 `SMMLA`/`SDOT`, `< 30 MB` RAM, pure-C11 searchable PDF 1.4) extracts exact text (`0.00%` CER on verified Arabic book pages) **without unloading `Qwen4` from Hexagon NPU memory**, feeding clean grounded text directly into the active reasoning context.

---

## 3. Pillar 2 — Android 16 Bidirectional MCP Node (`harmony-android`)

### 3.1 `@me` Local `/mcp` Server (`McpLocalServer.kt`)

Harmony exposes on-device capabilities cleanly over a local `/mcp` endpoint (`@me`) so trusted local tools or companion orchestrators can interact with the phone safely:

- **DNS-Rebinding Protection (`403 Forbidden`):** Implements MCP `2025-11-25` and `2026-07-28` host/origin validation. Every request validates both `Host` and `Origin` headers against loopback (or explicitly enabled private LAN / Tailscale allowlists), returning HTTP **`403 Forbidden`** on any unrecognized `Host` or `Origin`.
- **Full HTTP/1.1 Chunked Body Support:** Decodes `Transfer-Encoding: chunked` JSON-RPC 2.0 request bodies natively without requiring fixed `Content-Length` framing from streaming MCP clients.

### 3.2 Universal Remote MCP Client (`@pc`, `@mac`, `@server`, `@<any>`)

Implemented across `McpProtocol.kt`, `McpAuthAndSecurity.kt`, `McpServerStore.kt`, and `McpToolBridge.kt`:

| Layer | Implemented Mechanism | Security & Interop Guarantee |
| :--- | :--- | :--- |
| **3-Era Protocol Auto-Negotiation** | Automatically negotiates **`2026-07-28`** (`DISCOVER_2026`) -> **`2025-11-25` / `2025-06-18` / `2025-03-26`** (`STREAMABLE_HTTP_2025`) -> **`2024-11-05`** (`LEGACY_SSE_2024` HTTP+SSE fallback) | Connects seamlessly to both newest Streamable HTTP servers and legacy SSE servers with zero manual protocol flags |
| **OAuth 2.1 PKCE + 6-Digit PIN** | RFC 9728 Protected Resource Metadata discovery + OAuth 2.1 PKCE (`S256`) + single-use 6-digit Pairing PIN (`OAUTH_PKCE_PIN`); credentials persisted via `SecureKeyVault` | Zero static plaintext passwords; short-lived pairing PIN binds mobile client to desktop companion |
| **3-Tier Cleartext & Anti-SSRF Interceptor** | Custom OkHttp DNS + interceptor permits cleartext HTTP **strictly** to loopback, RFC 1918 private LAN, Tailscale CGNAT, `.local`, and `.ts.net`; public internet targets require HTTPS and hard-block private/loopback DNS resolutions | Prevents accidental public cleartext leakage and blocks DNS-rebinding SSRF pivots |
| **Zero Automatic Redirects** | **`followRedirects(false)`** and `followSslRedirects(false)` enforced on MCP OkHttp client | Prevents open-redirect attacks from leaking `Authorization: Bearer` headers or jumping across private/public boundaries |
| **SHA-256 Rug-Pull Quarantine** | Pins SHA-256 digests of approved tool schemas/descriptions per `(server, tool)`; any silent mutation automatically adds the tool to `quarantinedTools` | Quarantined tools **NEVER auto-allow** — execution pauses for explicit user re-approval before invoking a modified tool |
| **Randomized-Nonce Prompt-Injection Fencing** | Wraps every remote tool output in `<untrusted_mcp_output nonce="<random>" server="<handle>" tool="<name>"> ... </untrusted_mcp_output>` | Prevents untrusted remote payloads from closing structural tags or spoofing system/tool control boundaries |
| **Standard `mcpServers` JSON Import** | Parses standard desktop `mcpServers` JSON blocks directly into `McpServerStore` | 1-step portability from existing desktop MCP configurations |

---

## 4. Pillar 3 — Pure-Go Companion Server & Hub (`midhatn/harmony_mcp`)

Built strictly with **`CGO_ENABLED=0`** across Windows, macOS, and Linux, `harmony-mcp` requires zero native C runtime dependencies and zero browser automation bloat.

### 4.1 Zero-Exposure Private Networking (`--lan` & `--tunnel tailscale-serve`)

- **Local LAN Mode (`--lan`, `internal/lan/`):**
  - Automatically generates and persists a self-signed **ECDSA P-256** TLS certificate (`EnsureSelfSignedCert`) with **SHA-256 TOFU (Trust-On-First-Use)** fingerprint verification and QR pairing.
  - Advertises `_mcp._tcp.local.` via a zero-dependency RFC 6762 / DNS-SD UDP multicast mDNS responder (`MDNSAdvertiser`) for zero-typing phone discovery.
- **Private Tailnet Mode (`--tunnel tailscale-serve`, `internal/tunnel/`):**
  - Wraps `tailscale serve --https=443` against local loopback to expose a valid tailnet-only HTTPS endpoint reachable strictly inside the user's WireGuard tailnet (zero public internet exposure).
  - Public tunnels (`--tunnel tailscale` Funnel, `ngrok`, `cloudflared`) are strictly opt-in and always protected by OAuth 2.1 + single-use 6-digit Pairing PIN on `/mcp`, `/mcp/s/{name}`, `/api/v1/events`, and `/api/v1/control`.

### 4.2 Bandwidth-Optimal Screen Perception & Set-of-Mark Control (`pkg/tools/gui/`, `internal/platform/vision.go`)

1. **Exact Visual-Token Sizing:** `screen_capture(target_tokens=112, som=true, compact=true, skip_if_unchanged=true)` computes `32×32`-aligned dimensions (`448×256` = `112` visual tokens for `1920×1080`) matching Harmony's `Q4V1` ViT grid 1:1.
2. **Pre-Overlay 64-Bit `dHash` Deduplication (`skip_if_unchanged=true`):** Computes a 64-bit perceptual difference hash (`dHash`) *before* rendering Set-of-Mark badges. If the Hamming distance against `prev_frame_hash` is within threshold, the tool returns `{unchanged: true}` with **zero image bytes transmitted** and zero ViT tokens spent.
3. **Post-Downscale Set-of-Mark Actuation (`ui_click(som_id=k)`):** Renders crisp `[1]..[N]` accessibility badges after downscaling alongside a compact text legend (`[1] Button "Run Tests"`), allowing the model to click directly via **`ui_click(som_id=k)`** or batched `gui_batch` (`som_click`) without fragile pixel-coordinate guessing.
4. **Native-Resolution ROI Zoom (`zoom_som_id=k`):** When inspecting dense text, small stack traces, or Arabic text, requests a lossless 1:1 crop around element `k` for `Q4V1` or `Waraqa` OCR.

### 4.3 Deterministic Process-Tree Cancellation (`pkg/tools/shell/`)

Every shell/tool subprocess spawned by `harmony-mcp` enforces complete descendant-tree cleanup on timeout or user kill switch:

- **Windows (`job_windows.go`):** Assigns every spawned process to a dedicated **Win32 Job Object** (`CreateJobObject` + `JobObjectExtendedLimitInformation` + `AssignProcessToJobObject`) and tears down the entire process tree atomically via `TerminateJobObject` — zero orphaned grandchildren.
- **Linux & macOS (`job_other.go`):** Spawns commands in isolated process groups (`SysProcAttr{Setpgid: true}`) and signals the entire process group (`-pgid`) on cancellation.

### 4.4 Embedded Universal `stdio` MCP Hub (`internal/hub/`)

To avoid overwhelming mobile context windows or requiring separate HTTP wrappers for legacy `stdio` MCP servers, `harmony-mcp` embeds a universal `stdio` MCP Hub with lazy process spawning and idle reaping:

- **Per-Server Direct Endpoints (`/mcp/s/{name}`):** Proxies any configured `stdio` MCP server as an isolated Streamable HTTP endpoint behind the same OAuth 2.1 + TLS/tailnet guard.
- **Constant-Context 3-Tool Meta-Router:** Exposes any number of downstream `stdio` servers through exactly three constant-cost tools — **`hub_list_servers`**, **`hub_search_tools`**, and **`hub_call_tool`** — keeping `Qwen4`'s system prompt compact and `L0` prefix-cache hit rate high even with dozens of attached desktop servers.

---

## 5. Cross-References

- Verification boundary & build gates: [`TRUST.md`](../TRUST.md)
- Parallel Multi-Agent Phase 3 ABI (`q4_agent_pool.h` & NOCA scheduler): [`PARALLEL_MULTI_AGENT_ABI.md`](PARALLEL_MULTI_AGENT_ABI.md)
- Play Store compliance, zero-Developer-Options default & 3-repo OIDC provenance: [`PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md`](PLAY_COMPLIANCE_AND_SECURITY_BOUNDARY.md)

---

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](../LICENSE) and [`NOTICE`](../NOTICE).

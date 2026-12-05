# ADR 0001 — Desktop host and engine transport

- **Status:** Accepted (M0)
- **Date:** 2026-12-05

## Context

TinyTrain is a fully offline, CPU-only desktop app whose ML engine is written in Python
(scikit-learn). We must bundle a Python runtime and ship a single installer that works with no
network access. The team is one solo full-time developer on Windows.

Candidate desktop hosts: Electron + React/TypeScript, Tauri v2 + React/TypeScript, and
PySide6/Qt. The four-agent research pass recommended Tauri for size, Electron for
simplicity/offline reliability, and PySide6 for lowest footprint/single language.

## Decision

Use **Electron + React + TypeScript** for the desktop host, and a **Python sidecar** that speaks
**NDJSON JSON-RPC 2.0 over stdio**.

Rationale:

- Electron bundles Chromium and Node, so the app is **offline by construction** (no WebView2
  dependency, no runtime downloads).
- Mature **electron-builder** packaging and first-class **Playwright** end-to-end testing.
- No Rust toolchain; fewer moving parts for a solo developer.
- The Python runtime dominates installer size (~300–450 MB) anyway, so Tauri's smaller shell is
  a secondary benefit.
- Stdio transport avoids ports, firewall prompts, auth tokens, and network exposure.

## Consequences

- Larger base installer and idle RAM than Tauri/PySide6; acceptable for the target hardware.
- We must supervise the sidecar ourselves (spawn, handshake, crash/restart, kill-tree).
- If installer size or security posture later becomes critical, a Tauri host can reuse the same
  contracts and engine by swapping only the host layer. `packages/ui` stays host-agnostic.

## Alternatives considered

- **Tauri v2:** smaller shell and stronger capability security, but adds Rust, WebView2 runtime
  concerns for air-gapped installs, and a less mature E2E story.
- **PySide6:** single-language and lowest RAM, but weaker web-style UX/test tooling and a larger
  rewrite risk if the team later wants a web UI.

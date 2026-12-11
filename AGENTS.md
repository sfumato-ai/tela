# `tela` Agent Instructions

> **External contributor or coding agent?** Start with **[CONTRIBUTING.md](CONTRIBUTING.md)**.

## Read First

Before editing `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, Code Judo, layer boundaries, RAII, Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]`, `perf_lint.py`, and `nsys`.

## House Personas

C++/CUDA personas read `docs/CODING_STYLE.md` first (never external coding/style skills under `~/.agents/skills/...`) and run repo-local scripts; maintainer loop agents still use `local-artifacts` for `/gh-check`.

| Agent | Use When |
| :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Default C++20/CUDA implementation & visual verification standard. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-PR / pre-merge structural & hygiene audit. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | External PR gatekeeper, scorer (`0–10`), & merge router. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Issue triage, Iron Repro Law, and Anti-Band-Aid fixes. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Spec/architecture panel (run in parallel with Maintainability + Extensibility before coding). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Single source of truth, RAII, atomic commits, CUDA/thread safety. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Multi-model boundaries, Rule of Two, C ABI, Windows portability. |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | Any `.cu`/`.cuh` kernel edit: Cold-L2 Graph `% SOL`, `0` hot spills, `racecheck.sh`. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`perf`/`compute-sanitizer`, OOM/race audits. |

## Single-Source-of-Truth Runbooks

- **Pre-PR loop, Model-Agnostic Placement, Build & Local Gates:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Visual vs. Non-Visual Paths (fail-closed) & Escalation Matrix:** [docs/HOUSE/GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md)
- **Structural Audit Trigger & Blocker Ratings:** [docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)
- **Canonical Visual Gate & H3 Prompt Gate:** [docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md#canonical-visual-gate)
- **Maintainer Autonomous Loop, `gh_poll.py`, Workstation Locks & Post-Merge Cleanup:** [docs/HOUSE/PROFESSOR_LOOP_PROMPT.md](docs/HOUSE/PROFESSOR_LOOP_PROMPT.md)

## Audience-Split Explanations

- **Francesco chat, `/gh-check`, & user issue replies:** Proactive plain first-year CS English (~150–250 words; zero ML/CUDA jargon, raw math, or `file:line`; define proper names like `Spark` inline once).
  Cover 4 beats in order: (1) What works today, (2) The problem, (3) What this changes, (4) What it buys & tradeoffs.
- **Technical reviews (`GENERAL_OF_PRS`, `BIG_CHIEF_UNSLOP`, PR proofs):** Keep exact `file:line`, CLI flags, and measured metrics.

## Pre-Merge Gates & Code Discipline

- **Build & verification (SSOT):** Run **[CONTRIBUTING.md Step 2](CONTRIBUTING.md#step-2--build--local-gates)** in order (static lints → full Release build → CPU/L0/spill/racecheck/roofline/memory gates).
- **Code & benchmark discipline:** Check prior art (`transformers`, `llama.cpp`, `vLLM`, `ComfyUI`); read live callers first; add a general regression test per fix (`docs/CODING_STYLE.md` §6); apples-to-apples timings only.

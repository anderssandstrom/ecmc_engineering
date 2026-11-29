# Phase 5 — Release and operational robustness

Baseline: Phase 4 integrated offline CI passed at 0e8aadc1a9d1bad006b628e5cc1d9f8a72c16377.
Mechanical runtime acceptance remains experimental and is tracked separately.

| Milestone | Scope | Gate |
|---|---|---|
| 5.1 Installation | Read-only environment doctor, pinned revision reporting, setup diagnostics | Missing dependencies and port conflicts reported without side effects |
| 5.2 Reproducibility | Release manifest, exact host dependency versions, clean checkout/update instructions | Recreate tested host environment and verify submodule revisions |
| 5.3 Operational robustness | Simulation lifecycle, early port conflict detection, process cleanup and crash diagnostics | No implicit removal of unrelated containers, no automatic rebuild |
| 5.4 Regression | Linux CI and documented macOS smoke checks, focused online widget tests | Offline tests green; live checks explicitly distinguished |
| 5.5 Distribution | Versioned release candidate, installation and rollback instructions | Reviewable pinned release, no automatic publication |

Prefer existing Bash/Python entry points and pinned submodules rather than
introducing a second packaging system. Do not build ECMC locally as part of
development verification. Do not automatically modify project startup files,
update user worktrees, kill unrelated processes or start real IOC motion.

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

## Candidate capture and installation

Use a clean, pinned checkout. Install with the existing setup script, run the
offline tests, then capture the exact tested Python environment:

```sh
git submodule update --init --recursive
bash setup_engineering_venv.sh python3.11
.venv/bin/python engineering_doctor.py
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run_simulation_tests.py --suite offline
.venv/bin/python release_manifest.py --output /tmp/ecmc-release-manifest.json
```

The JSON contains exact installed versions and submodule commits. It is a
platform-specific environment snapshot, not a universal cross-platform lock
file or a signed binary. Reproduce it on the same platform and Python version
using its python_lock list in a fresh virtual environment. Review local/direct
package URLs before sharing. Never overwrite an existing manifest.

For rollback, use a separate clean checkout at the previous reviewed commit,
initialize its pinned submodules and create a fresh environment. Keep user
projects outside the checkout. No automated checkout reset or release
publication is performed.

Simulation now checks local CA ports before starting the launcher or an image
build. This check does not reserve the port and never stops another process.

## Release candidate 0.1.0-rc.1

Candidate version designation for the Engineering Studio application only;
it does not change ECMC or ECMCCFG module versions. The candidate is a
source checkout with pinned submodules, not a published binary.

CI captures platform-specific environment manifests after offline tests.
Linux runs the full suite; macOS runs focused host smoke tests. Neither job
builds ECMC or launches a live IOC. Mechanical runtime acceptance remains
open as documented in phase4-acceptance.md.

Unexpected Python exceptions and fatal Python signals are logged locally to
~/.ecmc-engineering/crashes (override ECMC_CRASH_DIR). Logs may contain file
paths and exception messages; review before sharing. No automatic upload,
restart or process termination is performed. The existing normal shutdown
path remains responsible for stopping the simulation. After an abnormal exit,
inspect running Podman containers and use the environment doctor before
starting another simulation. Empty successful-session logs can be deleted
manually.

Release publication requires review of the integrated CI results and
candidate manifest. Do not imply live IOC or mechanical acceptance from
offline test success.

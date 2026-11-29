# Phase 4 implementation and acceptance status

The virtual commissioning software is implemented and covered by offline
regressions. The mechanical plant remains experimental pending prebuilt IOC
acceptance. No ECMC C++ changes or local ECMC build are part of this milestone.

## Verified dependency baseline

- ecmccfg: 869b172e52d8a855ed01ede97394bfee8efe1b9a (hardware-free CI passed).
- ecmc_cfg_tool: 44d0cc61c9e38321718a3d21ca9e56aaf407a753 (all Qt/Python CI jobs passed).
- Studio baseline: d1092566222d8c1187c5e1a59841325fc0f1a646 (offline CI passed).

## Prebuilt runtime acceptance (not yet executed)

Use a dedicated localhost-only simulated IOC, confirm that no other simulator
owns its feedback and that ports 5064 TCP/UDP are available. Record the exact
image ID and pinned revisions (do not rebuild):

```sh
podman image inspect localhost/ecmc-dev:local --format '{{.Id}}'
git rev-parse HEAD
git submodule status --recursive
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
python run_simulation_tests.py --suite offline
```

Baseline (explicit isolated runtime operation):
```sh
python run_simulation_tests.py --suite motion --prebuilt --image localhost/ecmc-dev:local
python run_simulation_tests.py --suite slit --prebuilt --image localhost/ecmc-dev:local
```

For the mechanical plant, choose a dedicated simulated project matching the
example's slave/channel, native scaling and initial position. Launch a prebuilt
IOC without the generic plant; check native records, verify the check makes no
writes, start the mechanical plant explicitly, and only then request motion
through the existing motion tools. Record measured drive and load response,
encoder feedback, saturation, friction breakaway, reversal/backlash, quick
stop, disconnect and shutdown; repeat for CSV/CSP and both configured 7062
channels where available. Check the actual IOC-side stale feedback behavior.
Record configuration hash, image ID, model revision, seed and timestep with
results. A missing image or native capability is a blocker, not a reason to
build ECMC. Do not claim physical accuracy or safety certification.

The Tweak fix also requires live simulation confirmation: apply a positive
distance, issue repeated forward/backward tweaks, verify one increment per
click and test soft-limit rejection. No automatic move is part of startup.

The existing standalone generic simulation still supports EL7062 and
EL7062_OPT. Option-driven mechanical modes require compatible CSV/CSP records.

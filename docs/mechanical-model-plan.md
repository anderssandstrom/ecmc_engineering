# Phase 4 mechanical model implementation plan

Status: proposed implementation contract, not an implemented feature.

This plan extends the existing simulation work on `feature/engineering-studio`.
The JSON examples below describe a **new, proposed schema**. They must not be
passed to today's `--sim-settings` option: that option accepts per-slave native
model settings, not mechanical models. No model behavior changes with this
planning commit.

## Boundaries

- Keep ECMC real-time code, scheduling and EtherCAT processing unchanged.
- Run mechanics in an external Python plant with bounded work and queues.
- Use existing prebuilt IOC images. Never invoke a local ECMC build or add a
  fallback build when an image or native record is incompatible.
- Keep ideal tracking as the default. Mechanics requires explicit operator opt-in.
- Preserve existing EL7062 and EL7062_OPT functional simulation. For mechanics,
  require compatible native CSV/CSP records and configured channels; do not
  infer CST/DMC support or claim unverified runtime coverage.
- Do not claim elastic shafts, contact impacts, multiple inertial bodies,
  resonance, physical EtherCAT timing or hardware-grade safety fidelity.

The current starting points are `ecmccfg/tools/simulation/ds402.py`,
`el7041.py`, `ioc.py`, and `ecmccfg/tests/integration/slit/plant.py`. The slit
plant already has backlash, seeded noise and fault controls; reuse their
observable semantics where possible without changing existing fixture defaults.
Studio already has generic settings selection, model preflight, one-shot fault
injection and data-only regression scenarios.

## 1. State, units and interfaces

Implement a pure, CA-free mechanical core under the proposed directory
`ecmccfg/tools/simulation/mechanics/`. Separate schema validation, dynamics,
transmission, sensing and fixed-step scheduling. Adapters own CA and existing
drive state machines; Studio only selects configurations and shows status.

The core API is `step(command, external_effort, dt) -> snapshot`. The scheduler
supplies the validated constant `dt`, not elapsed wall-clock time. Immutable
configuration is validated once; mutable state contains position, velocity,
backlash engagement, sensor RNG state and step index. Reset creates a fresh
initial state explicitly. No file access, CA operations, callbacks or UI work
belongs in `step`.

For each axis distinguish:

1. Motor coordinate, used only at the conversion boundary.
2. Drive coordinate after ideal gearing/screw conversion, where the lumped
   dynamics and simulated drive controller operate.
3. Load coordinate after backlash.
4. Encoder measurement: selected physical coordinate plus bias/noise, then
   quantisation and native counter encoding.

Use radians/rad/s/N*m/kg*m^2 for rotary dynamics and metres/m/s/N/kg for linear
   dynamics. All inertia, effort, external load and friction values are referred
to the drive coordinate after conversion. Never mix motor-side and load-side
parameters or automatically reflect inertia without a declared conversion.

Declare `output_units_per_motor_rev`: output radians for rotary axes or output
metres for linear axes. For reduction ratio G, rotary output is `2*pi/G` per
motor revolution; for screw lead L and reduction G, linear output is `L/G`.
Declare encoder location and counts per output unit independently; a motor-side
encoder needs its own explicit conversion. Do not infer gearing from hardware
names. Initial load position must be consistent with the backlash gap.

The initial implementation supports `effort`, `csv` and `csp` adapter modes:

- Effort mode accepts an explicitly scaled force/torque input from a simulator
  adapter or pure test harness. It does not imply a new IOC torque interface.
- CSV requires a configured proportional velocity controller:
  `effort = clamp(kv * (v_target - v_drive), -effort_max, effort_max)`.
- CSP requires a configured position/velocity controller:
  `v_target = clamp(kp * (q_target - q_drive), -velocity_max, velocity_max)`,
  followed by the CSV controller above.

Here `kp` has units 1/s and `kv` has effort units divided by velocity units.
These simple controllers model finite response, not a vendor servo tuning law.
They use noiseless drive state; the IOC receives the declared encoder signal.
CSV/CSP mechanics without controller gains and effort limits is invalid.

Unwrap native modulo position commands in the adapter using the existing
nearest-target convention. Reject an exactly half-range ambiguous jump rather
than choosing a physical direction silently. Disabled-drive effort is zero;
coasting under existing velocity/load/friction is distinct from a quick stop.
A configured quick stop uses bounded braking effort. Reset cannot teleport the
load or implicitly enable the axis.

## 2. Numerical behavior

### Inertia and friction

Use a positive finite equivalent mass M (linear) or inertia J (rotary). Define
`u = limited_drive_effort + external_effort`. A positive external effort acts in
the positive coordinate direction; gravity and other loads use this signed input.

At rest, if `abs(u) <= static_effort`, hold zero velocity and balance u with
static friction. Otherwise, motion starts in the direction of u. During motion,
Coulomb friction opposes velocity and viscous friction is `b*v`.

For a segment with fixed motion direction s and constant u, use the exact
constant-coefficient solution of:

`M*dv/dt = u - s*coulomb_effort - b*v`

Use the constant-acceleration limit when b is zero, and numerically stable
exponential expressions for small b*dt/M. Integrate position consistently with
that solution. This avoids Euler energy drift in the simple free-inertia cases.

If the segment would cross zero velocity, solve for its stopping time, advance
only to that time, then evaluate static friction for the remainder. With constant
u per step there is at most one stop/restart event; do not use unbounded iterative
root finding. Friction alone must never reverse motion or add energy.

Controllers are sampled once per step. Validate a supported conservative envelope:
for the first release require `kv*dt/M <= 0.1` and, for CSP,
`kp*dt <= 0.1`. These are acceptance limits, not a universal stability proof;
validate closed-loop step response and convergence as well. Reject unsupported
combinations rather than secretly changing the timestep or gains.

Finite velocity, acceleration and travel bounds are diagnostic trip thresholds,
not silent coordinate clamps. On a crossing, stop the scenario and publish a
limit event with the last accepted state and rejected candidate state. This does
not model a physical hard-stop collision. Effort saturation is the one deliberate
clamp and is reported separately.

### Backlash

Use a stateful play operator of total width W in output-coordinate units. With
previous load position y and new drive position x:

`y_next = min(max(y, x - W/2), x + W/2)`

This preserves y inside the gap and follows the engaged flank outside it. The
state reports gap `x-y` and engagement (`negative`, `free`, `positive`). W=0
reduces to rigid kinematic transmission. The initial gap must lie in [-W/2,W/2].
A reversal from one engaged flank consumes W of drive travel before the load
moves on the opposite flank.

The lumped inertia evolves the drive coordinate; backlash transforms its output
kinematically. There is no second inertial load or impact reaction. State this
limitation in every report that combines inertia and backlash.

### Noise and encoder conversion

At each step compute `measurement = source_position + bias + noise`, followed by
nearest-integer quantisation with ties-to-even, then declared native signed or
unsigned counter encoding. Do not add noise to the mechanical state.

Support `none`, uniform noise with peak amplitude, and Gaussian noise with
standard deviation. Optional Gaussian clipping is symmetric and explicit; clipped
Gaussian samples are not claimed to retain the original variance. All amplitudes
are finite/nonnegative and the bias is finite.

Use a versioned deterministic RNG algorithm with a fixed amount of work per step.
Derive independent axis/signal streams from a stable SHA-256 digest of root seed,
axis ID and signal ID, never Python's process-randomised `hash()`. Specify the
uniform-to-Gaussian transform and avoid unbounded rejection sampling. Same
algorithm/version, configuration and step-indexed inputs must replay identically
in the supported runtime; cross-platform floating-point results use declared
numeric tolerances rather than an unrestricted bitwise guarantee.

Noise advances once per model step, never per CA read or UI repaint. A bias or
external-effort disturbance is a separate step-indexed scenario event; changing
inertia, friction, backlash width or noise distribution requires stop/reset.

## 3. Proposed configuration examples

These complete examples use schema version 1. Unit names follow axis `kind`;
`equivalent_inertia` denotes kg*m^2 for rotary axes and kg for linear axes. Unknown
keys, duplicate keys, booleans used as numbers, non-finite values, unsupported
versions and inconsistent initial states must be rejected before connecting CA.
Omitting the entire mechanics configuration retains legacy ideal behavior.

### Rotary axis: limited CSP drive, inertia and friction

```json
{
  "schema_version": 1,
  "clock": {"step_s": 0.001, "publish_s": 0.01, "max_catch_up_steps": 4, "max_input_age_s": 0.05},
  "seed": 20261129,
  "axes": {
    "axis1": {
      "target": {"master": 0, "slave": 1, "channel": "01", "hardware": "EL7062_CSP"},
      "kind": "rotary",
      "conversion": {"output_units_per_motor_rev": 0.6283185307179586},
      "drive": {"mode": "csp", "kp": 10.0, "kv": 0.1, "effort_max": 0.2, "velocity_max": 2.0},
      "mechanics": {
        "equivalent_inertia": 0.02,
        "friction": {"viscous": 0.002, "coulomb_effort": 0.01, "static_effort": 0.015},
        "backlash_width": 0.002
      },
      "encoder": {
        "location": "load", "counts_per_output_unit": 100000.0,
        "counter_bits": 32, "signed": false, "bias": 0.0,
        "noise": {"distribution": "uniform", "peak": 0.00001}
      },
      "initial": {"drive_position": 0.0, "drive_velocity": 0.0, "load_position": 0.0},
      "bounds": {"position_min": -1.0, "position_max": 1.0, "velocity_abs": 3.0, "acceleration_abs": 20.0},
      "stop": {"quick_stop_effort": 0.15, "on_stale": "trip"}
    }
  }
}
```

The descriptor above is a proposed adapter target, not a claim that this feature
already supports every EL7062_CSP or EL7062_OPT configuration. A target must
match the selected image's supported native records.
The 1 ms step is a test configuration, not a promised host scheduling rate.

### Linear axis: CSV response and encoder noise

```json
{
  "schema_version": 1,
  "clock": {"step_s": 0.002, "publish_s": 0.01, "max_catch_up_steps": 2, "max_input_age_s": 0.05},
  "seed": 42,
  "axes": {
    "slide": {
      "target": {"master": 0, "slave": 14, "channel": "01", "hardware": "EL7041"},
      "kind": "linear",
      "conversion": {"output_units_per_motor_rev": 0.005},
      "drive": {"mode": "csv", "kv": 50.0, "effort_max": 20.0, "velocity_max": 0.02},
      "mechanics": {
        "equivalent_inertia": 2.0,
        "friction": {"viscous": 5.0, "coulomb_effort": 0.1, "static_effort": 0.15},
        "backlash_width": 0.0001
      },
      "encoder": {
        "location": "load", "counts_per_output_unit": 2560000.0,
        "counter_bits": 16, "signed": false, "bias": 0.000002,
        "noise": {"distribution": "gaussian", "sigma": 0.000001, "clip_abs": 0.000004}
      },
      "initial": {"drive_position": 0.0, "drive_velocity": 0.0, "load_position": 0.0},
      "bounds": {"position_min": -0.01, "position_max": 0.01, "velocity_abs": 0.03, "acceleration_abs": 12.0},
      "stop": {"quick_stop_effort": 5.0, "on_stale": "trip"}
    }
  }
}
```

The scaling values are illustrative, not commissioning recommendations. An
adapter must validate counter width, command scaling and channel layout against
the actual simulation records. An externally assigned effort limit does not
represent an EL7041 current-to-force calibration.

## 4. Scheduler, communication and operator lifecycle

Use the monotonic clock to schedule fixed steps. Execute no more than
`max_catch_up_steps` per wake. If more are needed, enter `STALE` without advancing
or silently discarding elapsed simulation time. Also enter STALE when command
age exceeds `max_input_age_s`, CA disconnects, or publication misses its declared
freshness bound. Trip/bound events retain their own reason codes.

Put CA reads/writes in a separate bounded I/O worker. Exchange one latest command
snapshot and one latest feedback snapshot per axis; replace older snapshots
instead of growing queues. Declare `publish_s` as a positive integer multiple of `step_s`, no larger than
`max_input_age_s`, and account for it in the freshness budget. The examples
integrate at 1/2 ms but publish snapshots at 10 ms; they do not imply 1 kHz CA. Bound axis count, event count and per-wake work
at configuration validation. Reject oversized scenarios. UI snapshots are
coalesced independently at at most 10 Hz.

A stale plant stops normal healthy feedback publication and attempts one bounded,
simulation-only fault-status publication where the adapter supports it. Failure
to publish must remain visible in Studio. Verify an IOC-side watchdog/interlock
in the dedicated fixture: stopping CA updates alone does not guarantee that an
IOC detects stale values. Never claim this as a physical safety mechanism.

Lifecycle: `LOADED -> READY -> RUNNING -> STOPPED`, with `STALE` and `FAULTED`
terminal run states. Loading validates only. Explicit Prepare may inspect native
simulation records; explicit Start enables the plant worker but never sends axis
enable/motion commands. Any fixture that moves axes requires a separate explicit
Run action. Restart after STALE/FAULTED requires review and Reset. Reset restores
only declared simulator state and cannot implicitly reset/enable the IOC axis.

One worker owns each feedback record. The future external mechanical worker must
replace the generic feedback worker for its assigned axes, never run alongside
it. Preflight must reject duplicate ownership. If the prebuilt launcher cannot
exclude those generic workers, disable the generic plant for that fixture or
reject the combination; do not rebuild ECMC to work around it.

## 5. Commit-sized delivery sequence

| Step | Changes and proposed locations | Completion gate |
| --- | --- | --- |
| 1. Schema and state | `ecmccfg/tools/simulation/mechanics/config.py`, `state.py`; unit/initial-state validation; schema/reference examples | Valid fixtures parse; invalid fixtures fail with field paths before CA import; legacy behavior untouched |
| 2. Pure mechanics | `dynamics.py`, `transmission.py`, `sensor.py`; friction transitions and deterministic streams | Analytic, energy, backlash and noise tests pass without IOC or network |
| 3. Fixed-step runner | `runner.py`; bounded queues, virtual clock, stale/limit states and trace format | Fake-clock overload tests prove bounded work; replay independent of UI cadence |
| 4. Native adapters | Extend existing DS402/EL7041 adapters with explicit opt-in and exclusive feedback ownership | Prebuilt-image capability checks, units, disabled/quick-stop transitions and unsupported-target rejection pass; option-driven 7062 records checked |
| 5. Studio integration | Extend `engineering/ecmc_sim_preflight.py`, simulation metadata/options and scenario selection | Prepare/Start/Run/Reset stay explicit; loading writes nothing; clear state/limitations shown |
| 6. Regression evidence | Pure tests in `ecmccfg/tests/simulation/`; dedicated integration fixtures and reporting; update engineering pins | Offline CI green; prebuilt integration report records exact versions/digests, timing and numerical results |

Commit reusable Python components to the requested ecmccfg RC1 branch before
updating the engineering submodule pin. Do not commit ECMC C++ changes. Keep Studio
changes and dependency pin updates reviewable; carry tests with each functional
change. These are future implementation steps, not changes made by this plan.

## 6. Regression specification

Numeric assertions use declared SI tolerances. Pure integration fixtures use a
virtual clock; host timing benchmarks are measured separately and never turned
into brittle CI wall-time assertions.

| Test | Setup and required assertion |
| --- | --- |
| Constant effort | J=0.02, torque=0.1, no friction, start at rest. At 0.2 s: velocity=1 rad/s and position=0.1 rad, absolute error <= 1e-10 for the exact-segment core. |
| Free motion | Zero effort/friction, nonzero initial velocity. Velocity and kinetic energy remain constant within relative 1e-12 over 10,000 steps. |
| Viscous decay | J=0.02, b=0.1, v0=1. Compare v(t)=exp(-5t) and q(t)=(1-exp(-5t))/5 within absolute 1e-10 at t=0.2 s. |
| Static holding | Static=0.015, Coulomb=0.01. Effort +/-0.014 and exactly +/-0.015 holds at rest; +/-0.016 breaks away in the correct direction. |
| Stop crossing | Initial velocity +/-0.1, opposing friction, zero applied effort. Stop at the analytic time; do not reverse or gain energy. Also test an applied effort that legitimately restarts in the opposite direction. |
| Controller response | Test CSV/CSP effort saturation, quick stop and disabled coasting. For smooth unsaturated cases, halving dt reduces trajectory error against a fine-step reference; reject gain/step combinations outside the supported envelope. |
| Backlash | W=0.002. Start engaged at a flank; reversing less than W leaves load unchanged, reaching W touches the other flank, exceeding W moves load by the excess. Both directions, W=0, and inconsistent initial gaps are covered. |
| Uniform noise | Seeded 100,000 samples, peak=1e-5. All samples in [-peak,peak], sample mean within 5*peak/sqrt(3*N). Mechanical state identical to a no-noise replay. |
| Gaussian noise | Unclipped seeded samples: mean within 5*sigma/sqrt(N), sample variance within 3% of sigma^2 for N=100,000. Clipped test checks bounds separately, not original variance. |
| Replay/isolation | Same seed, events and step-indexed inputs produce matching traces. Adding a second axis or changing UI/read frequency cannot change the first axis's noise sequence. |
| Conversion | Check motor/output gearing, encoder location, ties-to-even, negative positions, signed/unsigned limits, counter rollover and ambiguous half-range command rejection. |
| Lifecycle | Load causes zero CA calls; Prepare is read-only; Start does not enable/move axes; cancellation prevents future events; Reset cannot enable/reset hardware. |
| Failure handling | Fake disconnect, slow CA and backlog beyond catch-up limit: bounded calls/steps, terminal stale state, no auto-retry/restore, visible reason and one bounded fault-status attempt. |
| Option-driven target | Preserve EL7062_OPT CSV/CSP support; reject unsupported modes and incompatible native records. |
| Legacy preservation | With mechanics absent, existing motion, slit, fault-helper and Studio tests preserve their existing results and model defaults. |

For prebuilt IOC integration add dedicated cases for effort-limited tracking,
friction breakaway, backlash-induced following error, noise/monitor interaction,
homing with a load-side encoder, interlock/quick-stop handling and explicit
recovery. Capture true drive/load state separately from sensor and IOC readback.
Do not weaken existing safety or following-error thresholds just to make new
dynamics pass; keep mechanical cases in their own declared fixture configuration.

## 7. Verification without a local ECMC build

The following are **existing** commands for baseline verification, not commands
that activate the proposed mechanics schema:

```sh
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
python run_simulation_tests.py --suite offline
python run_simulation_tests.py --suite motion --prebuilt --image localhost/ecmc-dev:local
python run_simulation_tests.py --suite slit --prebuilt --image localhost/ecmc-dev:local \
  --slit-case homing --slit-case backlash --slit-case noise --slit-loop both
```

Runtime commands require explicit operator authorization, isolated localhost CA
and no conflicting IOC. Verify the selected image exists before running; missing
capabilities are a reported skip/block, never a local build trigger. Resolve the
image tag to an immutable digest and record it before accepting results.

New mechanical-core tests join offline CI as their modules land. New runtime
cases must be implemented before they can be claimed as passing. Host-side
mechanical Python may be tested against the prebuilt IOC, provided exclusive
feedback ownership and compatible native records are established. If a required
native interface is absent, report that image as incompatible.

Every acceptance report records engineering/ecmccfg commit IDs, image digest,
model/schema/RNG versions, configuration hash, seed, dt, input/event trace,
maximum backlog and command age, missed deadlines, limit/fault events, numerical
tolerances and observed errors. Record host CPU/wall timing separately. A passing
functional test does not certify real-time performance or physical fidelity.

Release requires green offline CI and explicit prebuilt-image integration
evidence for the supported adapters. Broader profiles and untested EL7062_OPT configurations cannot be
inferred from those results.

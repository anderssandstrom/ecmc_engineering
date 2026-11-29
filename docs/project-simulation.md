# Project simulation layout

Engineering Qt automatically uses a project-owned simulation when an IOC
project has this layout:

```text
IOC-PROJECT/
├── IOC-PROJECT_startup.cmd (or .script)
└── simulation/
    ├── config.json         project simulation metadata
    ├── run.py              required launcher
    ├── prepare.py          optional staging
    ├── plant.py            optional coupled plant
    ├── check.py            optional acceptance checks
    └── README.md           project-specific model and usage notes
```

Only `simulation/run.py` is required for discovery. The other names are the
standard locations for their respective responsibilities; projects can omit
what they do not need.

When the directory exists, Engineering Qt shows it as a **Simulation** branch
in the Project objects tree. Source and documentation files can be opened,
edited, and saved there; hidden files, `__pycache__`, and `.pyc` files are not
shown.

To enable the Qt **Online tools** button for a project plant, provide its IOC
name in `simulation/config.json`:

```json
{
  "ioc_name": "SIMPGM",
  "ioc_shell": true
}
```

The tools connect to that IOC on localhost. Without `ioc_name`, the project
launcher remains usable but Online Tools are omitted because Qt cannot safely
infer the project's prefix.

Set `ioc_shell` to `true` only when `run.py` forwards its stdin unchanged to the
IOC shell. Engineering Qt then shows the command field and supports commands
such as `dbl`. It writes each submitted command to the project launcher's stdin.

## Launcher contract

`run.py` owns the complete simulation lifecycle: staging any modified copy of
the IOC configuration, starting the IOC, starting the coupled plant, forwarding
output, and stopping all child processes and containers. It must accept:

```text
--engineering PATH   ecmc_engineering checkout containing ecmc_podman
--image TAG          container image selected in Engineering Qt
--local-sources      optional; build/reuse the checkout's local submodules
```

The launcher must run in the foreground and return nonzero if startup or the
plant fails. It should print a clear readiness line after both IOC and plant are
ready. It must handle `SIGINT`, stop its plant and IOC, remove its container,
and then exit. Engineering Qt sends that signal when the user stops or closes
the Simulation tab.

The project directory is the launcher's working directory. Launcher output is
shown in the Simulation tab. The launcher must forward IOC and plant output to
stdout; if it also keeps an IOC log, it should tee the same stream to that file
rather than redirecting it away from stdout. A launcher should use unbuffered
output and must not daemonize itself. Simulation-only generated files should go
in an ignored directory such as `.simulation/`; source IOC configuration should
remain unchanged.

Project simulations show launcher output, plus Fault injection when an IOC
prefix is known and Acceptance checks when `simulation/check.py` is present.
The generic container Terminal is omitted because the project launcher owns its
container name. Online Tools use the configured project prefix. A project can
also document its own control-panel launcher in `simulation/README.md`.

When `simulation/run.py` is absent, Engineering Qt uses its normal generic
`ecmc_podman/run-sim.sh` simulation instead.

The Start Simulation dialog always offers **No simulation plant** and **Generic
hardware simulation**. When a project launcher is present it also offers
**Project plant (simulation/run.py)**, selected by default. Choosing no plant
runs the IOC without `--hardware-sim`; choosing the generic plant uses the normal
`run-sim.sh --hardware-sim` path. Exactly one choice is applied.

## Interactive one-shot fault injection

The simulation console's **Fault injection** tab is available when the IOC prefix
is known. Start the simulation and wait for IOC/plant readiness, select a master,
slave and feedback field, then enter an integer or hexadecimal value. The full
`<IOC>:SIM:ecN:sM:<field>` target is displayed before any connection is made.
Confirm that the simulation is ready and localhost CA is isolated, then click
**Inject once**. Editing the target/value clears confirmation; every subsequent
write requires a new confirmation and click. Opening the tab performs no CA I/O.

Only digital inputs, input words, encoder status/position and drive status are
allowed. The helper requires a native writable feedback record and separate
readback; command fields, output fields and `-Set` aliases are rejected. Native
record widths are validated by ecmccfg's scalar field adapter, including exact
64-bit integer handling. Unsupported or missing fields fail without fallback.
Existing EL7062_OPT functional simulation remains available; investigation of the earlier reported issue is deferred.

The helper runs outside the UI and IOC real-time thread with localhost-only CA,
automatic address discovery disabled and inherited CA name servers removed.
Use an isolated simulation host: localhost routing alone cannot distinguish a
simulation IOC from another IOC deliberately using the same prefix and records.
No second plant, continuous force loop, background polling, automatic restore,
axis enable/reset or motion command is started by this tab.

The output records the requested target/value, pre-write value and immediate
readback. A successful write does not prove a persistent fault: the running plant
may overwrite feedback on its next update, and an immediate readback can differ
from the request. For reproducible sustained disturbances, use project-owned
plant scenarios and acceptance checks instead of repeatedly injecting feedback.

A pending helper is cancelled after ten seconds, on operator cancellation, or
when its simulation stops/exits. Cancellation cannot undo a write already sent.
If recovery is needed, inspect the simulated state and explicitly inject the
appropriate recovery value or restart the simulation. There is no automatic retry.

Offline regression coverage includes target/environment rejection, native record
validation, exact integer writes, connection/write failures, fresh operator
confirmation, helper timeout/cancellation, and simulation shutdown. Run with:

```sh
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```

These tests use fake CA records and helper processes; they neither build ECMC nor
start hardware or an IOC. Container-based motion/homing/PLC/interlock/kinematics
acceptance remains a separate explicit operation using a suitable prebuilt image.

## Offline preflight and generic model settings

Start Simulation now shows an offline coverage table for the parsed project's
slave declarations. It distinguishes functional drive models, manual scalar I/O,
passive topology, unknown hardware and unsupported drive modes. EL7062 and
EL7062_OPT are classified as functional CSV/CSP models subject to native
record validation. Unknown/unsupported rows require explicit review before
Start becomes available. Macros that cannot be resolved remain unknown. The
report does not execute project code, connect to CA, infer physical mechanics, or
certify a particular image's records. Project plants require their own validation;
a generic coverage label cannot certify them. No detected slaves is also an
unknown result, not proof of compatibility.

Prebuilt images are now the dialog default. Local-source builds remain a separate
explicit option. To reuse per-slave generic configuration, select an existing JSON
file under **Generic plant settings**. It is forwarded as `--sim-settings` only
for the generic plant and mounted read-only by the existing launcher. The file
must map `ecN.sM` or `ecN.sM.ch01/02` to objects, have unique keys and finite values.
The native model validates parameter names, ranges, channel availability and
record types at runtime; the selected prebuilt image must support those settings.
Changing this selection never writes the source configuration. Scaling is not
inferred from motor hardware names.

## Reusable regression scenarios

The Virtual commissioning tests panel can save and load JSON scenarios containing
suite choices, prebuilt image, motion/slit case filters and slit loop selection.
Loading only updates controls. It clears the local-isolation acknowledgement and
never launches tests. Editing a selection also clears acknowledgement. Starting
online simulation fixtures still requires explicit confirmation and **Run selected
tests**; every run uses `--prebuilt`.

Scenarios contain data, not executable scripts or arbitrary command options.
Unknown schema keys/versions, duplicate JSON keys, invalid types and unsupported
suite names are rejected before controls change. Case names are validated by the
existing fixture runners. The two example recipes under `examples/scenarios/`
reuse existing motion/PLC and slit homing/interlock/kinematics coverage; they do
not change existing EL7062_OPT support or claim full mechanical model fidelity.

Remaining roadmap work includes broader verified hardware profiles, automatic
scaling from configuration, and general inertia/friction mechanics. Existing
slit backlash/noise scenarios and scalar parameter editing are available, but
are not equivalent to a general physical plant model.

## Experimental mechanical plant

Choose **Mechanical plant (experimental)** in Start Simulation, select a schema-v1
JSON file, and optionally select a native per-channel settings JSON. Use a
prebuilt image with compatible native simulation records; local builds are not
required. The pinned ecmccfg Python model runs on the host with PyEpics, using
localhost-only CA and the SIMIOC:SIM: prefix. Do not run a separate simulator
against the same feedback records.

The examples below are illustrative, not inferred hardware settings. Copy them
into the project's simulation directory and adapt the master/slave/channel,
hardware descriptor, encoder scaling, native mode, travel bounds and initial
position to the actual simulated configuration. All mechanical quantities use
output-coordinate SI units (m for linear and rad for rotary). The mechanical
JSON can be edited as ordinary JSON or through Studio's structured project
plant parameter editor. Native settings remain a separate file.

- `examples/mechanics/linear-el7041.json`: linear stepper, CSV, backlash and noise.
- `examples/mechanics/rotary-el7062.json`: rotary DS402, CSP, load encoder.
- `examples/mechanics/rotary-el7062-native.json`: matching native scaling.

After the IOC has started, select the Mechanical plant tab, check native
records, then explicitly start the plant. A successful preflight does not start
motion or write feedback. Stop the plant before stopping the IOC; restarting
requires a fresh preflight and matching initial encoder counter. The generic
plant and generic one-shot feedback fault panel are not started in this mode.
The model is experimental: offline tests do not certify live IOC timing,
hardware-specific record availability, or physical fidelity.

See [Phase 4 mechanical model implementation plan](mechanical-model-plan.md)
for the model contract and remaining runtime gates. No local ECMC build is
needed for offline checks.

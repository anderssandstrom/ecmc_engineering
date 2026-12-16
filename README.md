# ECMC Engineering Studio

Development release candidate: **0.1.0-rc.1** (source checkout; not yet published).

A Qt desktop workspace for configuring ECMC IOCs, virtual commissioning,
and online motion control and diagnostics. Existing startup scripts and
linked YAML/PLC files remain the project configuration source.

![ECMC engineering ecosystem architecture](docs/images/ecmc-engineering-architecture.svg)

## Quick start

Linux or macOS, with Git, Bash and Python 3.9 or newer:

```bash
git clone --recurse-submodules https://github.com/anderssandstrom/ecmc_engineering.git
cd ecmc_engineering
bash setup_engineering_venv.sh
bash start_engineering_qt.sh
```

For an existing checkout:

```bash
git pull
git submodule update --init --recursive
```

The setup script installs Qt, PyEpics, NumPy, PyYAML and Jinja2 into a local
virtual environment. Simulation additionally requires Podman; caQtDM and
remote SSH/SDO tools are optional. On macOS, start the Podman machine first.

## Features

- **Project configuration:** browse and edit startup commands, linked YAML,
  PLC files, slaves, hardware components and motion axes. Validate macros,
  links and hardware compatibility before saving.
- **Simulation:** launch saved IOC projects with simulated EtherCAT,
  generic hardware models or a project-specific coupled plant.
- **Online tools:** embedded IOC navigator, axis configuration, motion,
  controller tuning, ISO230, DAQ/FFT, fast capture and diagnostics.
- **Motion sequences:** shared graphical editor from ecmc_cfg_tool, with
  drag-and-drop Flow, nested If/Else, exact Instructions, contextual help,
  JSON import/export and live execution highlighting.
- **Regression testing:** offline checks and live inventory, motion and slit
  suites using the local-source container runtime.

## Typical workflow

1. Open or create an IOC project.
2. Configure hardware, axes and PLCs; validate and save the project.
3. Select **Simulate** for virtual commissioning or **Connect / Demo** for
   the online navigator.
4. Open **Sequences** in the navigator to inspect or edit IOC sequences.
   Apply writes the sequence configuration; Compile, Arm and Start are
   separate actions. Live edits do not automatically update startup files.

## Simulation and tests

```bash
./run_simulation_tests.py
./run_slit_tests.py --case sequence --loop both
./run_slit_tests.py --plant-only
```

Use `--help` for suite selection, prebuilt images and reporting options.
Stop other local simulation IOCs before launching a new one.
For an environment check:

```bash
.venv/bin/python engineering_doctor.py --simulation
```

## Documentation

- [Detailed engineering guide](ENGINEERING_GUIDE.md): setup, project editing,
  simulation, acceptance tests, caQtDM and online tools.
- [Online tools and sequence editor](ecmc_cfg_tool/README_qt_app.md)
- [Project simulation layout](docs/project-simulation.md)
- [Release and distribution plan](docs/release-plan.md)

The Git submodules pin the ECMC, ECMCCFG, ECMCCOMP, online tools, simulation
runtime, MCP server and plugin sources used by this workspace.

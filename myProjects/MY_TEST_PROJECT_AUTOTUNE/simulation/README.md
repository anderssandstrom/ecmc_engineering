# MY_TEST_PROJECT_AUTOTUNE mechanical commissioning example

Use a dedicated simulated IOC, never
the physical host in the project parameters.

- Startup: ../MY_TEST_PROJECT_AUTOTUNE_startup.cmd
- Mechanical configuration: mechanics.json
- Native plant settings: native.json

The configured HW_DESC is EL7211-9014. Older images reported EL7211-0010;
the mechanical transport accepts both names for this CSV PDO layout. This
example assumes the initial simulated encoder counter is zero.

The primary YAML encoder uses 1048576 counts/mm; the model uses metres,
so the scale is 1048576000 counts/m and the conversion is 0.001 m per rev.
The CSV drive uses 8000 mm/s per 2^31 raw units; native scaling is
268435.456 raw units per rev/s. The secondary encoder shares the same raw
position but uses a different scale; it is not the model's feedback owner.
The plant parameters are illustrative, not measured motor/load properties.

In Studio, select Simulate and Mechanical plant. The two JSON files are
prefilled when present. Choose a compatible prebuilt image, or explicitly
select local sources to build/reuse the local module image. The native record check and mechanical plant startup run automatically after IOC initialization. The Mechanical plant tab shows diagnostics and manual restart controls. Do not start the generic plant as well.
Enable M1 via online tools and initially request a small move (0.05 mm,
0.1 mm/s). The mechanical travel bounds are +/-100 mm (0.1 m). The axis YAML also
specifies +/-100 mm, with both soft limits enabled; the plant bounds are simulation-only fault bounds,
not physical safety protection. Restart the IOC to restore the initial zero
counter before a fresh run.

## Excitation commissioning

Use locally built ECMC and ECMCCFG from their `autotune` branches and the matching `ecmc_cfg_tool/autotune`. The startup file enables `ECMC_EXCITE_ENABLE=1`; auto-enable and auto-disable remain configured at 2 seconds. Use simulation only for initial testing.

After starting the mechanical plant, open M1 Motion Analysis > Excitation. Select Single sine, amplitude 0.05 mm, frequency 0.5 Hz, duration 10 s, ramp 0 (automatic), position bounds -1/+1 mm when starting at zero, maximum velocity 20 mm/s, maximum acceleration 200 mm/s² and maximum following error 0.1 mm. Review actual position and limits before Start. If the GUI still requires manual enable, use its Enable drive button. The controller must be homed and idle. These are initial test settings, not verified tuning results.

For diagnostics, from the engineering checkout, after starting the IOC
without any plant:

```sh
export EPICS_CA_AUTO_ADDR_LIST=NO
export EPICS_CA_ADDR_LIST=127.0.0.1
unset EPICS_CA_NAME_SERVERS
.venv/bin/python ecmccfg/tools/simulation/ioc.py --prefix SIMIOC:SIM: --list
.venv/bin/python ecmccfg/tools/simulation/ioc.py --prefix SIMIOC:SIM: \
  --mechanics myProjects/MY_TEST_PROJECT_AUTOTUNE/simulation/mechanics.json \
  --settings myProjects/MY_TEST_PROJECT_AUTOTUNE/simulation/native.json --mechanics-check
```

Only after a successful check, run the same command without
--mechanics-check (or start the plant from Studio, not both). A compatible prebuilt image requires no build. Runtime success depends on the selected image and CA timing.

## Faster simulation-only tests

After the initial low-frequency check, try 0.005 mm at 10 Hz (peak velocity 0.314 mm/s, acceleration 19.7 mm/s²). Increase frequency or amplitude individually while checking tracking, plant timing and limits. The external plant timing may limit useful bandwidth; this model does not establish hardware stability or notch effectiveness. Never deploy to hardware.

## Central excitation integration

The opt-in now precedes `require ecmccfg`; it creates one IOC-wide manager and
`<IOC>:MCU-Excite-*` interface. The three module submodules are pinned together.
In Motion Analysis select axis 1, enter a complete motion envelope, then
validate before executing. Smooth step and chirp require a positive ramp time.
Sine/sweep always reset sine mode. No controller gains or notch values are
applied automatically. The nominal mechanical model and controller settings
above remain unchanged. Hardware and full IOC runtime verification are still
required before using this experimental branch outside simulation.

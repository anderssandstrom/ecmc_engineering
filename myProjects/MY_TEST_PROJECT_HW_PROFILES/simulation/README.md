# MY_TEST_PROJECT_HW_PROFILES mechanical commissioning example

Use a dedicated simulated IOC, never
the physical host in the project parameters.

- Startup: ../MY_TEST_PROJECT_HW_PROFILES_startup.cmd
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
specifies +/-100 mm, with soft limits still disabled; the plant bounds are simulation-only fault bounds,
not physical safety protection. Restart the IOC to restore the initial zero
counter before a fresh run.

For diagnostics, from the engineering checkout, after starting the IOC
without any plant:

```sh
export EPICS_CA_AUTO_ADDR_LIST=NO
export EPICS_CA_ADDR_LIST=127.0.0.1
unset EPICS_CA_NAME_SERVERS
.venv/bin/python ecmccfg/tools/simulation/ioc.py --prefix SIMIOC:SIM: --list
.venv/bin/python ecmccfg/tools/simulation/ioc.py --prefix SIMIOC:SIM: \
  --mechanics myProjects/MY_TEST_PROJECT_HW_PROFILES/simulation/mechanics.json \
  --settings myProjects/MY_TEST_PROJECT_HW_PROFILES/simulation/native.json --mechanics-check
```

Only after a successful check, run the same command without
--mechanics-check (or start the plant from Studio, not both). A compatible prebuilt image requires no build. Runtime success depends on the selected image and CA timing.

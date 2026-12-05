# MY_TEST_PROJECT — hardware profiles

Parallel version of [MY_TEST_PROJECT](../MY_TEST_PROJECT), using ECMCCFG v11.2.3_RC1 or newer with hardware profiles and matching ECMC/ECMCCOMP modules. The startup selects Jinja, registers EL7211-9014 and exports DRV_SID/ENC_SID before loading YAML. The profile resolves standard drive and encoder PDO links; physical scaling, reset, input assignments, encoder roles, tuning, PLC and simulation model are preserved. The extra encoder intentionally retains the original illustrative scale.

The IOC name and port (50002) differ from the original project. Use simulation first; do not run both projects against the same physical EtherCAT master. The ONE input links are placeholders, not physical protection. Verify travel limits and hardware before enabling motion.

See [simulation instructions](simulation/README.md). Use a compatible image or local source modules with hardware-profile support.

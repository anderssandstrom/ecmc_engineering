# Autotune hardware-profile test project

Simulation-only derivative of MY_TEST_PROJECT_HW_PROFILES. Use local source modules pinned by the engineering autotune branch. Never deploy this accelerated configuration to physical hardware without reviewing all limits and protection. IOC host localhost, port 50003.

M1 uses CSV, 20 mm/s trajectory velocity, 200 mm/s² acceleration/deceleration, ±100 mm software limits, excitation enabled and a disabled 50 Hz/Q5 notch. The mechanical plant is illustrative and has no deliberately added flexible resonance. See simulation/README.md.

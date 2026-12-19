# Autotune hardware-profile test project

Simulation-only derivative of MY_TEST_PROJECT_HW_PROFILES. Use local source modules pinned by the engineering autotune branch. Never deploy this accelerated configuration to physical hardware without reviewing all limits and protection. IOC host localhost, port 50003.

M1 uses CSV, 20 mm/s trajectory velocity, 200 mm/s² acceleration/deceleration, ±100 mm software limits, excitation enabled and a disabled 10 Hz/Q5 notch. The mechanical plant is illustrative and includes an optional two-mass coupling with a nominal undamped 10 Hz resonance. See simulation/README.md.

The flexible plant uses two 1 kg masses, stiffness 1973.9 N/m and damping 6.28 Ns/m, with a 0.5 ms integration step. The nominal free mechanical mode is 10 Hz; the velocity servo and feedback alter the observed response. Start with small amplitudes and verify actual timing. This is an illustrative simulation, not a measured hardware model.

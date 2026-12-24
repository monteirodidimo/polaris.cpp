// Polaris power governor (D-76). Opt-in: POLARIS_POWER_GOV=1 (GPU) and/or POLARIS_POWER_CPU=1 (CPU governor). Default OFF = zero effect.
// Idle -> sclk/mclk state 0; prefill -> top/top; decode -> mclk top, sclk = POLARIS_POWER_DECODE_SCLK.
// Switches happen only at phase boundaries (update_slots entry); no allocation after init.
#pragma once

enum polaris_power_phase { POLARIS_POWER_PREFILL = 0, POLARIS_POWER_DECODE = 1 };

// no-op unless POLARIS_POWER_GOV=1; first call initialises (reads env, opens sysfs, starts the idle watchdog)
void polaris_power_work(polaris_power_phase phase);

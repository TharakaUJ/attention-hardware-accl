// Clock cycle counter: the low word of the Nios V machine timer mtime, which counts at
// the CPU clock (50 MHz). 32 bits wrap after ~86 s; differences with unsigned
// subtraction are correct across one wrap.
#pragma once
#include <stdint.h>

#include "system.h"

static inline uint32_t cycles(void)
{
    return *(volatile uint32_t *)CPU_TIMER_SW_AGENT_BASE;    // mtime[31:0]
}

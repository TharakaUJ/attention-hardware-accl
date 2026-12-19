// Timing in "laps": one entry per stage, measured with cycles() (50 MHz clock cycles).
#pragma once
#include <stdint.h>
#include <stdio.h>

#include "cycles.h"

#define MAX_LAPS 12
typedef struct {
    const char *name[MAX_LAPS];
    uint32_t cyc[MAX_LAPS], busy[MAX_LAPS];   // busy: cycles the accelerator ran
    int n;
    uint32_t t;
} laps_t;

static inline void lap_start(laps_t *l) { l->n = 0; l->t = cycles(); }

// Close the current stage: cycles since the last lap; busy = accelerator cycles in it
static inline void lap(laps_t *l, const char *name, uint32_t busy)
{
    uint32_t now = cycles();
    if (l->n < MAX_LAPS) {
        l->name[l->n] = name;
        l->cyc[l->n]  = now - l->t;
        l->busy[l->n] = busy;
        l->n++;
    }
    l->t = cycles();
}

static inline uint32_t lap_total(const laps_t *l)
{
    uint32_t sum = 0;
    for (int i = 0; i < l->n; i++) sum += l->cyc[i];
    return sum;
}

static inline void lap_print(const char *title, const laps_t *l)
{
    uint32_t busy = 0;
    printf("\n%s (clock cycles, 50 MHz)          accelerator busy\n", title);
    for (int i = 0; i < l->n; i++) {
        printf("  %-10s %10lu", l->name[i], (unsigned long)l->cyc[i]);
        if (l->busy[i]) printf("   %10lu", (unsigned long)l->busy[i]);
        printf("\n");
        busy += l->busy[i];
    }
    uint32_t total = lap_total(l);
    printf("  %-10s %10lu   %10lu   = %lu us\n", "total", (unsigned long)total,
           (unsigned long)busy, (unsigned long)(total / 50));
}

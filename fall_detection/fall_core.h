/* fall_core.h - streaming two-stage fall detector (plain C, no Arduino calls, float32).
 *
 * Feed it one 100 Hz sample at a time (x, y, z in g, back sensor). Stage 1 runs on every sample: 2nd-order 20 Hz low-pass of
 * the 3 axes, trigger when the filtered norm crosses FC_THR_G upward (at most one trigger per second). Two seconds after a
 * trigger the 3 s window (1 s before, 2 s after) is handed to stage 2 (stage2.h, 7 features + logistic regression) and
 * fc_push() returns an event. Same logic as build_windows.py (triggers/cut) + stage2_features.py; nothing is sent as an alarm here.
 *
 * Memory: about 7.5 kB static (ring buffer + window copy) + about 2.5 kB stack while stage 2 runs.
 * A trigger in the first 1 s after start has no 1 s of history: it is counted (refractory) but gives no event.
 */
#ifndef FALL_CORE_H
#define FALL_CORE_H
#include <math.h>
#include <stdint.h>
#include "stage2.h"

#define FC_THR_G    1.9f          /* stage-1 trigger threshold (g) */
#define FC_REFRACT  100           /* samples (1 s at 100 Hz) */
#define FC_PRE      S2_TRIGGER_IDX /* 100 samples before the trigger */
#define FC_POST     (S2_WIN_LEN - S2_TRIGGER_IDX) /* 200 samples from the trigger on */
#define FC_N        S2_WIN_LEN
#define FC_MAXPEND  4

typedef struct { uint32_t k; uint32_t t_us; float peak; int active; } FcPending;

typedef struct {
    float ring[FC_N][3];          /* last 300 raw samples, circular */
    float win[FC_N * 3];          /* window handed to stage 2 */
    uint32_t n;                   /* samples pushed so far */
    float z1[3], z2[3];           /* stage-1 filter state */
    int prev_above;
    int64_t last_trig;
    FcPending pend[FC_MAXPEND];
} FallDet;

typedef struct {
    uint32_t trig_t_us;           /* time stamp of the trigger sample */
    float peak_g;                 /* max filtered norm in the 0.3 s after the trigger */
    float logit;                  /* stage-2 score */
    int fall;                     /* logit > S2_THR_LOGIT */
} FallEvent;

static inline void fc_init(FallDet *d) {
    for (unsigned i = 0; i < sizeof(FallDet); i++) ((unsigned char *)d)[i] = 0;
    d->last_trig = -1000000000LL;
}

/* returns 1 and fills *ev when a window is finished, else 0 */
static inline int fc_push(FallDet *d, float gx, float gy, float gz, uint32_t t_us, FallEvent *ev) {
    uint32_t idx = d->n;
    float *r = d->ring[idx % FC_N];
    r[0] = gx; r[1] = gy; r[2] = gz;
    d->n = idx + 1;

    float f[3], x[3] = {gx, gy, gz};
    for (int a = 0; a < 3; a++) {                       /* same filter as stage2.h, but running through the whole stream */
        float y = S2_B[0] * x[a] + d->z1[a];
        d->z1[a] = S2_B[1] * x[a] - S2_A[0] * y + d->z2[a];
        d->z2[a] = S2_B[2] * x[a] - S2_A[1] * y;
        f[a] = y;
    }
    float nf = sqrtf(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);

    for (int p = 0; p < FC_MAXPEND; p++)                /* peak over the 30 samples from the trigger on */
        if (d->pend[p].active && idx - d->pend[p].k < 30 && nf > d->pend[p].peak) d->pend[p].peak = nf;

    int above = nf > FC_THR_G;
    if (above && !d->prev_above && (int64_t)idx - d->last_trig >= FC_REFRACT) {
        d->last_trig = idx;
        if (idx >= FC_PRE) {
            for (int p = 0; p < FC_MAXPEND; p++) if (!d->pend[p].active) {
                d->pend[p].active = 1; d->pend[p].k = idx; d->pend[p].t_us = t_us; d->pend[p].peak = nf;
                break;
            }
        }
    }
    d->prev_above = above;

    for (int p = 0; p < FC_MAXPEND; p++) {
        if (d->pend[p].active && idx == d->pend[p].k + FC_POST - 1) {
            uint32_t s0 = d->pend[p].k - FC_PRE;
            for (int j = 0; j < FC_N; j++) {
                const float *q = d->ring[(s0 + j) % FC_N];
                d->win[3 * j] = q[0]; d->win[3 * j + 1] = q[1]; d->win[3 * j + 2] = q[2];
            }
            ev->trig_t_us = d->pend[p].t_us;
            ev->peak_g = d->pend[p].peak;
            ev->logit = s2_logit(d->win);
            ev->fall = ev->logit > S2_THR_LOGIT;
            d->pend[p].active = 0;
            return 1;
        }
    }
    return 0;
}
#endif

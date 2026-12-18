/* stage2.h - stage-2 fall classifier for the ESP32 (float32 only, no heap, about 2.4 kB of stack).
 *
 * Input: one window of S2_WIN_LEN x 3 floats (x, y, z in g, 100 Hz, interleaved x y z x y z ...), cut around the stage-1
 * trigger: sample S2_TRIGGER_IDX (100) is the trigger, 1 s before and 2 s after. Call it 2 s after the trigger.
 * Units: g. The rig streams 500 Hz in m/s^2: block-average 5 samples and divide by 9.80665 first.
 *
 *   float logit = s2_logit(window);   // > S2_THR_LOGIT means fall
 *   int   fall  = s2_is_fall(window);
 *
 * The 7 features are defined in stage2_features.py; stage2_check.py compares this code with the Python version. */
#ifndef STAGE2_H
#define STAGE2_H
#include <math.h>
#include "stage2_model.h"

static inline void s2_features(const float *w, float f[S2_NFEAT]) {
    float nf[S2_WIN_LEN], raw[S2_WIN_LEN];
    float z1[3] = {0, 0, 0}, z2[3] = {0, 0, 0};
    for (int i = 0; i < S2_WIN_LEN; i++) {
        float fx[3];
        for (int a = 0; a < 3; a++) {                       /* 20 Hz low-pass, zero state at window start */
            float x = w[3 * i + a];
            float y = S2_B[0] * x + z1[a];
            z1[a] = S2_B[1] * x - S2_A[0] * y + z2[a];
            z2[a] = S2_B[2] * x - S2_A[1] * y;
            fx[a] = y;
        }
        nf[i] = sqrtf(fx[0] * fx[0] + fx[1] * fx[1] + fx[2] * fx[2]);
        raw[i] = sqrtf(w[3 * i] * w[3 * i] + w[3 * i + 1] * w[3 * i + 1] + w[3 * i + 2] * w[3 * i + 2]);
    }
    float imp = nf[100], rawp = raw[100], ffd = nf[40];
    for (int i = 100; i < 130; i++) { if (nf[i] > imp) imp = nf[i]; if (raw[i] > rawp) rawp = raw[i]; }
    for (int i = 40; i < 100; i++) { if (nf[i] < ffd) ffd = nf[i]; }

    float pre[3] = {0, 0, 0}, post[3] = {0, 0, 0};
    for (int i = 0; i < 30; i++) for (int a = 0; a < 3; a++) pre[a] += w[3 * i + a];
    for (int i = 250; i < 300; i++) for (int a = 0; a < 3; a++) post[a] += w[3 * i + a];
    for (int a = 0; a < 3; a++) { pre[a] /= 30.0f; post[a] /= 50.0f; }
    float dot = pre[0] * post[0] + pre[1] * post[1] + pre[2] * post[2];
    float np_ = sqrtf(pre[0] * pre[0] + pre[1] * pre[1] + pre[2] * pre[2]);
    float nq_ = sqrtf(post[0] * post[0] + post[1] * post[1] + post[2] * post[2]);
    float c = dot / (np_ * nq_ + 1e-9f);
    if (c > 1.0f) c = 1.0f;
    if (c < -1.0f) c = -1.0f;
    float tilt = acosf(c) * (180.0f / 3.14159265358979f);

    float sa = 0, sb = 0, rest = 0;                         /* std over samples 200..299 (after) and 0..49 (before) */
    for (int a = 0; a < 3; a++) {
        float m = 0, v = 0;
        for (int i = 200; i < 300; i++) m += w[3 * i + a];
        m /= 100.0f;
        for (int i = 200; i < 300; i++) { float t = w[3 * i + a] - m; v += t * t; }
        sa += sqrtf(v / 100.0f);
        m = 0; v = 0;
        for (int i = 0; i < 50; i++) m += w[3 * i + a];
        m /= 50.0f;
        for (int i = 0; i < 50; i++) { float t = w[3 * i + a] - m; v += t * t; }
        sb += sqrtf(v / 50.0f);
    }
    for (int i = 250; i < 300; i++) rest += raw[i];
    rest = fabsf(rest / 50.0f - 1.0f);

    f[0] = imp; f[1] = rawp; f[2] = ffd; f[3] = tilt; f[4] = sa; f[5] = rest; f[6] = sb;
}

static inline float s2_logit(const float *w) {
    float f[S2_NFEAT];
    s2_features(w, f);
    float z = S2_INTERCEPT;
    for (int k = 0; k < S2_NFEAT; k++) z += S2_COEF[k] * (f[k] - S2_MEAN[k]) / S2_SCALE[k];
    return z;
}

static inline int s2_is_fall(const float *w) { return s2_logit(w) > S2_THR_LOGIT; }
#endif

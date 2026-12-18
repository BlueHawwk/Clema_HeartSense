/* stage2_check.c - test driver for stage2.h. Reads windows from a binary file and prints features and logit.
 * File: int32 N, then N * 300 * 3 float32. Output: one line per window: f0..f6 logit.
 * Build: gcc -O2 -o stage2_check stage2_check.c -lm      Run: ./stage2_check windows.bin */
#include <stdio.h>
#include <stdlib.h>
#include "stage2.h"

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) return 1;
    int n;
    if (fread(&n, 4, 1, fp) != 1) return 1;
    float *w = (float *)malloc(sizeof(float) * S2_WIN_LEN * 3);
    for (int i = 0; i < n; i++) {
        if (fread(w, sizeof(float), S2_WIN_LEN * 3, fp) != (size_t)(S2_WIN_LEN * 3)) return 1;
        float f[S2_NFEAT];
        s2_features(w, f);
        float z = S2_INTERCEPT;
        for (int k = 0; k < S2_NFEAT; k++) z += S2_COEF[k] * (f[k] - S2_MEAN[k]) / S2_SCALE[k];
        for (int k = 0; k < S2_NFEAT; k++) printf("%.7g ", f[k]);
        printf("%.7g\n", z);
    }
    free(w);
    fclose(fp);
    return 0;
}

/* fall_live_sim.c - runs the on-board logic of fall_live.ino (5-line decimation + fall_core.h) on a recorded CSV, without the board.
 * Prints the same "#EVT,..." lines the board prints. Use it to check the code on a PC:
 *   gcc -O2 -o fall_live_sim fall_live_sim.c -lm
 *   ./fall_live_sim vest_run1.csv > vest_run1_events_sim.txt
 * Input columns: t_us,c1x..bz (m/s^2),... ; the back sensor is columns 11-13. All-zero back lines are skipped like on the board. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fall_core.h"

static FallDet det;

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    FILE *fp = fopen(argv[1], "r");
    if (!fp) return 1;
    char line[1024];
    float sum[3] = {0, 0, 0};
    int n = 0;
    fc_init(&det);
    if (!fgets(line, sizeof line, fp)) return 1;            /* header */
    while (fgets(line, sizeof line, fp)) {
        char *tok = strtok(line, ",");
        if (!tok) continue;
        unsigned long t = strtoul(tok, NULL, 10);
        float v[3] = {0, 0, 0};
        int col = 0;
        while ((tok = strtok(NULL, ",")) && col < 12) {
            col++;
            if (col >= 10 && col <= 12) v[col - 10] = (float)atof(tok);
        }
        if (col < 12 || (v[0] == 0 && v[1] == 0 && v[2] == 0)) continue;
        for (int a = 0; a < 3; a++) sum[a] += v[a];
        if (++n < 5) continue;
        FallEvent ev;
        if (fc_push(&det, sum[0] / 5.0f / 9.80665f, sum[1] / 5.0f / 9.80665f, sum[2] / 5.0f / 9.80665f, (uint32_t)t, &ev))
            printf("#EVT,%lu,%.2f,%.3f,%d\n", (unsigned long)ev.trig_t_us, ev.peak_g, ev.logit, ev.fall);
        sum[0] = sum[1] = sum[2] = 0;
        n = 0;
    }
    fclose(fp);
    return 0;
}

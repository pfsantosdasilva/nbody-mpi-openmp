/*
 * nbody_seq.c - Sequential N-body program.
 *
 * Usage: nbody_seq input.txt
 * Reads and validates the input file (format in nbody.h), advances the system
 * N_STEPS time steps (all forces from the positions at the start of the step,
 * then the update of every body) and writes the final state to stdout in the
 * same format; the header keeps the N_STEPS and dt that were read, so the
 * output can be used as the input of a continued run. Exit status: 0 on
 * success, 1 on an input or output error (message on stderr), 2 on a wrong
 * number of arguments.
 * Timing: if the environment variable NBODY_TIMING is set to 1, one line
 * "nbody_seq timing: n=N steps=S loop_s=T" is written to stderr with the
 * wall-clock time T (seconds, CLOCK_MONOTONIC) of the step loop only; stdout
 * is unchanged.
 * Merging: with NBODY_MERGE=1 (radius factor NBODY_RADIUS_X, see nbody.h),
 * at the start of every step the bodies whose straight path since the start
 * of the previous step brought them closer than the sum of their radii are
 * merged (nbody_find_collisions + nbody_merge), so N can decrease and the
 * output has the final N. The first step only checks the current positions,
 * so in merge mode a run split in two is not identical to one long run.
 * An invalid NBODY_RADIUS_X is an input error (status 1).
 */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nbody.h"

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s input.txt\n", argc > 0 ? argv[0] : "nbody_seq");
        return 2;
    }
    nbody_t b;
    if (nbody_read(argv[1], &b) != 0) {
        return 1;
    }
    double *ax = malloc(b.n * sizeof *ax);
    double *ay = malloc(b.n * sizeof *ay);
    if (ax == NULL || ay == NULL) {
        fprintf(stderr, "cannot allocate memory for %zu accelerations\n", b.n);
        free(ax);
        free(ay);
        nbody_free(&b);
        return 1;
    }
    int merge = 0;
    double radius_x = 1.0;
    double *px = NULL;
    double *py = NULL;
    double *r = NULL;
    nbody_pairs_t pairs = {NULL, 0, 0};
    if (nbody_merge_config(&merge, &radius_x) != 0) {
        free(ax);
        free(ay);
        nbody_free(&b);
        return 1;
    }
    if (merge) {
        px = malloc(b.n * sizeof *px);
        py = malloc(b.n * sizeof *py);
        r = malloc(b.n * sizeof *r);
        if (px == NULL || py == NULL || r == NULL) {
            fprintf(stderr, "cannot allocate memory for the collision check\n");
            free(px);
            free(py);
            free(r);
            free(ax);
            free(ay);
            nbody_free(&b);
            return 1;
        }
        memcpy(px, b.x, b.n * sizeof *px);
        memcpy(py, b.y, b.n * sizeof *py);
        for (size_t i = 0; i < b.n; i++) {
            r[i] = nbody_radius(b.m[i], radius_x);
        }
    }
    int rc = 0;
    const char *timing_env = getenv("NBODY_TIMING");
    const int timing = timing_env != NULL && strcmp(timing_env, "1") == 0;
    const double t0 = now_seconds();
    for (long step = 0; step < b.n_steps && rc == 0; step++) {
        if (merge) {
            size_t removed = 0;
            pairs.len = 0;
            if (nbody_find_collisions(&b, px, py, r, 0, b.n, &pairs) != 0
                || nbody_merge(&b, pairs.ij, pairs.len / 2, &removed) != 0) {
                fprintf(stderr, "cannot allocate memory for the collision merge\n");
                rc = 1;
                break;
            }
            for (size_t i = 0; removed > 0 && i < b.n; i++) {
                r[i] = nbody_radius(b.m[i], radius_x);
            }
            memcpy(px, b.x, b.n * sizeof *px);
            memcpy(py, b.y, b.n * sizeof *py);
        }
        nbody_forces(&b, 0, b.n, ax, ay);
        nbody_update(&b, 0, b.n, ax, ay, b.dt);
    }
    if (timing) {
        fprintf(stderr, "nbody_seq timing: n=%zu steps=%ld loop_s=%.6f\n", b.n, b.n_steps,
                now_seconds() - t0);
    }
    if (rc == 0 && (nbody_write(&b, stdout) != 0 || fflush(stdout) != 0)) {
        fprintf(stderr, "error writing output\n");
        rc = 1;
    }
    free(pairs.ij);
    free(px);
    free(py);
    free(r);
    free(ax);
    free(ay);
    nbody_free(&b);
    return rc;
}

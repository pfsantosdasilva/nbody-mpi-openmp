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
    const char *timing_env = getenv("NBODY_TIMING");
    const int timing = timing_env != NULL && strcmp(timing_env, "1") == 0;
    const double t0 = now_seconds();
    for (long step = 0; step < b.n_steps; step++) {
        nbody_forces(&b, 0, b.n, ax, ay);
        nbody_update(&b, 0, b.n, ax, ay, b.dt);
    }
    if (timing) {
        fprintf(stderr, "nbody_seq timing: n=%zu steps=%ld loop_s=%.6f\n", b.n, b.n_steps,
                now_seconds() - t0);
    }
    int rc = 0;
    if (nbody_write(&b, stdout) != 0 || fflush(stdout) != 0) {
        fprintf(stderr, "error writing output\n");
        rc = 1;
    }
    free(ax);
    free(ay);
    nbody_free(&b);
    return rc;
}

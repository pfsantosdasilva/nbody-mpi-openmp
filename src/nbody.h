/*
 * nbody.h - Public interface of the 2D gravitational N-body core.
 *
 * A body set is stored as a structure of arrays: m, x, y, vx, vy are five
 * double arrays of n elements each (they share one allocation owned by m),
 * plus the run parameters n_steps (number of time steps) and dt (time step).
 *
 * - nbody_alloc / nbody_free: allocate a zero-filled body set for n bodies
 *   (returns -1 for n == 0, n above NBODY_MAX_BODIES or out of memory) and
 *   release it; nbody_free is safe on an already freed or zeroed set.
 * - nbody_read: read and validate an input file. Format, whitespace-separated
 *   tokens: N (integer >= 1), N_STEPS (integer >= 0), dt (finite double > 0),
 *   then N lines "mass x y vx vy" (finite doubles, mass > 0). Missing or
 *   extra tokens, non-numeric tokens, NaN, inf and out-of-range values are
 *   rejected. On error prints one message to stderr, leaves b empty and
 *   returns -1.
 * - nbody_write: print the state in the input format, header "N N_STEPS dt"
 *   followed by one line per body, every double with %.17g (exact round trip).
 *   Returns -1 on a write error.
 */
#ifndef NBODY_H
#define NBODY_H

#include <stddef.h>
#include <stdio.h>

#define NBODY_MAX_BODIES 100000000UL

typedef struct {
    size_t n;
    long n_steps;
    double dt;
    double *m;
    double *x;
    double *y;
    double *vx;
    double *vy;
} nbody_t;

int nbody_alloc(nbody_t *b, size_t n);
void nbody_free(nbody_t *b);
int nbody_read(const char *path, nbody_t *b);
int nbody_write(const nbody_t *b, FILE *out);

#endif

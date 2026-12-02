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
 *
 * Physics (SI units): NBODY_G = 6.67430e-11 is the gravitational constant and
 * NBODY_EPS2 = 1e12 m^2 is the squared Plummer softening length (1000 km). The
 * reference systems are clusters of bodies with random masses (1e20 to 5e21 kg,
 * tools/gen_input.py) about 1e8 m across, and the softening is about 1 % of
 * that size: it keeps the force finite in close encounters between bodies, so
 * the explicit integrator conserves energy,
 * while bodies farther apart than a few softening lengths feel ordinary
 * Newtonian gravity. tools/energy.py uses the same two constants and must be
 * kept in sync.
 * - nbody_forces: accelerations of the bodies first .. first + count - 1 due to
 *   all n bodies, written to ax[0 .. count - 1] and ay[0 .. count - 1]. For
 *   each body i the sum runs over j = 0 .. n - 1 in that fixed order, skipping
 *   j == i, with d = r_j - r_i, r2 = |d|^2 + NBODY_EPS2 and a += G m_j d /
 *   (r2 sqrt(r2)). It has no global state and the sum for one i does not
 *   depend on any other i, so it gives bit-identical results whatever the
 *   split of the i range into blocks or threads.
 * - nbody_update: semi-implicit Euler for bodies first .. first + count - 1:
 *   v += a dt, then x += v dt (with the new v). Callers compute the forces of
 *   all bodies from the positions at the start of the step before updating
 *   any position.
 *
 * Optional merging on collision (perfectly inelastic collisions), used by the
 * programs when NBODY_MERGE=1:
 * - nbody_merge_config: reads NBODY_MERGE (on only when "1") and
 *   NBODY_RADIUS_X (radius factor, finite > 0, default 1). Returns -1 with a
 *   message on stderr for an invalid NBODY_RADIUS_X.
 * - nbody_radius: radius x * (3 m / (4 pi NBODY_RHO))^(1/3) of a body of mass m
 *   (NBODY_RHO = 3000 kg/m^3, rock). All bodies have the same density, so the
 *   radius of a merged body equals (sum of r_i^3)^(1/3) of its parts.
 * - nbody_find_collisions: appends to out every pair (i, j), i in first ..
 *   first + count - 1 and j > i, whose relative position, moving in a straight
 *   line from (px, py) (positions at the previous check) to (x, y) (current
 *   positions), came closer than r[i] + r[j]. Pairs are appended in increasing
 *   i, then j. Returns -1 if the list cannot grow (out of memory).
 * - nbody_merge: joins every group of bodies connected by the given pairs
 *   (chains included) into the body with the lowest index: masses added,
 *   position and velocity at the centre of mass (momentum conserved), sums
 *   taken in increasing index order; the other bodies are removed and the
 *   arrays compacted in order (n decreases). The result does not depend on
 *   the order of the pairs. Bodies outside the groups are not changed.
 *   Stores the number of removed bodies in *removed; returns -1 if out of
 *   memory (b unchanged).
 */
#ifndef NBODY_H
#define NBODY_H

#include <stddef.h>
#include <stdio.h>

#define NBODY_MAX_BODIES 100000000UL
#define NBODY_G 6.67430e-11
#define NBODY_EPS2 1e12
#define NBODY_RHO 3000.0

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

typedef struct {
    unsigned long *ij;
    size_t len;
    size_t cap;
} nbody_pairs_t;

int nbody_alloc(nbody_t *b, size_t n);
void nbody_free(nbody_t *b);
int nbody_read(const char *path, nbody_t *b);
int nbody_write(const nbody_t *b, FILE *out);
void nbody_forces(const nbody_t *b, size_t first, size_t count, double *ax, double *ay);
void nbody_update(nbody_t *b, size_t first, size_t count, const double *ax, const double *ay,
                  double dt);
int nbody_merge_config(int *on, double *radius_x);
double nbody_radius(double m, double x);
int nbody_find_collisions(const nbody_t *b, const double *px, const double *py, const double *r,
                          size_t first, size_t count, nbody_pairs_t *out);
int nbody_merge(nbody_t *b, const unsigned long *ij, size_t npairs, size_t *removed);

#endif

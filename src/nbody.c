/*
 * nbody.c - Body set allocation and validated text input/output.
 *
 * Input is split into whitespace-separated tokens of at most TOKEN_MAX - 1
 * characters. Integers are parsed with strtol and doubles with strtod; a token
 * is accepted only if the whole token was consumed, errno stayed clear and
 * (for doubles) the value is finite; overflow is rejected and underflow to a
 * subnormal or zero is accepted, so every value the program prints can be read
 * back. See nbody.h for the file format.
 * It also holds the force kernel and the time integration step (see nbody.h).
 * The force kernel runs the sum for body i as two branch-free loops, j in [0, i)
 * and j in (i, n), which is the same order as one loop over j = 0 .. n - 1 that
 * skips j == i, so results are bit-identical to it.
 * The optional collision merging (nbody_radius, nbody_find_collisions,
 * nbody_merge) is at the end; nbody_merge groups the pairs with a union-find
 * whose root is always the lowest index of the group.
 */
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "nbody.h"

#define TOKEN_MAX 128
#define PI 3.14159265358979323846

int nbody_alloc(nbody_t *b, size_t n)
{
    memset(b, 0, sizeof *b);
    if (n == 0 || n > NBODY_MAX_BODIES) {
        return -1;
    }
    double *block = calloc(5 * n, sizeof *block);
    if (block == NULL) {
        return -1;
    }
    b->n = n;
    b->m = block;
    b->x = block + n;
    b->y = block + 2 * n;
    b->vx = block + 3 * n;
    b->vy = block + 4 * n;
    return 0;
}

void nbody_free(nbody_t *b)
{
    free(b->m);
    memset(b, 0, sizeof *b);
}

static int next_token(FILE *f, char *buf, size_t cap)
{
    int c = getc(f);
    while (c != EOF && isspace(c)) {
        c = getc(f);
    }
    if (c == EOF) {
        return ferror(f) ? -1 : 0;
    }
    size_t len = 0;
    while (c != EOF && !isspace(c)) {
        if (len + 1 >= cap) {
            return -1;
        }
        buf[len++] = (char)c;
        c = getc(f);
    }
    buf[len] = '\0';
    return 1;
}

static int read_token(FILE *f, const char *path, const char *what, char *buf)
{
    int rc = next_token(f, buf, TOKEN_MAX);
    if (rc == 0) {
        fprintf(stderr, "%s: unexpected end of file while reading %s\n", path, what);
        return -1;
    }
    if (rc < 0) {
        fprintf(stderr, "%s: cannot read %s (read error or token too long)\n", path, what);
        return -1;
    }
    return 0;
}

static int read_long(FILE *f, const char *path, const char *what, long *out)
{
    char buf[TOKEN_MAX];
    if (read_token(f, path, what, buf) != 0) {
        return -1;
    }
    char *end;
    errno = 0;
    long v = strtol(buf, &end, 10);
    if (end == buf || *end != '\0' || errno != 0) {
        fprintf(stderr, "%s: invalid integer for %s: '%s'\n", path, what, buf);
        return -1;
    }
    *out = v;
    return 0;
}

static int read_double(FILE *f, const char *path, const char *what, double *out)
{
    char buf[TOKEN_MAX];
    if (read_token(f, path, what, buf) != 0) {
        return -1;
    }
    char *end;
    errno = 0;
    double v = strtod(buf, &end);
    if (end == buf || *end != '\0' || (errno != 0 && errno != ERANGE) || !isfinite(v)) {
        fprintf(stderr, "%s: invalid number for %s: '%s'\n", path, what, buf);
        return -1;
    }
    *out = v;
    return 0;
}

static int read_bodies(FILE *f, const char *path, nbody_t *b)
{
    char what[64];
    for (size_t i = 0; i < b->n; i++) {
        double *fields[5] = { &b->m[i], &b->x[i], &b->y[i], &b->vx[i], &b->vy[i] };
        const char *names[5] = { "mass", "x", "y", "vx", "vy" };
        for (int k = 0; k < 5; k++) {
            snprintf(what, sizeof what, "%s of body %zu", names[k], i + 1);
            if (read_double(f, path, what, fields[k]) != 0) {
                return -1;
            }
        }
        if (b->m[i] <= 0.0) {
            fprintf(stderr, "%s: mass of body %zu must be positive\n", path, i + 1);
            return -1;
        }
    }
    return 0;
}

int nbody_read(const char *path, nbody_t *b)
{
    memset(b, 0, sizeof *b);
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "%s: cannot open file: %s\n", path, strerror(errno));
        return -1;
    }

    long n;
    long n_steps;
    double dt;
    if (read_long(f, path, "N", &n) != 0 || read_long(f, path, "N_STEPS", &n_steps) != 0
        || read_double(f, path, "dt", &dt) != 0) {
        fclose(f);
        return -1;
    }
    if (n < 1 || (unsigned long)n > NBODY_MAX_BODIES) {
        fprintf(stderr, "%s: N must be between 1 and %lu, got %ld\n", path, NBODY_MAX_BODIES, n);
        fclose(f);
        return -1;
    }
    if (n_steps < 0) {
        fprintf(stderr, "%s: N_STEPS must be >= 0, got %ld\n", path, n_steps);
        fclose(f);
        return -1;
    }
    if (dt <= 0.0) {
        fprintf(stderr, "%s: dt must be positive\n", path);
        fclose(f);
        return -1;
    }
    if (nbody_alloc(b, (size_t)n) != 0) {
        fprintf(stderr, "%s: cannot allocate memory for %ld bodies\n", path, n);
        fclose(f);
        return -1;
    }
    b->n_steps = n_steps;
    b->dt = dt;

    char extra[TOKEN_MAX];
    int rc = read_bodies(f, path, b);
    if (rc == 0) {
        int t = next_token(f, extra, sizeof extra);
        if (t != 0) {
            fprintf(stderr, "%s: unexpected extra data after the last body (N = %ld)\n", path, n);
            rc = -1;
        }
    }
    fclose(f);
    if (rc != 0) {
        nbody_free(b);
        return -1;
    }
    return 0;
}

int nbody_write(const nbody_t *b, FILE *out)
{
    if (fprintf(out, "%zu %ld %.17g\n", b->n, b->n_steps, b->dt) < 0) {
        return -1;
    }
    for (size_t i = 0; i < b->n; i++) {
        if (fprintf(out, "%.17g %.17g %.17g %.17g %.17g\n", b->m[i], b->x[i], b->y[i],
                    b->vx[i], b->vy[i]) < 0) {
            return -1;
        }
    }
    return 0;
}

void nbody_forces(const nbody_t *b, size_t first, size_t count, double *ax, double *ay)
{
    const size_t n = b->n;
    const double *restrict m = b->m;
    const double *restrict x = b->x;
    const double *restrict y = b->y;
    for (size_t k = 0; k < count; k++) {
        const size_t i = first + k;
        const double xi = x[i];
        const double yi = y[i];
        double sx = 0.0;
        double sy = 0.0;
        for (size_t j = 0; j < i; j++) {
            const double dx = x[j] - xi;
            const double dy = y[j] - yi;
            const double r2 = dx * dx + dy * dy + NBODY_EPS2;
            const double inv = 1.0 / (r2 * sqrt(r2));
            const double s = NBODY_G * m[j] * inv;
            sx += s * dx;
            sy += s * dy;
        }
        for (size_t j = i + 1; j < n; j++) {
            const double dx = x[j] - xi;
            const double dy = y[j] - yi;
            const double r2 = dx * dx + dy * dy + NBODY_EPS2;
            const double inv = 1.0 / (r2 * sqrt(r2));
            const double s = NBODY_G * m[j] * inv;
            sx += s * dx;
            sy += s * dy;
        }
        ax[k] = sx;
        ay[k] = sy;
    }
}

void nbody_update(nbody_t *b, size_t first, size_t count, const double *ax, const double *ay,
                  double dt)
{
    for (size_t k = 0; k < count; k++) {
        const size_t i = first + k;
        b->vx[i] += ax[k] * dt;
        b->vy[i] += ay[k] * dt;
        b->x[i] += b->vx[i] * dt;
        b->y[i] += b->vy[i] * dt;
    }
}

int nbody_merge_config(int *on, double *radius_x)
{
    const char *merge = getenv("NBODY_MERGE");
    const char *factor = getenv("NBODY_RADIUS_X");
    *on = merge != NULL && strcmp(merge, "1") == 0;
    *radius_x = 1.0;
    if (factor != NULL) {
        char *end;
        errno = 0;
        double v = strtod(factor, &end);
        if (end == factor || *end != '\0' || errno != 0 || !isfinite(v) || v <= 0.0) {
            fprintf(stderr, "NBODY_RADIUS_X must be a finite number > 0, got '%s'\n", factor);
            return -1;
        }
        *radius_x = v;
    }
    return 0;
}

double nbody_radius(double m, double x)
{
    return x * cbrt(3.0 * m / (4.0 * PI * NBODY_RHO));
}

static int pairs_push(nbody_pairs_t *out, size_t i, size_t j)
{
    if (out->len + 2 > out->cap) {
        size_t cap = out->cap ? 2 * out->cap : 64;
        unsigned long *ij = realloc(out->ij, cap * sizeof *ij);
        if (ij == NULL) {
            return -1;
        }
        out->ij = ij;
        out->cap = cap;
    }
    out->ij[out->len++] = (unsigned long)i;
    out->ij[out->len++] = (unsigned long)j;
    return 0;
}

int nbody_find_collisions(const nbody_t *b, const double *px, const double *py, const double *r,
                          size_t first, size_t count, nbody_pairs_t *out)
{
    for (size_t i = first; i < first + count; i++) {
        for (size_t j = i + 1; j < b->n; j++) {
            const double x0 = px[j] - px[i];
            const double y0 = py[j] - py[i];
            const double dx = (b->x[j] - b->x[i]) - x0;
            const double dy = (b->y[j] - b->y[i]) - y0;
            const double d2 = dx * dx + dy * dy;
            double t = 1.0;
            if (d2 > 0.0) {
                t = -(x0 * dx + y0 * dy) / d2;
                t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
            }
            const double cx = x0 + t * dx;
            const double cy = y0 + t * dy;
            const double reach = r[i] + r[j];
            if (cx * cx + cy * cy < reach * reach && pairs_push(out, i, j) != 0) {
                return -1;
            }
        }
    }
    return 0;
}

static size_t find_root(size_t *parent, size_t i)
{
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

int nbody_merge(nbody_t *b, const unsigned long *ij, size_t npairs, size_t *removed)
{
    const size_t n = b->n;
    *removed = 0;
    if (npairs == 0) {
        return 0;
    }
    size_t *parent = malloc(n * sizeof *parent);
    double *sum = malloc(5 * n * sizeof *sum);
    if (parent == NULL || sum == NULL) {
        free(parent);
        free(sum);
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        parent[i] = i;
    }
    for (size_t k = 0; k < npairs; k++) {
        size_t a = find_root(parent, ij[2 * k]);
        size_t c = find_root(parent, ij[2 * k + 1]);
        if (a != c) {
            parent[a > c ? a : c] = a < c ? a : c;
        }
    }
    double *mt = sum;
    double *sx = sum + n;
    double *sy = sum + 2 * n;
    double *svx = sum + 3 * n;
    double *svy = sum + 4 * n;
    for (size_t i = 0; i < n; i++) {
        mt[i] = 0.0;
    }
    for (size_t i = 0; i < n; i++) {
        const size_t root = find_root(parent, i);
        if (root == i) {
            continue;
        }
        if (mt[root] == 0.0) {
            mt[root] = b->m[root];
            sx[root] = b->m[root] * b->x[root];
            sy[root] = b->m[root] * b->y[root];
            svx[root] = b->m[root] * b->vx[root];
            svy[root] = b->m[root] * b->vy[root];
        }
        mt[root] += b->m[i];
        sx[root] += b->m[i] * b->x[i];
        sy[root] += b->m[i] * b->y[i];
        svx[root] += b->m[i] * b->vx[i];
        svy[root] += b->m[i] * b->vy[i];
    }
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        if (find_root(parent, i) != i) {
            continue;
        }
        if (mt[i] != 0.0) {
            b->m[w] = mt[i];
            b->x[w] = sx[i] / mt[i];
            b->y[w] = sy[i] / mt[i];
            b->vx[w] = svx[i] / mt[i];
            b->vy[w] = svy[i] / mt[i];
        } else {
            b->m[w] = b->m[i];
            b->x[w] = b->x[i];
            b->y[w] = b->y[i];
            b->vx[w] = b->vx[i];
            b->vy[w] = b->vy[i];
        }
        w++;
    }
    *removed = n - w;
    b->n = w;
    free(parent);
    free(sum);
    return 0;
}

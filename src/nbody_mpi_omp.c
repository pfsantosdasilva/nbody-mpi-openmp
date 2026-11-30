#include <mpi.h>
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nbody.h"

static void forces_omp_global(const nbody_t *b, const double *restrict x_all,
                              const double *restrict y_all, size_t first, size_t count,
                              double *restrict ax, double *restrict ay)
{
    const size_t n = b->n;
    const double *restrict m = b->m;

    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < count; k++) {
        const size_t i = first + k;
        const double xi = x_all[i];
        const double yi = y_all[i];
        double sx = 0.0;
        double sy = 0.0;

        for (size_t j = 0; j < n; j++) {
            if (j == i) {
                continue;
            }
            const double dx = x_all[j] - xi;
            const double dy = y_all[j] - yi;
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

static void update_omp(nbody_t *b, size_t first, size_t count,
                       const double *restrict ax, const double *restrict ay, double dt)
{
    #pragma omp parallel for schedule(static)
    for (size_t k = 0; k < count; k++) {
        const size_t i = first + k;
        b->vx[i] += ax[k] * dt;
        b->vy[i] += ay[k] * dt;
        b->x[i] += b->vx[i] * dt;
        b->y[i] += b->vy[i] * dt;
    }
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Uso: %s <arquivo_entrada>\n", argv[0]);
        return EXIT_FAILURE;
    }

    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    nbody_t b;
    memset(&b, 0, sizeof b);
    int ok = 0;

    if (rank == 0) {
        if (nbody_read(argv[1], &b) == 0) {
            ok = 1;
        }
    }

    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    size_t n = b.n;
    long n_steps = b.n_steps;
    double dt = b.dt;

    MPI_Bcast(&n, 1, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_steps, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dt, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        if (nbody_alloc(&b, n) != 0) {
            fprintf(stderr, "Rank %d: falha ao alocar memoria\n", rank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        b.n_steps = n_steps;
        b.dt = dt;
    }

    MPI_Bcast(b.m, (int)(5 * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    size_t base = n / (size_t)nprocs;
    size_t rem  = n % (size_t)nprocs;
    size_t count = base + ((size_t)rank < rem ? 1u : 0u);
    size_t first = (size_t)rank * base + ((size_t)rank < rem ? (size_t)rank : rem);

    int *counts = malloc((size_t)nprocs * sizeof *counts);
    int *displs = malloc((size_t)nprocs * sizeof *displs);
    for (int r = 0; r < nprocs; r++) {
        size_t c = base + ((size_t)r < rem ? 1u : 0u);
        size_t f = (size_t)r * base + ((size_t)r < rem ? (size_t)r : rem);
        counts[r] = (int)c;
        displs[r] = (int)f;
    }

    double *x_all = malloc(n * sizeof *x_all);
    double *y_all = malloc(n * sizeof *y_all);
    double *ax = malloc((count > 0 ? count : 1u) * sizeof *ax);
    double *ay = malloc((count > 0 ? count : 1u) * sizeof *ay);

    for (long step = 0; step < n_steps; step++) {
        MPI_Allgatherv(&b.x[first], counts[rank], MPI_DOUBLE,
                       x_all, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgatherv(&b.y[first], counts[rank], MPI_DOUBLE,
                       y_all, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);

        forces_omp_global(&b, x_all, y_all, first, count, ax, ay);
        update_omp(&b, first, count, ax, ay, dt);
    }

    MPI_Gatherv(&b.x[first], counts[rank], MPI_DOUBLE,
                b.x, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(&b.y[first], counts[rank], MPI_DOUBLE,
                b.y, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(&b.vx[first], counts[rank], MPI_DOUBLE,
                b.vx, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gatherv(&b.vy[first], counts[rank], MPI_DOUBLE,
                b.vy, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        nbody_write(&b, stdout);
    }

    free(ax);
    free(ay);
    free(x_all);
    free(y_all);
    free(counts);
    free(displs);
    nbody_free(&b);
    MPI_Finalize();
    return EXIT_SUCCESS;
}

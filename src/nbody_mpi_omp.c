/*
 * nbody_mpi_omp.c - Hybrid MPI + OpenMP N-body simulation (binary nbody_hybrid).
 *
 * Usage: mpirun -np P ./nbody_hybrid input.txt
 * The number of OpenMP threads per process is taken from OMP_NUM_THREADS. When
 * more processes x threads than cores are started (for example mpirun
 * --oversubscribe on a small machine) set OMP_WAIT_POLICY=passive, otherwise
 * idle threads busy-wait and the run becomes orders of magnitude slower.
 * The input and output formats are those of nbody_seq (see nbody.h); the output
 * is written to stdout by rank 0 and is bit-identical to the sequential one for
 * any P and any number of threads.
 *
 * Initial state: rank 0 reads and validates the file, broadcasts a status flag
 * (so that every rank learns about an input error and exits), then broadcasts
 * the header and the whole state (masses, positions, velocities) once with a
 * single MPI_Bcast, which is simpler than scattering the blocks. The masses
 * never change, so they are not communicated again.
 *
 * Distribution: the bodies are split into P contiguous blocks whose sizes
 * differ by at most one (the first N mod P ranks get one extra body); when
 * P > N the last ranks own no bodies and only take part in the collectives.
 * Every step does an in-place MPI_Allgatherv of the positions x and y, so each
 * rank holds all positions, then a parallel region in which each thread takes a
 * contiguous sub-block of the local block (sizes differ by at most one), calls
 * nbody_forces on it, waits at a barrier until every thread has finished
 * reading the positions, and calls nbody_update on it. Velocities stay with the
 * owner and are gathered on rank 0 together with the final positions. MPI is
 * only called outside parallel regions (MPI_THREAD_FUNNELED). Since all the
 * arithmetic is done by the shared kernel, the results do not depend on P or
 * on the thread count.
 *
 * Exit status: 0 success; 1 input or output error (message on stderr from
 * rank 0); 2 wrong number of arguments (usage on stderr from rank 0). Fatal
 * MPI or memory errors abort the whole job with status 1.
 */
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nbody.h"

static void die(int rank, const char *msg)
{
    fprintf(stderr, "rank %d: %s\n", rank, msg);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
}

static void block_of(size_t n, size_t parts, size_t idx, size_t *first, size_t *count)
{
    size_t base = n / parts;
    size_t rem = n % parts;
    *count = base + (idx < rem ? 1u : 0u);
    *first = idx * base + (idx < rem ? idx : rem);
}

int main(int argc, char **argv)
{
    int provided = 0;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) != MPI_SUCCESS) {
        fprintf(stderr, "MPI initialisation failed\n");
        return EXIT_FAILURE;
    }

    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    if (provided < MPI_THREAD_FUNNELED) {
        die(rank, "the MPI library does not provide MPI_THREAD_FUNNELED");
    }

    if (argc != 2) {
        if (rank == 0) {
            fprintf(stderr, "usage: mpirun -np P %s input.txt\n", argv[0]);
        }
        MPI_Finalize();
        return 2;
    }

    nbody_t b;
    memset(&b, 0, sizeof b);
    int ok = 0;
    if (rank == 0 && nbody_read(argv[1], &b) == 0) {
        ok = 1;
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!ok) {
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    unsigned long n_ul = (unsigned long)b.n;
    long n_steps = b.n_steps;
    double dt = b.dt;
    MPI_Bcast(&n_ul, 1, MPI_UNSIGNED_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_steps, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&dt, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    const size_t n = (size_t)n_ul;

    if (rank != 0) {
        if (nbody_alloc(&b, n) != 0) {
            die(rank, "cannot allocate memory for the bodies");
        }
        b.n_steps = n_steps;
        b.dt = dt;
    }
    MPI_Bcast(b.m, (int)(5 * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    size_t first;
    size_t count;
    block_of(n, (size_t)nprocs, (size_t)rank, &first, &count);

    int *counts = malloc((size_t)nprocs * sizeof *counts);
    int *displs = malloc((size_t)nprocs * sizeof *displs);
    double *ax = malloc((count > 0 ? count : 1u) * sizeof *ax);
    double *ay = malloc((count > 0 ? count : 1u) * sizeof *ay);
    if (counts == NULL || displs == NULL || ax == NULL || ay == NULL) {
        die(rank, "cannot allocate memory for the work buffers");
    }
    for (int r = 0; r < nprocs; r++) {
        size_t f;
        size_t c;
        block_of(n, (size_t)nprocs, (size_t)r, &f, &c);
        counts[r] = (int)c;
        displs[r] = (int)f;
    }

    for (long step = 0; step < n_steps; step++) {
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.x, counts, displs, MPI_DOUBLE,
                       MPI_COMM_WORLD);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.y, counts, displs, MPI_DOUBLE,
                       MPI_COMM_WORLD);

        #pragma omp parallel
        {
            size_t t_first;
            size_t t_count;
            block_of(count, (size_t)omp_get_num_threads(), (size_t)omp_get_thread_num(),
                     &t_first, &t_count);
            nbody_forces(&b, first + t_first, t_count, ax + t_first, ay + t_first);
            #pragma omp barrier
            nbody_update(&b, first + t_first, t_count, ax + t_first, ay + t_first, dt);
        }
    }

    if (rank == 0) {
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.x, counts, displs, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.y, counts, displs, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.vx, counts, displs, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        MPI_Gatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.vy, counts, displs, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
    } else {
        MPI_Gatherv(&b.x[first], (int)count, MPI_DOUBLE, NULL, NULL, NULL, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        MPI_Gatherv(&b.y[first], (int)count, MPI_DOUBLE, NULL, NULL, NULL, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        MPI_Gatherv(&b.vx[first], (int)count, MPI_DOUBLE, NULL, NULL, NULL, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
        MPI_Gatherv(&b.vy[first], (int)count, MPI_DOUBLE, NULL, NULL, NULL, MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
    }

    int status = EXIT_SUCCESS;
    if (rank == 0) {
        if (nbody_write(&b, stdout) != 0 || fflush(stdout) != 0) {
            fprintf(stderr, "error writing the output\n");
            status = EXIT_FAILURE;
        }
    }

    free(ax);
    free(ay);
    free(counts);
    free(displs);
    nbody_free(&b);
    MPI_Finalize();
    return status;
}

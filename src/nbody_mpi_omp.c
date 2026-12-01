/*
 * nbody_mpi_omp.c - Hybrid MPI + OpenMP N-body simulation (binary nbody_hybrid).
 *
 * Usage: mpirun -np P ./nbody_hybrid input.txt
 * The number of OpenMP threads per process is taken from OMP_NUM_THREADS. When
 * more processes x threads than cores are started (for example mpirun
 * --oversubscribe on a small machine) set OMP_WAIT_POLICY=passive, otherwise
 * idle threads busy-wait and the run becomes orders of magnitude slower. Open
 * MPI binds each process to one core by default for P <= 2, so with more than
 * one thread use mpirun --map-by slot:PE=T or --bind-to none.
 * The input and output formats are those of nbody_seq (see nbody.h); the output
 * is written to stdout by rank 0 and is bit-identical to the sequential one for
 * any P and any number of threads.
 *
 * Initial state: rank 0 reads and validates the file, broadcasts a status flag
 * (so that every rank learns about an input error and exits), then broadcasts
 * the header and the whole state (masses, positions, velocities) once with a
 * single MPI_Bcast, which is simpler than scattering the blocks. The masses
 * are not communicated again: they change only through merges (below), which
 * every rank applies identically.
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
 * Merging (NBODY_MERGE=1, radius factor NBODY_RADIUS_X, see nbody.h and
 * nbody_seq.c): after the position exchange of every step each thread checks
 * its sub-block for collisions with nbody_find_collisions (positions at the
 * previous check in px, py); the pair lists are exchanged with MPI_Allgather
 * (lengths) and MPI_Allgatherv, and only when there is at least one pair the
 * velocities are gathered too and every rank applies the same nbody_merge to
 * the whole state, then recomputes the blocks for the new N. nbody_merge does
 * not depend on the pair order, so the result equals the sequential one. With
 * merging off none of this runs. In the timing line below the collision check
 * counts as computation and the exchange of pairs and velocities as
 * communication.
 *
 * Timing: if the environment variable NBODY_TIMING is set to 1, rank 0 writes
 * one line to stderr (stdout is unchanged):
 *   nbody_hybrid timing: p=P t=T n=N steps=S loop_s=L comp_s=C comm_s=M
 * T is omp_get_max_threads(). Each rank measures with MPI_Wtime the whole step
 * loop (L), the time inside the OpenMP force/update regions (C) and the time in
 * MPI_Allgatherv (M, which also absorbs waiting for slower ranks). L is the
 * maximum over the ranks, C and M are the means over the ranks (no extra
 * barriers), so C + M is close to L and load imbalance shows up in M.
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
    int merge = 0;
    double radius_x = 1.0;
    if (rank == 0 && nbody_merge_config(&merge, &radius_x) == 0
        && nbody_read(argv[1], &b) == 0) {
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
    MPI_Bcast(&merge, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&radius_x, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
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

    double *px = NULL;
    double *py = NULL;
    double *r = NULL;
    unsigned long *all_pairs = NULL;
    int *plens = NULL;
    int *poffs = NULL;
    nbody_pairs_t local = {NULL, 0, 0};
    nbody_pairs_t *tpairs = NULL;
    const int nthreads = omp_get_max_threads();
    if (merge) {
        px = malloc(n * sizeof *px);
        py = malloc(n * sizeof *py);
        r = malloc(n * sizeof *r);
        plens = malloc((size_t)nprocs * sizeof *plens);
        poffs = malloc((size_t)nprocs * sizeof *poffs);
        tpairs = calloc((size_t)nthreads, sizeof *tpairs);
        if (px == NULL || py == NULL || r == NULL || plens == NULL || poffs == NULL
            || tpairs == NULL) {
            die(rank, "cannot allocate memory for the collision check");
        }
        memcpy(px, b.x, n * sizeof *px);
        memcpy(py, b.y, n * sizeof *py);
        for (size_t i = 0; i < n; i++) {
            r[i] = nbody_radius(b.m[i], radius_x);
        }
    }

    const char *timing_env = getenv("NBODY_TIMING");
    const int timing = timing_env != NULL && strcmp(timing_env, "1") == 0;
    double comp_s = 0.0;
    double comm_s = 0.0;
    const double loop_t0 = MPI_Wtime();
    for (long step = 0; step < n_steps; step++) {
        const double t0 = MPI_Wtime();
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.x, counts, displs, MPI_DOUBLE,
                       MPI_COMM_WORLD);
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.y, counts, displs, MPI_DOUBLE,
                       MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        comm_s += t1 - t0;

        if (merge) {
            int failed = 0;
            #pragma omp parallel reduction(|| : failed)
            {
                size_t t_first;
                size_t t_count;
                nbody_pairs_t *mine = &tpairs[omp_get_thread_num()];
                block_of(count, (size_t)omp_get_num_threads(), (size_t)omp_get_thread_num(),
                         &t_first, &t_count);
                mine->len = 0;
                failed = nbody_find_collisions(&b, px, py, r, first + t_first, t_count, mine) != 0;
            }
            local.len = 0;
            for (int t = 0; t < nthreads && !failed; t++) {
                for (size_t k = 0; k < tpairs[t].len; k++) {
                    if (local.len == local.cap) {
                        size_t cap = local.cap ? 2 * local.cap : 64;
                        unsigned long *ij = realloc(local.ij, cap * sizeof *ij);
                        if (ij == NULL) {
                            failed = 1;
                            break;
                        }
                        local.ij = ij;
                        local.cap = cap;
                    }
                    local.ij[local.len++] = tpairs[t].ij[k];
                }
            }
            if (failed) {
                die(rank, "cannot allocate memory for the collision check");
            }
            const double t2 = MPI_Wtime();
            comp_s += t2 - t1;

            int mylen = (int)local.len;
            MPI_Allgather(&mylen, 1, MPI_INT, plens, 1, MPI_INT, MPI_COMM_WORLD);
            size_t total = 0;
            for (int q = 0; q < nprocs; q++) {
                poffs[q] = (int)total;
                total += (size_t)plens[q];
            }
            if (total > 0) {
                unsigned long *grown = realloc(all_pairs, total * sizeof *grown);
                if (grown == NULL) {
                    die(rank, "cannot allocate memory for the collision pairs");
                }
                all_pairs = grown;
                MPI_Allgatherv(local.ij, mylen, MPI_UNSIGNED_LONG, all_pairs, plens, poffs,
                               MPI_UNSIGNED_LONG, MPI_COMM_WORLD);
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.vx, counts, displs, MPI_DOUBLE,
                               MPI_COMM_WORLD);
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, b.vy, counts, displs, MPI_DOUBLE,
                               MPI_COMM_WORLD);
                size_t removed = 0;
                if (nbody_merge(&b, all_pairs, total / 2, &removed) != 0) {
                    die(rank, "cannot allocate memory for the collision merge");
                }
                for (size_t i = 0; i < b.n; i++) {
                    r[i] = nbody_radius(b.m[i], radius_x);
                }
                block_of(b.n, (size_t)nprocs, (size_t)rank, &first, &count);
                /* a smaller N never gives a rank more bodies, so ax and ay still fit */
                for (int q = 0; q < nprocs; q++) {
                    size_t f;
                    size_t c;
                    block_of(b.n, (size_t)nprocs, (size_t)q, &f, &c);
                    counts[q] = (int)c;
                    displs[q] = (int)f;
                }
            }
            memcpy(px, b.x, b.n * sizeof *px);
            memcpy(py, b.y, b.n * sizeof *py);
            t1 = MPI_Wtime();
            comm_s += t1 - t2;
        }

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
        comp_s += MPI_Wtime() - t1;
    }
    const double loop_s = MPI_Wtime() - loop_t0;

    if (timing) {
        double local[3] = {loop_s, comp_s, comm_s};
        double max[3];
        double sum[3];
        MPI_Reduce(local, max, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(local, sum, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            fprintf(stderr,
                    "nbody_hybrid timing: p=%d t=%d n=%zu steps=%ld loop_s=%.6f comp_s=%.6f "
                    "comm_s=%.6f\n",
                    nprocs, omp_get_max_threads(), n, n_steps, max[0], sum[1] / nprocs,
                    sum[2] / nprocs);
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

    for (int t = 0; merge && t < nthreads; t++) {
        free(tpairs[t].ij);
    }
    free(tpairs);
    free(local.ij);
    free(all_pairs);
    free(plens);
    free(poffs);
    free(px);
    free(py);
    free(r);
    free(ax);
    free(ay);
    free(counts);
    free(displs);
    nbody_free(&b);
    MPI_Finalize();
    return status;
}

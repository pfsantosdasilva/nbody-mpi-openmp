/*
 * allgather_bench.c - Micro-benchmark of the communication done by nbody_hybrid.
 *
 * Usage: mpirun -np P ./allgather_bench [max_n]
 * For N = 256, 512, ..., max_n (default 262144) it times one simulation step's
 * communication: two in-place MPI_Allgatherv of N doubles (the x and y arrays)
 * with the same block distribution as nbody_hybrid, so 16 N bytes are gathered
 * per step. Each size is warmed up, then repeated until about 0.2 s have passed
 * (at least 10 repetitions); every rank measures its own mean time per step
 * with MPI_Wtime and the maximum over the ranks is reported.
 * Rank 0 writes CSV to stdout: a header line "p,n,bytes,reps,step_s", then one
 * line per size in increasing order. The values can be used to fit a latency +
 * bandwidth model t = a + b * bytes.
 * Exit status: 0 success, 1 out of memory (the job is aborted), 2 bad argument.
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MIN_N 256L
#define WARMUP 5
#define MIN_REPS 10
#define TARGET_S 0.2

static void exchange(double *x, double *y, const int *counts, const int *displs)
{
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, x, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DOUBLE, y, counts, displs, MPI_DOUBLE, MPI_COMM_WORLD);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0;
    int nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    long max_n = 262144L;
    if (argc > 2 || (argc == 2 && (max_n = strtol(argv[1], NULL, 10)) < MIN_N)) {
        if (rank == 0) {
            fprintf(stderr, "usage: mpirun -np P %s [max_n >= %ld]\n", argv[0], MIN_N);
        }
        MPI_Finalize();
        return 2;
    }

    double *x = malloc((size_t)max_n * sizeof *x);
    double *y = malloc((size_t)max_n * sizeof *y);
    int *counts = malloc((size_t)nprocs * sizeof *counts);
    int *displs = malloc((size_t)nprocs * sizeof *displs);
    if (x == NULL || y == NULL || counts == NULL || displs == NULL) {
        fprintf(stderr, "rank %d: out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (long i = 0; i < max_n; i++) {
        x[i] = (double)i;
        y[i] = (double)-i;
    }

    if (rank == 0) {
        printf("p,n,bytes,reps,step_s\n");
    }
    for (long n = MIN_N; n <= max_n; n *= 2) {
        long base = n / nprocs;
        long rem = n % nprocs;
        for (int r = 0; r < nprocs; r++) {
            counts[r] = (int)(base + (r < rem ? 1 : 0));
            displs[r] = (int)(r * base + (r < rem ? r : rem));
        }
        for (int i = 0; i < WARMUP; i++) {
            exchange(x, y, counts, displs);
        }

        double t0 = MPI_Wtime();
        exchange(x, y, counts, displs);
        double once = MPI_Wtime() - t0;
        MPI_Allreduce(MPI_IN_PLACE, &once, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        long reps = once > 0.0 ? (long)(TARGET_S / once) : 1000L;
        reps = reps < MIN_REPS ? MIN_REPS : (reps > 100000L ? 100000L : reps);

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        for (long i = 0; i < reps; i++) {
            exchange(x, y, counts, displs);
        }
        double step_s = (MPI_Wtime() - t0) / (double)reps;
        MPI_Reduce(rank == 0 ? MPI_IN_PLACE : &step_s, &step_s, 1, MPI_DOUBLE, MPI_MAX, 0,
                   MPI_COMM_WORLD);
        if (rank == 0) {
            printf("%d,%ld,%ld,%ld,%.9e\n", nprocs, n, 16 * n, reps, step_s);
        }
    }

    free(x);
    free(y);
    free(counts);
    free(displs);
    MPI_Finalize();
    return 0;
}

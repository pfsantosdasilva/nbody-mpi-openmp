# Sequential profile notes

Input: `tools/gen_input.py 5000 50 10 1` (N = 5000 bodies with random masses, 50 steps), built with
`gcc -O3 -pg -fno-inline` (`make profile`, full report in `results/gprof_seq.txt`).
Machine: 2-core Celeron, gcc 13.

## Where the time goes

| Function | Share of run time | Complexity |
| --- | --- | --- |
| `nbody_forces` | 100.0 % (4.82 s of 4.82 s sampled) | O(N^2) per step |
| `nbody_update` | 0.0 % | O(N) per step |
| `nbody_read` / `nbody_write` | 0.0 % | O(N), once |

The force kernel is the hotspot: it accounts for essentially all of the run time, since it
evaluates N(N-1) pair interactions per step. The update is linear in N and the file I/O runs
once, so both are below the sampling resolution (0.01 s). Parallel work therefore targets
`nbody_forces` only.

## Kernel change: branch-free split loop

Before: one loop over j = 0 .. N-1 with `if (j == i) continue;`.
After: two loops, j in [0, i) and j in (i, N), without a branch. The summation order is the
same, so the outputs are bit-identical (`cmp` of the outputs on the 5000-body input, and all
expected files in `make test`).

| Version | `nbody_forces` (gprof, -pg -fno-inline) | step loop, `NBODY_TIMING=1`, -O3 (3 runs) |
| --- | --- | --- |
| Before (`if (j == i) continue;`) | 7.46 s, 149.2 ms/call | 7.41 s, 7.41 s, 7.41 s |
| After (split loops) | 4.84 s, 96.8 ms/call | 4.83 s, 4.83 s, 4.84 s |

Speedup of the kernel: about 1.54x.

## Scaling check

`NBODY_TIMING=1 ./nbody_seq` on 20 steps: N = 1000 takes 0.0775 s and N = 2000 takes
0.3114 s, a ratio of 4.02 when N doubles, as expected for O(N^2).

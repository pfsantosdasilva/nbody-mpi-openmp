# N-body simulation

A 2D gravitational N-body program in C. It reads a set of bodies (mass, position,
velocity) and the run parameters (number of steps and time step) from a text file,
validates the input strictly, advances the system N_STEPS time steps and writes the
final state to standard output in the same format, with every number printed using
`%.17g` so that outputs can be compared exactly with `diff` and fed back as input.

Authors: Paulo Felipe Santos da Silva and Vinícius de Souza Oliveira. Licensed under MIT.

## Build, run, test

```
make            # builds ./nbody_seq and ./nbody_hybrid (objects in build/)
make test       # runs tests/run_tests.sh and tests/run_hybrid_tests.sh
make asan       # runs the hybrid tests on a sanitizer build (nbody_hybrid_asan)
make clean      # removes build outputs
./nbody_seq tests/inputs/few_bodies.txt
BIN=./nbody_seq tests/run_tests.sh
```

Requires gcc, make and, for the hybrid program, Open MPI (`mpicc`, `mpirun`) with OpenMP support. The code is compiled with `-std=c17 -O3 -Wall -Wextra -Wpedantic -Werror`.

## Hybrid program (MPI + OpenMP)

```
make
OMP_NUM_THREADS=2 mpirun -np 4 ./nbody_hybrid tests/inputs/random_100.txt
```

`nbody_hybrid` takes the same input and writes the same output as `nbody_seq`. The bodies are
split into P contiguous blocks (one per MPI process, sizes differing by at most one; P larger
than N is allowed), each process shares its block among `OMP_NUM_THREADS` OpenMP threads, and
every step the positions are exchanged with an in-place `MPI_Allgatherv`. The force sum for
a body is computed by the same function as in the sequential program, so the output is
bit-identical to `nbody_seq` for any number of processes and threads.

- Start more processes than cores with `mpirun --oversubscribe`, and then set
  `OMP_WAIT_POLICY=passive`: otherwise idle OpenMP threads busy-wait and the run is about
  100 times slower. For measurements keep P x OMP_NUM_THREADS at or below the number of
  physical cores.
- Open MPI binds each process to one core by default when P <= 2, which puts all OpenMP threads
  of a process on that core. When OMP_NUM_THREADS > 1 start the job with
  `mpirun --map-by slot:PE=T` (T cores per process) or `--bind-to none`.
- Exit status: 0 success, 1 input error (the message is printed once, by rank 0, and every
  rank exits), 2 wrong number of arguments.
- With `NBODY_TIMING=1`, rank 0 writes one line to stderr (stdout is unchanged):
  `nbody_hybrid timing: p=P t=T n=N steps=S loop_s=L comp_s=C comm_s=M`. L is the step-loop
  time (maximum over the processes), C the time in the force and update phase and M the time in
  `MPI_Allgatherv`, including waiting for slower processes (both means over the processes).

## Viewer

```
python3 viewer/nbody_view.py                                  # tests/inputs/random_100.txt
python3 viewer/nbody_view.py --steps 50 input.txt             # any input file
python3 viewer/nbody_view.py --hybrid 2 1 --merge --steps 50 input.txt
```

A tkinter + matplotlib window (needs `python3-tk`, matplotlib and numpy) that only draws: every
frame runs `nbody_seq` (or, with `--hybrid P T`, `mpirun -np P nbody_hybrid` with T threads) for
K steps on the current state, so what it shows is exactly what the programs compute. Controls:
open an input, random cluster (N, seed), play / pause / step / reset, steps per frame, trails,
fixed axes, and "merge on collision" with its radius factor (`--merge [FACTOR]` starts with it
on). The status line shows the simulated time, N and the energy drift (up to 400 bodies), or
the number of merges. `--check FRAMES` runs without a window and verifies that the chained
frames equal one long run.

## Optional merging on collision

```
NBODY_MERGE=1 ./nbody_seq input.txt                          # real rock radius
NBODY_MERGE=1 NBODY_RADIUS_X=0.05 OMP_NUM_THREADS=2 mpirun -np 2 ./nbody_hybrid input.txt
```

Off by default. With `NBODY_MERGE=1` two bodies that touch stick together (perfectly inelastic
collision): they become one body with the sum of the masses, at the centre of mass, with the
centre-of-mass velocity, so mass and momentum are conserved and kinetic energy is lost. Each
body is a sphere of rock density (3000 kg/m^3), radius `NBODY_RADIUS_X` x (3m / 4 pi rho)^(1/3)
(default factor 1), so a merged body has the volume of its parts. At the start of every step
the pairs whose straight path since the previous step came closer than the sum of their radii
are merged, groups (A touching B touching C) at once, into the lowest index; N decreases and
the output has the final N. The hybrid program checks its own bodies in parallel, exchanges the
pairs and applies the same merges on every process, so its output stays bit-identical to
`nbody_seq`. The test suites check head-on, chain and fast pass-through collisions, mass and
momentum conservation, and the hybrid matrix in merge mode.

In this 2D model the bodies collide far more often than in 3D, so with the real radius a dense
cluster merges almost completely; a factor of about 0.05 shows a large central body forming
with smaller bodies around it. In merge mode a run split in two is not identical to one long
run (the first step of a run only checks the current positions). The benchmarks run with
merging off.

## Communication micro-benchmark

```
make allgather-bench                        # P in 1 2 -> results/allgather.csv
make allgather-bench ALLGATHER_PROCS="1 2 4 6"   # only up to the physical cores
```

`tools/allgather_bench.c` times one step's exchange (two in-place `MPI_Allgatherv` of N doubles,
16 N bytes, with the same block distribution as `nbody_hybrid`) for N = 256 to 262144 and writes
the CSV columns `p,n,bytes,reps,step_s` (time per step, maximum over the processes), from which
a latency + bandwidth model `t = a + b * bytes` can be fitted.
- `make test` also runs `tests/run_hybrid_tests.sh`: every valid test input for P in
  {1,2,3,4,7} and OMP_NUM_THREADS in {1,2,4}, compared byte for byte with `nbody_seq`, plus
  N = 3 on 5 processes and the invalid-input cases (takes about a minute and a half).
- `make asan` builds `nbody_hybrid_asan` with AddressSanitizer and UndefinedBehaviorSanitizer
  and runs the same tests on it; leak detection is off because Open MPI reports leaks of its
  own at exit.

## Benchmark kit

```
sudo sysctl kernel.perf_event_paranoid=1   # once per boot, lets perf read the cache counters
make bench BENCH_NAME=B                    # full run (tens of minutes)
make bench-quick BENCH_NAME=B              # a few minutes, checks the kit
```

Step-by-step guide (in Portuguese) for running it on another machine and sending the results
back: [docs/LEIA-ME-benchmark.md](docs/LEIA-ME-benchmark.md).

`tools/run_bench.sh` builds and tests the programs, runs the `MPI_Allgatherv` micro-benchmark for
P = 1 .. physical cores and then `tools/run_bench.py`, which:

- generates the inputs with `tools/generate_inputs.py` (scenarios l1, l2, l3, ram sized to the
  detected caches) plus a size sweep N = 256 .. 65536, all with the same work
  (N_STEPS = max(1, round(W / N^2)), `--work W`, default 1e9 interactions);
- runs `nbody_seq` and every pure OpenMP, pure MPI and hybrid configuration with
  P x T <= physical cores (`--smt` adds logical-CPU configurations, flagged in the CSV), with
  `mpirun --map-by slot:PE=T --bind-to core`, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`;
- checks every output by SHA-256 against `nbody_seq`;
- wraps every run in `perf stat` (cycles, instructions, cache, L1d and LLC loads and misses)
  when perf can count, and otherwise prints the `sysctl` command above and leaves those columns
  empty;
- writes `results/<name>/bench_raw.csv`, `bench_summary.csv` (median / min / max over `--reps`,
  compute and communication time, speedup, efficiency, ns per interaction, IPC, miss rates) and
  `machine.txt` (CPU, caches, compiler, MPI, kernel, perf status).

The results without the inputs are packed into `results_<name>.tar.gz`. `make plots
BENCH_NAME=B` draws the charts of `results/B/` (speedup, efficiency, MPI vs OpenMP vs hybrid,
communication share, cache effects with the L1d / L2 / L3 limits, perf miss rates and IPC,
`MPI_Allgatherv` latency and bandwidth fit) in English and Portuguese with `tools/plot.py`.
`--hostfile FILE` runs across several machines; `tools/run_bench.py --help` lists all options.

## Report and slides

```
make report        # report/Simulação-Paralela-de-N-Corpos-com-MPI-e-OpenMP.pdf (Portuguese)
make slides        # slides/Apresentação-N-Corpos-MPI-OpenMP.pdf (Beamer, Portuguese)
make view          # live demonstration: cold collapse computed by nbody_hybrid, with merging
```

Both documents take every benchmark number and chart from `results/<X>/` through
`tools/report_data.py` (environments listed in `report/environments.txt`); an environment
without results appears as a marked placeholder. When the results of another environment
arrive as `results_B.tar.gz`, extract it in the project root (`tar -xzf results_B.tar.gz`
creates `results/B/`) and run `make report slides` again. Needs pdflatex with Beamer and TikZ.

## Input format

Whitespace-separated tokens (spaces, tabs and newlines are interchangeable):

```
N N_STEPS dt
mass x y vx vy        (N lines)
```

- `N`: integer, 1 <= N <= 100000000.
- `N_STEPS`: integer >= 0.
- `dt`: finite number > 0.
- Per body: `mass` finite and > 0; `x y vx vy` finite.

## Output format

Same as the input: the header `N N_STEPS dt` followed by N lines `mass x y vx vy`, every
floating-point value printed with `%.17g` (exact round trip).

## Simulation

SI units. The acceleration of body i is the sum over all other bodies j, always taken in the
order j = 0 .. N-1:

```
d = r_j - r_i,  r2 = |d|^2 + EPS2,  a_i += G m_j d / (r2 sqrt(r2))
```

- `G = 6.67430e-11` and the Plummer softening `EPS2 = 1e12` m^2, a softening length of
  1000 km (`NBODY_G`, `NBODY_EPS2` in `src/nbody.h`). The reference systems are clusters of
  bodies with random masses (1e20 to 5e21 kg, `tools/gen_input.py`) about 1e8 m across; the
  softening, about 1 % of that size, keeps the force finite in close encounters so that energy
  is conserved.
- Each step first computes the accelerations of all bodies from the positions at the start of
  the step, then updates every body with semi-implicit Euler: `v += a dt`, then `x += v dt`
  (using the new velocity).
- The output header keeps the `N_STEPS` and `dt` that were read, so an output file can be used
  as the input of a continued run (set `N_STEPS` to the number of further steps).
- Determinism: the sum for one body does not depend on any other body and always uses the same
  order, so the result is bit-identical for a given input and can be compared with `diff`.

## Physics checks

```
tools/energy.py state.txt
tools/energy.py --compare initial.txt final.txt [--energy-tol 1e-2] [--momentum-tol 1e-12]
```

The first form prints kinetic, potential (pairwise, same `G` and softening as the C code) and
total energy and the total momentum. The second prints the relative energy drift and the
momentum change relative to `sum(m |v|)` of the initial state, and exits with status 1 if
either is above its tolerance. It uses only the Python standard library and is O(N^2), meant
for a few hundred bodies. `make test` runs it on a two-body circular orbit and on a random
cluster of 100 identical bodies.

## Validation and exit status

The program rejects, with one message on stderr and exit status 1: a missing or unreadable
file, missing tokens or a truncated file, non-numeric tokens, fractional or exponent notation
in the integer fields, NaN, inf and values too large for a double, N outside its bounds, negative
N_STEPS, `dt <= 0`, `mass <= 0`, and any extra data after the N bodies. A wrong number of
arguments prints a usage message and exits with status 2. Values too small for a
double are accepted as subnormal numbers or zero, so any output can be read back as input.

## Development

Written with Claude (Anthropic) as a coding assistant; design, review and results are
the authors' own.

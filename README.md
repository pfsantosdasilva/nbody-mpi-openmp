# N-body simulation

A 2D gravitational N-body program in C. It reads a set of bodies (mass, position,
velocity) and the run parameters (number of steps and time step) from a text file,
validates the input strictly and writes the state to standard output in the same
format, with every number printed using `%.17g` so that outputs can be compared
exactly with `diff` and fed back as input.

Authors: Paulo Felipe Santos da Silva and Vinícius de Souza Oliveira. Licensed under MIT.

## Build, run, test

```
make            # builds ./nbody_seq (objects in build/)
make test       # runs tests/run_tests.sh against ./nbody_seq
make clean      # removes build outputs
./nbody_seq tests/inputs/few_bodies.txt
BIN=./nbody_seq tests/run_tests.sh
```

Requires gcc and make. The code is compiled with `-std=c17 -O3 -Wall -Wextra -Wpedantic -Werror`.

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

## Validation and exit status

The program rejects, with one message on stderr and exit status 1: a missing or unreadable
file, missing tokens or a truncated file, non-numeric tokens, fractional or exponent notation
in the integer fields, NaN, inf and values too large for a double, N outside its bounds, negative
N_STEPS, `dt <= 0`, `mass <= 0`, and any extra data after the N bodies. A wrong number of
arguments prints a usage message and exits with status 2. Values too small for a
double are accepted as subnormal numbers or zero, so any output can be read back as input.

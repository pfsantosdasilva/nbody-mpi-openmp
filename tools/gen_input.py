#!/usr/bin/env python3
"""gen_input.py - Reproducible input generator for the N-body programs.

Usage: gen_input.py N N_STEPS dt seed [-o FILE]
Writes an input file (format in src/nbody.h) to FILE, or to stdout without -o.
The system is a cluster of N bodies: each mass is uniform in
[MASS_MIN, MASS_MAX] (1e20 to 5e21 kg), positions are uniform in a disk of
radius RADIUS (5e7 m) centred on the origin and each velocity component is
uniform in [-VEL_SCALE, VEL_SCALE] (2e3 m/s). There is no central heavy body.
The softening NBODY_EPS2 = 1e12 m^2 of the C code is matched to this scale.
All values are printed with repr (shortest exact round trip). The output
depends only on the arguments (the random numbers come from
random.Random(seed)), so the same seed gives the same file.
Importable: make_bodies(n, seed) returns a list of (mass, x, y, vx, vy) tuples
and write_input(f, bodies, n_steps, dt) writes them to an open text file.
Exit status: 0 on success, 2 on invalid arguments.
"""
import argparse
import math
import random
import sys

MASS_MIN = 1e20
MASS_MAX = 5e21
RADIUS = 5e7
VEL_SCALE = 2e3


def make_bodies(n, seed):
    rng = random.Random(seed)
    bodies = []
    for _ in range(n):
        mass = rng.uniform(MASS_MIN, MASS_MAX)
        r = RADIUS * math.sqrt(rng.random())
        phi = 2.0 * math.pi * rng.random()
        x = r * math.cos(phi)
        y = r * math.sin(phi)
        vx = rng.uniform(-VEL_SCALE, VEL_SCALE)
        vy = rng.uniform(-VEL_SCALE, VEL_SCALE)
        bodies.append((mass, x, y, vx, vy))
    return bodies


def write_input(f, bodies, n_steps, dt):
    f.write("%d %d %s\n" % (len(bodies), n_steps, repr(float(dt))))
    for body in bodies:
        f.write(" ".join(repr(v) for v in body) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Generate a random N-body input.")
    parser.add_argument("n", type=int, help="number of bodies (>= 1)")
    parser.add_argument("n_steps", type=int, help="number of time steps (>= 0)")
    parser.add_argument("dt", type=float, help="time step in seconds (> 0)")
    parser.add_argument("seed", type=int, help="random seed")
    parser.add_argument("-o", "--output", help="output file (default: stdout)")
    args = parser.parse_args()
    if args.n < 1 or args.n_steps < 0 or not args.dt > 0.0 or not math.isfinite(args.dt):
        parser.error("need N >= 1, N_STEPS >= 0 and finite dt > 0")
    bodies = make_bodies(args.n, args.seed)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            write_input(f, bodies, args.n_steps, args.dt)
    else:
        write_input(sys.stdout, bodies, args.n_steps, args.dt)
        sys.stdout.flush()


if __name__ == "__main__":
    main()

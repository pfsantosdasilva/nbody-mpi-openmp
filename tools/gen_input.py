#!/usr/bin/env python3
"""gen_input.py - Reproducible input generator for the N-body programs.

Usage: gen_input.py N N_STEPS dt seed [--virial Q] [-o FILE]
Writes an input file (format in src/nbody.h) to FILE, or to stdout without -o.
The system is a cluster of N bodies: each mass is uniform in
[MASS_MIN, MASS_MAX] (1e20 to 5e21 kg), positions are uniform in a disk of
radius RADIUS (5e7 m) centred on the origin, and velocity components are
uniform random directions with the centre-of-mass velocity removed, scaled so
that the virial ratio Q = kinetic / |potential| energy equals VIRIAL (default
0.1, a cold cloud that collapses into a bound core and ejects a few bodies;
0.5 is equilibrium, above 1 the cloud disperses). The potential energy is the
uniform-disk value -(8 / (3 pi)) G (M^2 - sum m_i^2) / RADIUS, within a few
percent of the exact sum for any N, so Q holds independently of N.
There is no central heavy body.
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
VIRIAL = 0.1
G = 6.67430e-11


def make_bodies(n, seed, virial=VIRIAL):
    rng = random.Random(seed)
    bodies = []
    for _ in range(n):
        mass = rng.uniform(MASS_MIN, MASS_MAX)
        r = RADIUS * math.sqrt(rng.random())
        phi = 2.0 * math.pi * rng.random()
        x = r * math.cos(phi)
        y = r * math.sin(phi)
        vx = rng.uniform(-1.0, 1.0)
        vy = rng.uniform(-1.0, 1.0)
        bodies.append([mass, x, y, vx, vy])
    total = sum(b[0] for b in bodies)
    cvx = sum(b[0] * b[3] for b in bodies) / total
    cvy = sum(b[0] * b[4] for b in bodies) / total
    kinetic = 0.0
    for b in bodies:
        b[3] -= cvx
        b[4] -= cvy
        kinetic += 0.5 * b[0] * (b[3] * b[3] + b[4] * b[4])
    potential = (8.0 / (3.0 * math.pi)) * G * (total * total - sum(b[0] * b[0] for b in bodies)) / RADIUS
    scale = math.sqrt(virial * potential / kinetic) if kinetic > 0.0 else 0.0
    return [(b[0], b[1], b[2], b[3] * scale, b[4] * scale) for b in bodies]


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
    parser.add_argument("--virial", type=float, default=VIRIAL, help="kinetic / |potential| energy (default 0.1)")
    parser.add_argument("-o", "--output", help="output file (default: stdout)")
    args = parser.parse_args()
    if args.n < 1 or args.n_steps < 0 or not args.dt > 0.0 or not math.isfinite(args.dt):
        parser.error("need N >= 1, N_STEPS >= 0 and finite dt > 0")
    if not args.virial >= 0.0 or not math.isfinite(args.virial):
        parser.error("need a finite virial ratio >= 0")
    bodies = make_bodies(args.n, args.seed, args.virial)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            write_input(f, bodies, args.n_steps, args.dt)
    else:
        write_input(sys.stdout, bodies, args.n_steps, args.dt)
        sys.stdout.flush()


if __name__ == "__main__":
    main()

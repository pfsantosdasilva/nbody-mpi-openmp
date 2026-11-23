#!/usr/bin/env python3
# energy.py - Energy and momentum of an N-body state file (physics check).
#
# Usage: energy.py state.txt
#        energy.py --compare initial.txt final.txt [--energy-tol T] [--momentum-tol T]
# Reads the input/output format of nbody_seq and prints kinetic energy,
# potential energy (pairwise, with the Plummer softening of the C code:
# U = -G m_i m_j / sqrt(r^2 + EPS2)), total energy and total momentum (px, py).
# G and EPS2 must match NBODY_G and NBODY_EPS2 in src/nbody.h. The pairwise
# sum is O(N^2), meant for test sizes of up to a few hundred bodies.
# With --compare it prints the relative energy drift |E1 - E0| / |E0| and the
# momentum change |p1 - p0| divided by the momentum scale sum(m |v|) of the
# initial state, and exits with status 1 if either exceeds its tolerance
# (defaults: energy 1e-2, momentum 1e-12). Exit status 2 on a bad file.
import argparse
import math
import sys

G = 6.67430e-11
EPS2 = 1e12


def read_state(path):
    with open(path) as f:
        tokens = f.read().split()
    n = int(tokens[0])
    values = [float(t) for t in tokens[3:]]
    if len(values) != 5 * n:
        raise ValueError("%s: expected %d values, got %d" % (path, 5 * n, len(values)))
    return [values[5 * i:5 * i + 5] for i in range(n)]


def kinetic(bodies):
    return sum(0.5 * m * (vx * vx + vy * vy) for m, _, _, vx, vy in bodies)


def potential(bodies):
    total = 0.0
    for i in range(len(bodies)):
        mi, xi, yi = bodies[i][:3]
        for j in range(i + 1, len(bodies)):
            mj, xj, yj = bodies[j][:3]
            r2 = (xj - xi) ** 2 + (yj - yi) ** 2 + EPS2
            total -= G * mi * mj / math.sqrt(r2)
    return total


def momentum(bodies):
    return (sum(b[0] * b[3] for b in bodies), sum(b[0] * b[4] for b in bodies))


def momentum_scale(bodies):
    return sum(b[0] * math.hypot(b[3], b[4]) for b in bodies)


def energy(bodies):
    return kinetic(bodies) + potential(bodies)


def report(path):
    bodies = read_state(path)
    k = kinetic(bodies)
    u = potential(bodies)
    px, py = momentum(bodies)
    print("kinetic   %.17g" % k)
    print("potential %.17g" % u)
    print("total     %.17g" % (k + u))
    print("momentum  %.17g %.17g" % (px, py))


def compare(initial, final, energy_tol, momentum_tol):
    a = read_state(initial)
    b = read_state(final)
    e0 = energy(a)
    e1 = energy(b)
    drift = abs(e1 - e0) / abs(e0) if e0 != 0.0 else abs(e1 - e0)
    p0 = momentum(a)
    p1 = momentum(b)
    scale = momentum_scale(a)
    change = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    change = change / scale if scale > 0.0 else change
    print("energy drift    %.3e (tolerance %.1e)" % (drift, energy_tol))
    print("momentum change %.3e (tolerance %.1e)" % (change, momentum_tol))
    return drift <= energy_tol and change <= momentum_tol


def main():
    parser = argparse.ArgumentParser(description="Energy and momentum of N-body state files")
    parser.add_argument("state", nargs="?")
    parser.add_argument("--compare", nargs=2, metavar=("INITIAL", "FINAL"))
    parser.add_argument("--energy-tol", type=float, default=1e-2)
    parser.add_argument("--momentum-tol", type=float, default=1e-12)
    args = parser.parse_args()
    try:
        if args.compare:
            ok = compare(args.compare[0], args.compare[1], args.energy_tol, args.momentum_tol)
            return 0 if ok else 1
        if args.state is None:
            parser.error("a state file or --compare is required")
        report(args.state)
        return 0
    except (OSError, ValueError, IndexError) as e:
        print("energy.py: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

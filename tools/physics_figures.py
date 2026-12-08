#!/usr/bin/env python3
"""physics_figures.py - Charts of the initial conditions for the first part of the slides.

Usage: physics_figures.py [--out DIR] [--seq PATH]
Every trajectory is computed by nbody_seq (default ./nbody_seq, chained runs
of a few hundred steps on the previous output), so the pictures show what the
C program computes; this script only builds inputs and draws. Writes PDF and
PNG (Portuguese labels, decimal comma) to DIR (default report/figures):
  fis_disco     three ways to draw 1000 random positions (uniform in a
                square, r = R u in a disk, r = R sqrt(u) in a disk as in
                tools/gen_input.py) and the share of bodies inside radius r;
  fis_anel      a ring of 200 bodies with random masses, each started with
                the circular speed of the force it feels at t = 0, after
                0, 1/4, 1/2 and 1 orbital period;
  fis_energia   virial ratio Q = K / |W| against N for the first generator
                (velocity components uniform up to 2 km/s): Q = 462 / N, so
                small clouds disperse and large ones collapse;
  fis_colapso   the cloud after 80 000 s for N = 100 and N = 1000, with the
                fixed velocities and with Q = 0.1, and the bound mass share;
  fis_fusao     number of bodies against time with merging on collision
                (NBODY_MERGE=1) for radius factors 1 and 0.05, and the final
                state with factor 0.05.
Needs matplotlib and numpy. Runs in about one minute.
"""
import argparse
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_input import G, MASS_MAX, MASS_MIN, RADIUS, make_bodies

EPS2 = 1e12
OLD_VEL = 2e3
CHUNK = 500

plt.rcParams.update({"font.size": 14, "axes.formatter.use_locale": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def comma(v, digits=1):
    return f"{v:.{digits}f}".replace(".", ",")


def run(seq, bodies, steps, dt, merge_x=None):
    env = dict(os.environ)
    env.pop("NBODY_TIMING", None)
    if merge_x is not None:
        env["NBODY_MERGE"] = "1"
        env["NBODY_RADIUS_X"] = repr(merge_x)
    text = f"{len(bodies)} {steps} {dt!r}\n" + "".join(" ".join(repr(float(v)) for v in b) + "\n" for b in bodies)
    out = subprocess.run([seq, "/dev/stdin"], input=text, capture_output=True, text=True, check=True, env=env).stdout
    tok = out.split()
    n = int(tok[0])
    vals = np.array(tok[3:], dtype=float).reshape(n, 5)
    return [list(r) for r in vals]


def evolve(seq, bodies, total_steps, dt, merge_x=None, record=None):
    done = 0
    history = [(0.0, len(bodies))]
    while done < total_steps:
        k = min(CHUNK, total_steps - done)
        bodies = run(seq, bodies, k, dt, merge_x)
        done += k
        history.append((done * dt, len(bodies)))
        if record is not None and done in record:
            record[done] = [list(b) for b in bodies]
    return bodies, history


def old_bodies(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        m = rng.uniform(MASS_MIN, MASS_MAX)
        r = RADIUS * math.sqrt(rng.random())
        phi = 2.0 * math.pi * rng.random()
        out.append([m, r * math.cos(phi), r * math.sin(phi), rng.uniform(-OLD_VEL, OLD_VEL), rng.uniform(-OLD_VEL, OLD_VEL)])
    return out


def accelerations(a):
    dx = a[None, :, 1] - a[:, None, 1]
    dy = a[None, :, 2] - a[:, None, 2]
    r2 = dx * dx + dy * dy + EPS2
    np.fill_diagonal(r2, np.inf)
    inv = G * a[None, :, 0] / (r2 * np.sqrt(r2))
    return (inv * dx).sum(axis=1), (inv * dy).sum(axis=1)


def energies(bodies):
    a = np.array(bodies)
    m = a[:, 0]
    dx = a[None, :, 1] - a[:, None, 1]
    dy = a[None, :, 2] - a[:, None, 2]
    r = np.sqrt(dx * dx + dy * dy + EPS2)
    np.fill_diagonal(r, np.inf)
    phi = -G * (m[None, :] / r).sum(axis=1)
    mt = m.sum()
    vx = a[:, 3] - (m * a[:, 3]).sum() / mt
    vy = a[:, 4] - (m * a[:, 4]).sum() / mt
    kin = 0.5 * (m * (vx * vx + vy * vy)).sum()
    pot = 0.5 * (m * phi).sum()
    bound = (0.5 * (vx * vx + vy * vy) + phi) < 0
    return kin, pot, m[bound].sum() / mt


def ring_bodies(n, seed):
    rng = random.Random(seed)
    a = np.array([[rng.uniform(MASS_MIN, MASS_MAX), RADIUS * math.cos(2 * math.pi * k / n),
                   RADIUS * math.sin(2 * math.pi * k / n), 0.0, 0.0] for k in range(n)])
    ax, ay = accelerations(a)
    r = np.hypot(a[:, 1], a[:, 2])
    ar = -(ax * a[:, 1] + ay * a[:, 2]) / r
    v = np.sqrt(np.maximum(ar, 0.0) * r)
    a[:, 3] = -v * a[:, 2] / r
    a[:, 4] = v * a[:, 1] / r
    return [list(b) for b in a], float(np.median(2 * math.pi * r / v))


def scatter(ax, bodies, lim, title, size=None):
    a = np.array(bodies)
    s = size if size is not None else 2 + 10 * a[:, 0] / MASS_MAX
    ax.scatter(a[:, 1] / 1e6, a[:, 2] / 1e6, s=s, c="tab:blue", alpha=0.7, linewidths=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12)


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=150)
    plt.close(fig)
    print(f"wrote {out / name}.pdf")


def fig_disco(out):
    rng = random.Random(42)
    n = 1000
    u = [(rng.random(), rng.random()) for _ in range(n)]
    square = np.array([((2 * a - 1) * RADIUS, (2 * b - 1) * RADIUS) for a, b in u])
    naive = np.array([(RADIUS * a * math.cos(2 * math.pi * b), RADIUS * a * math.sin(2 * math.pi * b)) for a, b in u])
    disk = np.array([(RADIUS * math.sqrt(a) * math.cos(2 * math.pi * b), RADIUS * math.sqrt(a) * math.sin(2 * math.pi * b))
                     for a, b in u])
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.2))
    panels = [(square, "quadrado: x, y uniformes"), (naive, "disco: r = R·u"), (disk, "disco: r = R·√u (usado)")]
    for ax, (pts, title) in zip(axes, panels):
        ax.scatter(pts[:, 0] / 1e6, pts[:, 1] / 1e6, s=3, alpha=0.7, linewidths=0)
        ax.add_patch(plt.Circle((0, 0), RADIUS / 1e6, fill=False, ls="--", color="k", lw=1))
        ax.set_xlim(-55, 55)
        ax.set_ylim(-55, 55)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=13)
        ax.tick_params(labelsize=11)
    axes[0].set_ylabel("y (mil km)")
    axes[1].set_xlabel("x (mil km)")
    rr = np.linspace(0, 1, 101)
    ax = axes[3]
    for pts, label, color in ((naive, "r = R·u", "tab:red"), (disk, "r = R·√u", "tab:blue")):
        rad = np.hypot(pts[:, 0], pts[:, 1]) / RADIUS
        ax.plot(rr, [(rad <= v).mean() for v in rr], color=color, lw=2, label=label)
    ax.plot(rr, rr * rr, "k:", lw=1.5, label="área: (r/R)²")
    ax.set_xlabel("r / R")
    ax.set_ylabel("fração dos corpos dentro de r")
    ax.set_title("corpos por raio", fontsize=13)
    ax.legend(fontsize=11)
    save(fig, out, "fis_disco")


def fig_anel(out, seq):
    bodies, period = ring_bodies(200, 1)
    dt = 50.0
    steps = int(round(period / dt / 4 / CHUNK)) * CHUNK
    marks = {steps: None, 2 * steps: None, 4 * steps: None}
    evolve(seq, bodies, 4 * steps, dt, record=marks)
    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.6))
    frames = [(0, bodies)] + [(k, marks[k]) for k in sorted(marks)]
    labels = ["t = 0", "1/4 de período", "1/2 período", "1 período"]
    for ax, (k, b), lab in zip(axes, frames, labels):
        scatter(ax, b, 150, f"{lab} ({comma(k * dt / 3600, 0)} h)")
        ax.tick_params(labelsize=11)
    axes[0].set_ylabel("y (mil km)")
    save(fig, out, "fis_anel")


def fig_energia(out):
    ns = np.unique(np.logspace(1, math.log10(65536), 60).astype(int))
    mean_m = 0.5 * (MASS_MIN + MASS_MAX)
    mean_m2 = (MASS_MAX ** 3 - MASS_MIN ** 3) / (3 * (MASS_MAX - MASS_MIN))
    kin = 0.5 * ns * mean_m * 2 * OLD_VEL ** 2 / 3
    pot = (8 / (3 * math.pi)) * G * (ns * ns * mean_m ** 2 - ns * mean_m2) / RADIUS
    q = kin / pot
    exact_n = [16, 50, 100, 300, 1000, 3000]
    exact_q = []
    for n in exact_n:
        k, w, _ = energies(old_bodies(n, 7))
        exact_q.append(k / abs(w))
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.loglog(ns, q, "-", color="tab:blue", label="velocidades fixas (até 2 km/s): $Q \\approx 462/N$")
    ax.loglog(exact_n, exact_q, "o", color="tab:blue", ms=5, label="soma exata (sorteio)")
    ax.axhline(1.0, color="tab:red", ls="--", lw=1)
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.axhline(0.1, color="tab:green", lw=2, label="escolha final: $Q = 0{,}1$ para todo $N$")
    ax.text(12, 1.12, "Q > 1: a nuvem se dispersa", color="tab:red", fontsize=11)
    ax.text(12, 0.56, "Q = 0,5: equilíbrio (virial)", fontsize=11)
    ax.text(12, 0.112, "Q < 0,5: colapso", color="tab:green", fontsize=11)
    ax.set_xlabel("N (corpos)")
    ax.set_ylabel("Q = K / |W|")
    ax.legend(fontsize=10, loc="lower left")
    save(fig, out, "fis_energia")


def fig_colapso(out, seq):
    dt = 20.0
    steps = 4000
    cases = [("v até 2 km/s", 100, old_bodies(100, 3)), ("v até 2 km/s", 1000, old_bodies(1000, 3)),
             ("v por Q = 0,1", 100, make_bodies(100, 3)), ("v por Q = 0,1", 1000, make_bodies(1000, 3))]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 7.0))
    for ax, (name, n, b0) in zip(axes.flat, cases):
        k0, w0, _ = energies(b0)
        b, _ = evolve(seq, [list(x) for x in b0], steps, dt)
        _, _, frac = energies(b)
        scatter(ax, b, 150, f"{name}, N = {n}: Q = {comma(k0 / abs(w0), 2)}\nligada: {comma(100 * frac, 0)} % da massa",
                size=4 if n > 300 else 8)
        ax.tick_params(labelsize=11)
    fig.suptitle(f"Estado após {comma(steps * dt / 3600, 0)} h (mesma escala, ±150 mil km)", fontsize=12)
    save(fig, out, "fis_colapso")


def fig_fusao(out, seq):
    dt = 20.0
    steps = 4000
    b0 = make_bodies(1000, 42)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 8.4))
    final = None
    for x, color in ((1.0, "tab:red"), (0.05, "tab:blue")):
        b, hist = evolve(seq, [list(v) for v in b0], steps, dt, merge_x=x)
        t = [h[0] / 3600 for h in hist]
        ax1.plot(t, [h[1] for h in hist], "-o", ms=3, color=color, label=f"raio × {comma(x, 2)}: N final = {len(b)}")
        if x == 0.05:
            final = b
    ax1.set_yscale("log")
    ax1.set_xlabel("tempo (h)")
    ax1.set_ylabel("N (corpos)")
    ax1.set_title("Fusão por colisão inelástica, N inicial = 1000", fontsize=12)
    ax1.legend(fontsize=11)
    a = np.array(final)
    sizes = 3 + 400 * (a[:, 0] / a[:, 0].max()) ** (2 / 3)
    scatter(ax2, final, 120, f"raio × 0,05, após {comma(steps * dt / 3600, 0)} h: {len(final)} corpos", size=sizes)
    save(fig, out, "fis_fusao")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="report/figures")
    p.add_argument("--seq", default="./nbody_seq")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seq = str(Path(args.seq).resolve())
    fig_disco(out)
    fig_energia(out)
    fig_anel(out, seq)
    fig_colapso(out, seq)
    fig_fusao(out, seq)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# nbody_view.py - tkinter + matplotlib viewer for the N-body simulation.
#
# Usage (from the project root):
#        python3 viewer/nbody_view.py [--hybrid P T] [--merge [FACTOR]] [--steps K] [input.txt]
#        python3 viewer/nbody_view.py --check FRAMES [input.txt] [--steps K]
# The viewer contains no physics: every frame writes the current state to a
# temporary file with N_STEPS = K (steps per frame), runs ./nbody_seq on it and
# parses the printed state as the new one. Because the program prints %.17g,
# chaining frames gives exactly the state of one long run. ./nbody_seq is
# built with make if it is missing. Controls: open an input file, random disk
# cluster from tools/gen_input.py (random masses; N and seed), Play / Pause, Step, Reset,
# steps per frame, trails, fix axes; the status line shows the step count,
# simulated time, N, dt and the energy drift (computed in Python for display
# only, using tools/energy.py, for systems of up to 400 bodies).
# --hybrid P T computes the frames with mpirun -np P ./nbody_hybrid and
# OMP_NUM_THREADS=T instead of ./nbody_seq (same output, bit-identical).
# Merge on collision (checkbox, off by default; --merge [FACTOR] starts with it
# on): the frames are computed by the C program itself with NBODY_MERGE=1 and
# NBODY_RADIUS_X = "radius x" (default 0.05; real rock radii, 1, merge the
# whole 2D cloud within hours). Bodies that touch merge (masses added,
# momentum conserved, centre of mass; see the README), so the energy drift is
# not shown then. The first step of every frame only checks the current
# positions, so use a few tens of steps per frame or more. All bodies have the
# same density, so a body is drawn with a diameter proportional to m^(1/3) on
# a fixed scale (a body of the mean initial mass is 5 pt), and a merged body is
# always drawn bigger than each of its parts.
# --steps K sets the initial steps per frame (default 10) of the window and of
# --check. --check runs FRAMES frames without a window, prints the step count and the
# energy drift and verifies with cmp that the chained state equals one run of
# FRAMES * K steps.
import argparse
import math
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "nbody_seq")
CMD = [BIN]
RUN_ENV = None
MODE = "nbody_seq"
DEFAULT_INPUT = os.path.join(ROOT, "tests", "inputs", "random_100.txt")
ENERGY_MAX_BODIES = 400
RHO = 3000.0  # must match NBODY_RHO in src/nbody.h
MERGE = {"on": False, "factor": 0.05}
G = 6.67430e-11

sys.path.insert(0, os.path.join(ROOT, "tools"))
import energy
import gen_input


def ensure_binary():
    if not os.path.exists(BIN):
        subprocess.run(["make", "-C", ROOT], check=True, stdout=subprocess.DEVNULL)


def format_state(bodies, n_steps, dt):
    lines = ["%d %d %.17g" % (len(bodies), n_steps, dt)]
    for b in bodies:
        lines.append(" ".join("%.17g" % v for v in b))
    return "\n".join(lines) + "\n"


def parse_state(text):
    tokens = text.split()
    n = int(tokens[0])
    dt = float(tokens[2])
    values = [float(t) for t in tokens[3:]]
    if len(values) != 5 * n:
        raise ValueError("unexpected output size")
    return [values[5 * i:5 * i + 5] for i in range(n)], dt


def run_program(bodies, n_steps, dt, timeout=120, extra_env=None):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(format_state(bodies, n_steps, dt))
        path = f.name
    try:
        env = dict(RUN_ENV or os.environ, **(extra_env or {}))
        result = subprocess.run(CMD + [path], capture_output=True, text=True, timeout=timeout,
                                env=env)
    finally:
        os.unlink(path)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or MODE + " failed")
    return result.stdout


def load_file(path):
    bodies, dt = parse_state(open(path).read())
    return bodies, dt


def random_system(n, seed):
    return [list(b) for b in gen_input.make_bodies(n, seed)], 50.0


def body_radius(m):
    return (3.0 * m / (4.0 * math.pi * RHO)) ** (1.0 / 3.0)


class Simulation:
    def __init__(self, bodies, dt):
        self.initial = [list(b) for b in bodies]
        self.dt = dt
        self.reset()

    def reset(self):
        self.bodies = [list(b) for b in self.initial]
        self.steps = 0
        self.merges = 0
        self.radii = [body_radius(b[0]) for b in self.bodies]
        self.e0 = self.energy()

    def energy(self):
        if len(self.bodies) > ENERGY_MAX_BODIES:
            return None
        return energy.energy(self.bodies)

    def advance(self, k, merge_x=None):
        extra = None if merge_x is None else {"NBODY_MERGE": "1", "NBODY_RADIUS_X": repr(merge_x)}
        n_before = len(self.bodies)
        out = run_program(self.bodies, k, self.dt, extra_env=extra)
        self.bodies, _ = parse_state(out)
        self.steps += k
        if len(self.bodies) != n_before:
            self.merges += n_before - len(self.bodies)
            self.radii = [body_radius(b[0]) for b in self.bodies]
        return n_before - len(self.bodies)

    def drift(self):
        e = self.energy()
        if e is None or not self.e0:
            return None
        return abs(e - self.e0) / abs(self.e0)


def check(frames, path, k):
    ensure_binary()
    bodies, dt = load_file(path)
    sim = Simulation(bodies, dt)
    for _ in range(frames):
        sim.advance(k)
    drift = sim.drift()
    print("frames %d steps per frame %d total steps %d time %.6g s N %d"
          % (frames, k, sim.steps, sim.steps * dt, len(bodies)))
    print("energy drift %s" % ("n/a" if drift is None else "%.3e" % drift))
    one = run_program(bodies, frames * k, dt)
    chained = format_state(sim.bodies, frames * k, dt)
    with tempfile.TemporaryDirectory() as d:
        a = os.path.join(d, "one.txt")
        b = os.path.join(d, "chained.txt")
        with open(a, "w") as f:
            f.write(one)
        with open(b, "w") as f:
            f.write(chained)
        same = subprocess.run(["cmp", a, b]).returncode == 0
    print("chained frames equal one long run: %s" % ("yes" if same else "NO"))
    return 0 if same else 1


def gui(path, steps):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    import numpy as np

    ensure_binary()
    root = tk.Tk()
    root.title("N-body viewer - " + MODE)
    state = {"sim": None, "playing": False, "trail": [], "limits": None}

    fig = Figure(figsize=(7, 7), dpi=100)
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    bar = ttk.Frame(root)
    bar.pack(side=tk.TOP, fill=tk.X)
    status = tk.StringVar()
    ttk.Label(root, textvariable=status).pack(side=tk.BOTTOM, fill=tk.X)

    spf = tk.IntVar(value=max(1, steps))
    n_var = tk.IntVar(value=100)
    seed_var = tk.IntVar(value=1)
    trails = tk.BooleanVar(value=True)
    fixed = tk.BooleanVar(value=False)
    merge_on = tk.BooleanVar(value=MERGE["on"])
    radius_x = tk.DoubleVar(value=MERGE["factor"])

    def draw():
        sim = state["sim"]
        if sim is None:
            return
        arr = np.array(sim.bodies)
        xs, ys, ms = arr[:, 1], arr[:, 2], arr[:, 0]
        sizes = np.maximum(1.5, 5.0 * np.array(sim.radii) / state["r_ref"])
        state["trail"].append((xs.copy(), ys.copy()))
        state["trail"] = state["trail"][-12:]
        if fixed.get() and state["limits"] is None:
            state["limits"] = (ax.get_xlim(), ax.get_ylim())
        ax.clear()
        if trails.get():
            count = len(state["trail"]) - 1
            for i in range(count):
                tx, ty = state["trail"][i]
                ax.scatter(tx, ty, s=2, color="tab:blue", alpha=(i + 1) / (count + 1) * 0.4, linewidths=0)
        big = ms > state["m_max0"] * 1.0000001
        ax.scatter(xs[~big], ys[~big], s=sizes[~big] ** 2, color="tab:blue", linewidths=0)
        if big.any():
            ax.scatter(xs[big], ys[big], s=sizes[big] ** 2, color="tab:orange", alpha=0.85,
                       linewidths=0, zorder=3)
        ax.set_aspect("equal", adjustable="datalim")
        if fixed.get() and state["limits"] is not None:
            ax.set_xlim(*state["limits"][0])
            ax.set_ylim(*state["limits"][1])
        else:
            state["limits"] = None
            ax.autoscale(True)
        ax.grid(True, alpha=0.3)
        canvas.draw_idle()
        drift = sim.drift()
        if sim.merges:
            extra = "merges %d   largest mass %.3g x initial largest" % (
                sim.merges, ms.max() / state["m_max0"])
        else:
            extra = "energy drift %s" % ("n/a" if drift is None else "%.3e" % drift)
        status.set("step %d   time %.4g s (%.1f h)   N %d   dt %.4g s   %s" % (
            sim.steps, sim.steps * sim.dt, sim.steps * sim.dt / 3600, len(sim.bodies), sim.dt,
            extra))

    def load(bodies, dt):
        state["playing"] = False
        play_text.set("Play")
        state["sim"] = Simulation(bodies, dt)
        state["m_max0"] = max(b[0] for b in bodies)
        state["r_ref"] = body_radius(sum(b[0] for b in bodies) / len(bodies))
        state["trail"] = []
        state["limits"] = None
        draw()

    def frame():
        sim = state["sim"]
        try:
            k = max(1, spf.get())
            x = radius_x.get() if merge_on.get() else None
            if x is not None and not x > 0.0:
                raise ValueError("radius x must be > 0")
            if sim.advance(k, x):
                state["trail"] = []
        except (RuntimeError, ValueError, subprocess.TimeoutExpired, tk.TclError) as e:
            state["playing"] = False
            play_text.set("Play")
            messagebox.showerror("Simulation error", str(e))
            return False
        draw()
        return True

    def tick():
        if state["playing"]:
            if frame():
                root.after(10, tick)

    def toggle():
        state["playing"] = not state["playing"]
        play_text.set("Pause" if state["playing"] else "Play")
        if state["playing"]:
            tick()

    def open_file():
        chosen = filedialog.askopenfilename(initialdir=os.path.join(ROOT, "tests", "inputs"),
                                            filetypes=[("Text", "*.txt"), ("All", "*")])
        if chosen:
            try:
                load(*load_file(chosen))
            except (OSError, ValueError, IndexError) as e:
                messagebox.showerror("Cannot open file", str(e))

    def make_random():
        try:
            n = max(2, n_var.get())
            load(*random_system(n, seed_var.get()))
        except tk.TclError as e:
            messagebox.showerror("Invalid value", str(e))

    def reset():
        if state["sim"] is not None:
            state["playing"] = False
            play_text.set("Play")
            state["sim"].reset()
            state["trail"] = []
            draw()

    play_text = tk.StringVar(value="Play")
    ttk.Button(bar, text="Open input", command=open_file).pack(side=tk.LEFT, padx=2)
    ttk.Label(bar, text="N").pack(side=tk.LEFT)
    ttk.Spinbox(bar, from_=2, to=2000, textvariable=n_var, width=6).pack(side=tk.LEFT)
    ttk.Label(bar, text="seed").pack(side=tk.LEFT)
    ttk.Spinbox(bar, from_=0, to=99999, textvariable=seed_var, width=6).pack(side=tk.LEFT)
    ttk.Button(bar, text="Random system", command=make_random).pack(side=tk.LEFT, padx=2)
    ttk.Button(bar, textvariable=play_text, command=toggle).pack(side=tk.LEFT, padx=2)
    ttk.Button(bar, text="Step", command=lambda: state["sim"] and frame()).pack(side=tk.LEFT, padx=2)
    ttk.Button(bar, text="Reset", command=reset).pack(side=tk.LEFT, padx=2)
    ttk.Label(bar, text="steps/frame").pack(side=tk.LEFT)
    ttk.Spinbox(bar, from_=1, to=100000, textvariable=spf, width=7).pack(side=tk.LEFT)
    ttk.Checkbutton(bar, text="trails", variable=trails).pack(side=tk.LEFT)
    ttk.Checkbutton(bar, text="merge on collision", variable=merge_on).pack(side=tk.LEFT)
    ttk.Label(bar, text="radius x").pack(side=tk.LEFT)
    ttk.Spinbox(bar, from_=0.01, to=100, increment=0.01, textvariable=radius_x, width=5).pack(side=tk.LEFT)
    ttk.Checkbutton(bar, text="fix axes", variable=fixed, command=lambda: state.update(limits=None)).pack(side=tk.LEFT)

    try:
        load(*load_file(path if path else DEFAULT_INPUT))
    except (OSError, ValueError, IndexError) as e:
        messagebox.showerror("Cannot open file", str(e))
        load(*random_system(100, 1))
    root.mainloop()
    return 0


def main():
    parser = argparse.ArgumentParser(description="N-body viewer")
    parser.add_argument("input", nargs="?")
    parser.add_argument("--check", type=int, metavar="FRAMES")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--hybrid", nargs=2, type=int, metavar=("P", "T"),
                        help="compute the frames with mpirun -np P ./nbody_hybrid, T threads")
    parser.add_argument("--merge", nargs="?", type=float, const=MERGE["factor"], metavar="FACTOR",
                        help="start with merge on collision, radius x FACTOR (default 0.05)")
    args = parser.parse_args()
    if args.merge is not None:
        MERGE.update(on=True, factor=args.merge)
    if args.hybrid:
        global CMD, RUN_ENV, MODE
        p, t = args.hybrid
        CMD = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(p),
               os.path.join(ROOT, "nbody_hybrid")]
        RUN_ENV = dict(os.environ, OMP_NUM_THREADS=str(t), OMP_WAIT_POLICY="passive")
        MODE = "nbody_hybrid (MPI P=%d, OpenMP T=%d)" % (p, t)
    if args.check is not None:
        return check(args.check, args.input or DEFAULT_INPUT, args.steps)
    return gui(args.input, args.steps)


if __name__ == "__main__":
    sys.exit(main())

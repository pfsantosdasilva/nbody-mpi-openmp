#!/usr/bin/env python3
"""plot.py - Benchmark charts of one environment from the files written by the kit.

Usage: plot.py RESULTS_DIR [--out DIR] [--lang en|pt] [--prefix NAME]
RESULTS_DIR is results/<name>/ (bench_summary.csv, machine.txt, allgather.csv);
the default output directory is RESULTS_DIR/plots/. --lang pt switches every
title, label and legend to Portuguese with a decimal comma; --prefix is put in
front of the file names (for example "A_") so several environments can share a
directory.

Writes PDF (for LaTeX) and PNG versions of:
  speedup     speedup vs cores (P x T) of the size-sweep inputs, best
              configuration per core count (nbody_seq on 1 core), one line
              per N, ideal line;
  efficiency  speedup / cores, same lines;
  modes       speedup of every configuration that uses all physical cores
              (pure OpenMP, pure MPI, hybrid) for each N;
  comm        communication share of the step loop (MPI_Allgatherv, including
              waiting) vs N for every configuration with more than one process;
  cache       ns per interaction vs N for nbody_seq and for the best
              configuration on all cores, with the N at which the 24 N bytes
              read by the force loop (m, x, y) fill L1d, L2 and L3;
  perf        L1d and LLC load miss rates and IPC of nbody_seq vs N with the
              same cache lines (only when the CSV has perf counters);
  allgather   MPI_Allgatherv time per step vs bytes for every P > 1 with the
              least-squares fit t = a + b * bytes (latency a, bandwidth 1 / b),
              weighted by 1 / t^2 so every message size counts by its
              relative error.
The fit is also written to allgather_fit.csv in the output directory.
Only configurations with P x T <= physical cores are drawn (smt = 0). Needs
matplotlib; exit status 1 without it or without bench_summary.csv.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
except ImportError:
    sys.stderr.write("error: matplotlib is required; install it with: pip install --user matplotlib\n")
    sys.exit(1)

CACHE_COLORS = {"L1d": "tab:green", "L2": "tab:purple", "L3": "tab:red"}
MARKERS = "osD^vP*Xh<>p"
BYTES_PER_BODY = 24

TEXT = {
    "en": {
        "cores": "cores used (P x T)", "ideal": "ideal", "best": "best configuration",
        "speedup_y": "speedup = T_seq / T_par", "speedup_t": "Speedup vs cores",
        "eff_y": "efficiency = speedup / cores", "eff_t": "Parallel efficiency vs cores",
        "modes_t": "Configurations on all %d physical cores", "modes_y": "speedup",
        "comm_t": "Communication share of the step loop", "comm_y": "communication / loop time (%)",
        "n": "number of bodies N", "ns_y": "ns per interaction",
        "cache_t": "Cache effects: time per interaction vs N",
        "seq": "sequential", "par": "best on %d cores",
        "fill": "24 N = %s",
        "l1miss": "L1d load miss rate (%)", "llcmiss": "LLC load miss rate (%)", "ipc": "IPC",
        "perf_t": "Hardware counters of nbody_seq (perf stat)",
        "ag_x": "bytes gathered per step (16 N)", "ag_y": "time per step (µs)",
        "ag_t": "MPI_Allgatherv: time vs message size",
        "fit": "P = %d fit: %.1f µs + bytes / %.2f GB/s",
    },
    "pt": {
        "cores": "Núcleos usados (P x T)", "ideal": "Ideal", "best": "melhor configuração",
        "speedup_y": "Speedup = T_seq / T_par", "speedup_t": "Speedup em função dos núcleos",
        "eff_y": "Eficiência = speedup / núcleos", "eff_t": "Eficiência paralela em função dos núcleos",
        "modes_t": "Configurações com os %d núcleos físicos", "modes_y": "Speedup",
        "comm_t": "Fração de comunicação no laço de passos",
        "comm_y": "Comunicação / tempo do laço (%)",
        "n": "Número de corpos N", "ns_y": "ns por interação",
        "cache_t": "Efeitos de cache: tempo por interação em função de N",
        "seq": "Sequencial", "par": "Melhor com %d núcleos",
        "fill": "24 N = %s",
        "l1miss": "Taxa de falhas L1d (%)", "llcmiss": "Taxa de falhas LLC (%)", "ipc": "IPC",
        "perf_t": "Contadores de hardware do nbody_seq (perf stat)",
        "ag_x": "Bytes reunidos por passo (16 N)", "ag_y": "Tempo por passo (µs)",
        "ag_t": "MPI_Allgatherv: tempo em função do tamanho da mensagem",
        "fit": "P = %d ajuste: %.1f µs + bytes / %.2f GB/s",
    },
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_machine(path):
    info = {"cores": 1, "l1d": 0, "l2": 0, "l3": 0}
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    m = re.search(r"physical_cores_used:\s*(\d+)", text)
    if m:
        info["cores"] = int(m.group(1))
    m = re.search(r"L1d (\d+) \(per core\)\s+L2 (\d+) \(per core\)\s+L3 (\d+)", text)
    if m:
        info["l1d"], info["l2"], info["l3"] = (int(v) for v in m.groups())
    return info


def size_label(b):
    return "%d KiB" % (b // 1024) if b < 1 << 20 else "%g MiB" % (b / (1 << 20))


def finish(fig, ax, out, name, lang, legend=True):
    if lang == "pt":
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _: ("%g" % v).replace(".", ","))
        for axis in (ax.yaxis,) if ax.get_xscale() == "log" else (ax.xaxis, ax.yaxis):
            if axis.get_scale() != "log":
                axis.set_major_formatter(fmt)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=150)
    plt.close(fig)


def cache_lines(ax, info, t):
    for key, label in (("l1d", "L1d"), ("l2", "L2"), ("l3", "L3")):
        if info[key]:
            n = info[key] / BYTES_PER_BODY
            ax.axvline(n, color=CACHE_COLORS[label], ls="--", lw=1)
            ax.text(n, 0.98, " %s: %s" % (label, t["fill"] % size_label(info[key])),
                    color=CACHE_COLORS[label], rotation=90, va="top", ha="right",
                    transform=ax.get_xaxis_transform(), fontsize=7)


def best_by_cores(rows):
    best = {}
    for r in rows:
        c = int(r["np"]) * int(r["omp_threads"])
        if c == 1 and r["config"] != "seq":
            continue
        if c not in best or float(r["loop_median_s"]) < float(best[c]["loop_median_s"]):
            best[c] = r
    return dict(sorted(best.items()))


def plot_speedup(sweep, info, out, prefix, lang, t):
    for name, key, ylab, title in (("speedup", "speedup", t["speedup_y"], t["speedup_t"]),
                                   ("efficiency", "efficiency", t["eff_y"], t["eff_t"])):
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        cores = list(range(1, info["cores"] + 1))
        ax.plot(cores, cores if key == "speedup" else [1.0] * len(cores), "k:", label=t["ideal"])
        for k, (n, rows) in enumerate(sorted(sweep.items())):
            best = best_by_cores(rows)
            ax.plot(list(best), [float(r[key]) for r in best.values()], marker=MARKERS[k % len(MARKERS)],
                    label="N = %d" % n)
        ax.set_xticks(cores)
        ax.set_xlabel(t["cores"])
        ax.set_ylabel(ylab)
        ax.set_title(title + " (%s)" % t["best"])
        finish(fig, ax, out, prefix + name, lang)


def plot_modes(sweep, info, out, prefix, lang, t):
    full = sorted({r["config"] for rows in sweep.values() for r in rows
                   if int(r["np"]) * int(r["omp_threads"]) == info["cores"] and r["config"] != "seq"})
    if not full:
        return
    ns = sorted(sweep)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    width = 0.8 / len(full)
    for k, cfg in enumerate(full):
        vals = [next((float(r["speedup"]) for r in sweep[n] if r["config"] == cfg), 0.0) for n in ns]
        ax.bar([i + k * width for i in range(len(ns))], vals, width, label=cfg)
    ax.axhline(info["cores"], color="k", ls=":", lw=1)
    ax.set_xticks([i + width * (len(full) - 1) / 2 for i in range(len(ns))], [str(n) for n in ns],
                  rotation=45)
    ax.set_xlabel(t["n"])
    ax.set_ylabel(t["modes_y"])
    ax.set_title(t["modes_t"] % info["cores"])
    finish(fig, ax, out, prefix + "modes", lang)


def plot_comm(sweep, out, prefix, lang, t):
    cfgs = sorted({r["config"] for rows in sweep.values() for r in rows if int(r["np"]) > 1})
    if not cfgs:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for k, cfg in enumerate(cfgs):
        pts = [(n, 100 * float(r["comm_fraction"])) for n, rows in sorted(sweep.items()) for r in rows
               if r["config"] == cfg and r["comm_fraction"]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=MARKERS[k % len(MARKERS)], label=cfg)
    ax.set_xscale("log", base=2)
    ax.set_xlabel(t["n"])
    ax.set_ylabel(t["comm_y"])
    ax.set_title(t["comm_t"])
    finish(fig, ax, out, prefix + "comm", lang)


def plot_cache(by_n, info, out, prefix, lang, t):
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ns = sorted(by_n)
    seq = [float(next(r for r in by_n[n] if r["config"] == "seq")["ns_per_interaction"]) for n in ns]
    ax.plot(ns, seq, "o-", label=t["seq"])
    full = []
    for n in ns:
        rows = [r for r in by_n[n] if int(r["np"]) * int(r["omp_threads"]) == info["cores"]]
        full.append(min(float(r["ns_per_interaction"]) for r in rows) if rows else float("nan"))
    if info["cores"] > 1:
        ax.plot(ns, full, "s-", label=t["par"] % info["cores"])
    ax.set_xscale("log")
    cache_lines(ax, info, t)
    ax.set_xlabel(t["n"])
    ax.set_ylabel(t["ns_y"])
    ax.set_title(t["cache_t"])
    finish(fig, ax, out, prefix + "cache", lang)


def plot_perf(by_n, info, out, prefix, lang, t):
    rows = [(n, next(r for r in by_n[n] if r["config"] == "seq")) for n in sorted(by_n)]
    rows = [(n, r) for n, r in rows if r["l1d_miss_rate"] and r["ipc"]]
    if not rows:
        return
    fig, axes = plt.subplots(3, 1, figsize=(6.8, 7.6), sharex=True)
    ns = [n for n, _ in rows]
    for ax, key, label, scale in ((axes[0], "l1d_miss_rate", t["l1miss"], 100),
                                  (axes[1], "llc_miss_rate", t["llcmiss"], 100),
                                  (axes[2], "ipc", t["ipc"], 1)):
        ax.plot(ns, [float(r[key]) * scale if r[key] else float("nan") for _, r in rows], "o-")
        ax.set_ylabel(label)
        ax.set_xscale("log")
        cache_lines(ax, info, t)
        ax.grid(True, alpha=0.3, which="both")
    axes[0].set_title(t["perf_t"])
    axes[2].set_xlabel(t["n"])
    finish(fig, axes[2], out, prefix + "perf", lang, legend=False)


def fit_line(points):
    w = [1.0 / (y * y) for _, y in points]
    sw = sum(w)
    sx = sum(wi * x for wi, (x, _) in zip(w, points))
    sy = sum(wi * y for wi, (_, y) in zip(w, points))
    sxx = sum(wi * x * x for wi, (x, _) in zip(w, points))
    sxy = sum(wi * x * y for wi, (x, y) in zip(w, points))
    b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    return (sy - b * sx) / sw, b


def plot_allgather(path, out, prefix, lang, t):
    if not path.exists():
        return
    data = {}
    for r in read_csv(path):
        data.setdefault(int(r["p"]), []).append((int(r["bytes"]), float(r["step_s"])))
    fits = []
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for k, (p, pts) in enumerate(sorted(data.items())):
        if p < 2 or len(pts) < 2:
            continue
        a, b = fit_line(pts)
        fits.append({"p": p, "latency_us": a * 1e6, "bandwidth_gbs": 1.0 / b / 1e9 if b > 0 else 0.0})
        ax.loglog([x for x, _ in pts], [y * 1e6 for _, y in pts], MARKERS[k % len(MARKERS)],
                  label=t["fit"] % (p, a * 1e6, fits[-1]["bandwidth_gbs"]))
        xs = [x for x, _ in pts]
        ax.loglog(xs, [max(1e-3, (a + b * x) * 1e6) for x in xs], "-", color=ax.lines[-1].get_color(),
                  lw=1)
    if not fits:
        plt.close(fig)
        return
    ax.set_xlabel(t["ag_x"])
    ax.set_ylabel(t["ag_y"])
    ax.set_title(t["ag_t"])
    finish(fig, ax, out, prefix + "allgather", lang)
    with (out / f"{prefix}allgather_fit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["p", "latency_us", "bandwidth_gbs"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(fits)


def main():
    parser = argparse.ArgumentParser(description="Charts of one environment's benchmark results.")
    parser.add_argument("results", help="results/<name>/ directory")
    parser.add_argument("--out", help="output directory (default RESULTS/plots/)")
    parser.add_argument("--lang", choices=("en", "pt"), default="en")
    parser.add_argument("--prefix", default="", help="file name prefix, e.g. A_")
    args = parser.parse_args()
    res = Path(args.results)
    summary = res / "bench_summary.csv"
    if not summary.exists():
        sys.stderr.write(f"error: {summary} not found\n")
        return 1
    out = Path(args.out) if args.out else res / "plots"
    out.mkdir(parents=True, exist_ok=True)
    info = read_machine(res / "machine.txt")
    t = TEXT[args.lang]
    rows = [r for r in read_csv(summary) if r["smt"] == "0"]
    by_n, sweep = {}, {}
    for r in rows:
        by_n.setdefault(int(r["n"]), []).append(r)
        if r["input"].startswith("n"):
            sweep.setdefault(int(r["n"]), []).append(r)
    plot_speedup(sweep, info, out, args.prefix, args.lang, t)
    plot_modes(sweep, info, out, args.prefix, args.lang, t)
    plot_comm(sweep, out, args.prefix, args.lang, t)
    plot_cache(by_n, info, out, args.prefix, args.lang, t)
    plot_perf(by_n, info, out, args.prefix, args.lang, t)
    plot_allgather(res / "allgather.csv", out, args.prefix, args.lang, t)
    print(f"charts written to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

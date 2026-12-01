#!/usr/bin/env python3
"""report_data.py - Turns the benchmark results into the LaTeX data of the report.

Usage (from the project root): report_data.py [--report DIR]   (default DIR: report/)

Reads DIR/environments.txt, one environment per line: "LABEL RESULTS_DIR CPU model"
(for example "A results/A Intel Celeron 5205U"; lines starting with # are ignored). For
every environment whose RESULTS_DIR has bench_summary.csv it writes into DIR/generated/
  macros_<L>.tex  \\newcommand{\\env<L><name>}{value} for every number quoted in the text
                  (cores, caches, speedups, communication shares, cache effects, perf rates,
                  Allgatherv fit), numbers with a decimal comma;
  tab_<L>.tex     table of the size sweep and cache scenarios: N, steps, sequential time,
                  ns per interaction, best configuration on all physical cores, its speedup,
                  efficiency and communication share;
  tab_cfg_<L>.tex speedup of every configuration that uses all physical cores, per N;
and draws its Portuguese charts into DIR/figures/ with tools/plot.py (prefix "<L>_").
An environment without results gets \\env<L>presente = 0 and every other macro set to
\\pendenteval, so the report still compiles and shows marked placeholders. It also writes
macros_gprof.tex (share and time of nbody_forces in results/gprof_seq.txt) and
tab_comparacao.tex (one column per environment). Only configurations with P x T <= the
physical cores are used. Exit status 1 if environments.txt is missing.
"""

import argparse
import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BYTES_PER_BODY = 24
NAMES = ["modelo", "nucleos", "logicos", "lum", "ldois", "ltres", "reps", "trabalho", "perf",
         "configs", "nLum", "nLdois", "nLtres", "nMin", "nMax", "nRam", "sPeq", "cfgPeq",
         "sGrande", "cfgGrande", "ePeq", "eGrande", "commPeq", "commGrande", "commCfg",
         "nsSeqMin", "nsSeqMax", "nsRam", "nsParGrande", "lumAntes", "lumDepois", "llcRam",
         "llcGrande", "ipcMed", "ipcRam", "sRamOmp", "sRamMpi", "llcRamOmp", "llcRamMpi",
         "agP", "agLat", "agBanda", "agTempoMax", "agBytesMax", "tSeqMax", "commPassoPeq",
         "agPeq", "passoPeq"]


def num(v, d=2):
    return ("%.*f" % (d, v)).replace(".", ",")


def sci(v):
    exp = len(str(int(v))) - 1
    return "$%s \\times 10^{%d}$" % (num(v / 10 ** exp, 0 if v % 10 ** exp == 0 else 1), exp)


def size_text(b):
    return "%d\\,KiB" % (b // 1024) if b < 1 << 20 else "%s\\,MiB" % num(b / (1 << 20), 0)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def machine_info(path):
    text = path.read_text(encoding="utf-8")
    info = {}
    for key, pat in (("cores", r"physical_cores_used:\s*(\d+)"),
                     ("logical", r"logical_cpus:\s*(\d+)"),
                     ("reps", r"repetitions:\s*(\d+)"),
                     ("work", r"work_interactions:\s*([0-9.e+]+)"),
                     ("perf", r"perf_counters:\s*(\w+)")):
        m = re.search(pat, text)
        info[key] = m.group(1) if m else ""
    m = re.search(r"L1d (\d+) \(per core\)\s+L2 (\d+) \(per core\)\s+L3 (\d+)", text)
    info["l1d"], info["l2"], info["l3"] = (int(v) for v in m.groups()) if m else (0, 0, 0)
    return info


def cores_of(r):
    return int(r["np"]) * int(r["omp_threads"])


def env_data(label, res, model):
    info = machine_info(res / "machine.txt")
    cores = int(info["cores"])
    rows = [r for r in read_csv(res / "bench_summary.csv") if r["smt"] == "0"]
    by_input = {}
    for r in rows:
        by_input.setdefault(r["input"], []).append(r)
    inputs = sorted(by_input, key=lambda k: int(by_input[k][0]["n"]))
    sweep = [k for k in inputs if k.startswith("n")]

    def seq(k):
        return next(r for r in by_input[k] if r["config"] == "seq")

    def best_full(k):
        full = [r for r in by_input[k] if cores_of(r) == cores and r["config"] != "seq"]
        return min(full, key=lambda r: float(r["loop_median_s"])) if full else seq(k)

    def cfg(k, name):
        return next((r for r in by_input[k] if r["config"] == name), None)

    def pct(v):
        return num(100 * float(v), 1) if v not in ("", None) else "--"

    small, large = sweep[0], sweep[-1]
    mpi_full = "mpi_%d" % cores
    d = {
        "modelo": model, "nucleos": str(cores), "logicos": info["logical"],
        "lum": size_text(info["l1d"]), "ldois": size_text(info["l2"]),
        "ltres": size_text(info["l3"]), "reps": info["reps"],
        "trabalho": sci(float(info["work"])),
        "perf": "sim" if info["perf"] == "yes" else "não",
        "configs": ", ".join("\\code{%s}" % c.replace("_", "\\_") for c in
                             sorted({r["config"] for r in rows}, key=lambda c: (c != "seq", c))),
        "nLum": str(info["l1d"] // BYTES_PER_BODY), "nLdois": str(info["l2"] // BYTES_PER_BODY),
        "nLtres": str(info["l3"] // BYTES_PER_BODY),
        "nMin": by_input[small][0]["n"], "nMax": by_input[large][0]["n"],
        "tSeqMax": num(float(seq(large)["loop_median_s"]), 2),
    }
    for key, k in (("Peq", small), ("Grande", large)):
        b = best_full(k)
        d["s" + key] = num(float(b["speedup"]))
        d["e" + key] = num(100 * float(b["efficiency"]), 1)
        d["cfg" + key] = "\\code{%s}" % b["config"].replace("_", "\\_")
        m = cfg(k, mpi_full)
        d["comm" + key] = pct(m["comm_fraction"]) if m else "--"
    d["commCfg"] = "\\code{%s}" % mpi_full.replace("_", "\\_")
    m = cfg(small, mpi_full)
    if m and m["comm_s"]:
        steps = int(m["steps"])
        d["commPassoPeq"] = num(float(m["comm_s"]) / steps * 1e6, 1)
        d["passoPeq"] = num(float(m["loop_median_s"]) / steps * 1e6, 1)
    ns_seq = [float(seq(k)["ns_per_interaction"]) for k in sweep]
    d["nsSeqMin"], d["nsSeqMax"] = num(min(ns_seq)), num(max(ns_seq))
    d["nsParGrande"] = num(float(best_full(large)["ns_per_interaction"]))
    lum_n = info["l1d"] // BYTES_PER_BODY
    before = [k for k in sweep if int(by_input[k][0]["n"]) < lum_n]
    after = [k for k in sweep if lum_n * 2 <= int(by_input[k][0]["n"]) <= info["l3"] // BYTES_PER_BODY]
    d["lumAntes"] = pct(seq(before[-1])["l1d_miss_rate"]) if before else "--"
    d["lumDepois"] = pct(seq(after[0])["l1d_miss_rate"]) if after else "--"
    d["llcGrande"] = pct(seq(large)["llc_miss_rate"])
    ipcs = [float(seq(k)["ipc"]) for k in sweep if seq(k)["ipc"]]
    d["ipcMed"] = num(statistics.median(ipcs)) if ipcs else "--"
    if "ram" in by_input:
        ram = seq("ram")
        d["nRam"] = ram["n"]
        d["nsRam"] = num(float(ram["ns_per_interaction"]))
        d["llcRam"] = pct(ram["llc_miss_rate"])
        d["ipcRam"] = num(float(ram["ipc"])) if ram["ipc"] else "--"
        o, m = cfg("ram", "omp_%d" % cores), cfg("ram", mpi_full)
        d["sRamOmp"] = num(float(o["speedup"])) if o else "--"
        d["sRamMpi"] = num(float(m["speedup"])) if m else "--"
        d["llcRamOmp"] = pct(o["llc_miss_rate"]) if o else "--"
        d["llcRamMpi"] = pct(m["llc_miss_rate"]) if m else "--"
    ag = res / "allgather.csv"
    if ag.exists():
        pts = {}
        for r in read_csv(ag):
            pts.setdefault(int(r["p"]), []).append((int(r["bytes"]), float(r["step_s"])))
        p = max(pts)
        a, b = fit(pts[p])
        d["agP"], d["agLat"] = str(p), num(a * 1e6, 1)
        d["agBanda"] = num(1.0 / b / 1e9, 1) if b > 0 else "--"
        d["agBytesMax"] = size_text(pts[p][-1][0])
        d["agTempoMax"] = num(pts[p][-1][1] * 1e6, 0)
        n_small = int(by_input[small][0]["n"])
        same = [t for x, t in pts.get(cores, []) if x == 16 * n_small]
        d["agPeq"] = num(same[0] * 1e6, 1) if same else "--"
    table = table_rows(inputs, by_input, seq, best_full, cfg, mpi_full, cores)
    cfg_table = config_table(sweep, by_input, cores)
    return d, table, cfg_table


def fit(points):
    w = [1.0 / (y * y) for _, y in points]
    sw = sum(w)
    sx = sum(wi * x for wi, (x, _) in zip(w, points))
    sy = sum(wi * y for wi, (_, y) in zip(w, points))
    sxx = sum(wi * x * x for wi, (x, _) in zip(w, points))
    sxy = sum(wi * x * y for wi, (x, y) in zip(w, points))
    b = (sw * sxy - sx * sy) / (sw * sxx - sx * sx)
    return (sy - b * sx) / sw, b


def table_rows(inputs, by_input, seq, best_full, cfg, mpi_full, cores):
    lines = ["\\begin{tabular}{lrrrrlrrr}", "\\toprule",
             "Entrada & $N$ & Passos & $T_{seq}$ (s) & ns/int. & Melhor ($p=%d$) & "
             "$S_p$ & $E_p$ (\\%%) & Com. (\\%%) \\\\" % cores,
             "\\midrule"]
    for k in inputs:
        s, b, m = seq(k), best_full(k), cfg(k, mpi_full)
        comm = num(100 * float(m["comm_fraction"]), 1) if m and m["comm_fraction"] else "--"
        lines.append("%s & %s & %s & %s & %s & \\code{%s} & %s & %s & %s \\\\" % (
            "\\code{%s}" % k, s["n"], s["steps"], num(float(s["loop_median_s"])),
            num(float(s["ns_per_interaction"])), b["config"].replace("_", "\\_"),
            num(float(b["speedup"])), num(100 * float(b["efficiency"]), 1), comm))
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def config_table(sweep, by_input, cores):
    names = sorted({r["config"] for k in sweep for r in by_input[k]
                    if cores_of(r) == cores and r["config"] != "seq"})
    lines = ["\\begin{tabular}{r%s}" % ("r" * len(names)), "\\toprule",
             "$N$ & " + " & ".join("\\code{%s}" % c.replace("_", "\\_") for c in names) + " \\\\",
             "\\midrule"]
    for k in sweep:
        vals = []
        for c in names:
            r = next((r for r in by_input[k] if r["config"] == c), None)
            vals.append(num(float(r["speedup"])) if r else "--")
        lines.append(by_input[k][0]["n"] + " & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def macro(label, name, value):
    return "\\newcommand{\\env%s%s}{%s}\n" % (label, name, value)


def write_env(gen, label, d, table, cfg_table):
    present = d is not None
    with (gen / f"macros_{label}.tex").open("w", encoding="utf-8") as f:
        f.write("%% generated by tools/report_data.py\n")
        f.write(macro(label, "presente", "1" if present else "0"))
        for name in NAMES:
            f.write(macro(label, name, d.get(name, "--") if present else "\\pendenteval"))
    pend = "\\pendente{Tabela do ambiente %s pendente.}\n" % label
    (gen / f"tab_{label}.tex").write_text(table if present else pend, encoding="utf-8")
    (gen / f"tab_cfg_{label}.tex").write_text(cfg_table if present else pend, encoding="utf-8")


def write_gprof(gen):
    text = (ROOT / "results" / "gprof_seq.txt").read_text(encoding="utf-8")
    m = re.search(r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+\d+\s+[\d.]+\s+[\d.]+\s+nbody_forces", text, re.M)
    share, total = (num(float(m.group(1)), 2), num(float(m.group(2)), 2)) if m else ("--", "--")
    (gen / "macros_gprof.tex").write_text(
        "%% generated by tools/report_data.py\n\\newcommand{\\gprofForcas}{%s}\n"
        "\\newcommand{\\gprofTempo}{%s}\n" % (share, total), encoding="utf-8")


def write_comparison(gen, envs):
    rows = [("CPU", "modelo"), ("Núcleos físicos", "nucleos"), ("L1d / L2 por núcleo", None),
            ("L3", "ltres"), ("ns/interação, sequencial (faixa)", None),
            ("$S_p$ com todos os núcleos, $N$ mínimo", "sPeq"),
            ("$S_p$ com todos os núcleos, $N$ máximo", "sGrande"),
            ("Comunicação MPI puro, $N$ mínimo (\\%)", "commPeq"),
            ("Latência do Allgatherv ($\\mu$s)", "agLat"),
            ("Banda do Allgatherv (GB/s)", "agBanda")]
    labels = [label for label, _, _ in envs]
    lines = ["\\begin{tabular}{l%s}" % ("c" * len(labels)), "\\toprule",
             " & " + " & ".join("Ambiente " + l for l in labels) + " \\\\", "\\midrule"]
    for title, key in rows:
        cells = []
        for label in labels:
            if key is None and title.startswith("L1d"):
                cells.append("\\ev{%s}{lum} / \\ev{%s}{ldois}" % (label, label))
            elif key is None:
                cells.append("\\ev{%s}{nsSeqMin}--\\ev{%s}{nsSeqMax}" % (label, label))
            else:
                cells.append("\\ev{%s}{%s}" % (label, key))
        lines.append(title + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_comparacao.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="LaTeX data of the report from the results.")
    parser.add_argument("--report", default=str(ROOT / "report"))
    args = parser.parse_args()
    rep = Path(args.report)
    env_file = rep / "environments.txt"
    if not env_file.exists():
        sys.stderr.write(f"error: {env_file} not found\n")
        return 1
    gen, figs = rep / "generated", rep / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    envs = []
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            label, path, model = line.split(None, 2)
            envs.append((label, ROOT / path, model.strip()))
    for label, res, model in envs:
        present = (res / "bench_summary.csv").exists() and (res / "machine.txt").exists()
        if present:
            d, table, cfg_table = env_data(label, res, model)
            subprocess.run([sys.executable, str(ROOT / "tools" / "plot.py"), str(res), "--lang", "pt",
                            "--out", str(figs), "--prefix", label + "_"], check=True,
                           stdout=subprocess.DEVNULL)
        else:
            d, table, cfg_table = None, "", ""
        write_env(gen, label, d, table, cfg_table)
        print(f"environment {label}: {'data from ' + str(res) if present else 'pending'}")
    write_gprof(gen)
    write_comparison(gen, envs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

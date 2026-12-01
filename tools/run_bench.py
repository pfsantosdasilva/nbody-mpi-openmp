#!/usr/bin/env python3
"""run_bench.py - Benchmark of nbody_seq and nbody_hybrid with perf counters, CSV output.

Usage (from the project root, after make):
  run_bench.py [--quick] [--reps R] [--work W] [--sizes N ...] [--no-scenarios]
               [--smt] [--hostfile FILE] [--cores C] [--no-perf] [--timeout S] [--out DIR]

Inputs: the cache scenarios l1/l2/l3/ram written by generate_inputs.py
(results/<host>/inputs/manifest.json, generated if missing) plus a size sweep
(--sizes, default 256 .. 65536 in powers of two) so the cache chart has points
on both sides of every L1/L2/L3 boundary. Every input is run with the same
amount of work: N_STEPS = max(1, round(W / N^2)) interactions (--work W).

Configurations (build_configs): seq, pure OpenMP (1 process), pure MPI (1
thread per process) and hybrid P x T, only with P x T <= physical cores (the
--smt flag adds logical-CPU configurations, flagged smt=1 in the CSV). Hybrid
runs use mpirun --map-by slot:PE=T --bind-to core with OMP_PLACES=cores and
OMP_PROC_BIND=close (Open MPI's default binding would put all threads of a
process on one core). --hostfile FILE is passed to mpirun for multi-node runs;
the core count is then the sum of the slots (or --cores).

Every run sets NBODY_TIMING=1; the timing line gives the step-loop, compute and
communication times. The stdout of every run is checked by SHA-256 against the
nbody_seq output for the same input (a mismatch stops the benchmark). If perf
can count (probed once; blocked when kernel.perf_event_paranoid > 2) every run
is wrapped in perf stat with the cache events below; otherwise the counter
columns stay empty and the command to enable perf is printed. perf counts the
whole job, mpirun included.

Output in results/<host>/ (or --out): bench_raw.csv (one line per run),
bench_summary.csv (median / min / max over the repetitions, speedup and
efficiency against the median nbody_seq time of the same input, ns per
interaction, communication fraction, IPC and cache miss rates) and
machine.txt (lscpu, cache sizes, compiler / MPI / kernel versions, perf status).
--quick: 1 repetition, less work, a short sweep and only the l1/l2/l3 scenarios.
Exit status: 0 success, 1 failed run or output mismatch, 2 bad arguments.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_input

ROOT = Path(__file__).resolve().parent.parent
SEQ = str(ROOT / "nbody_seq")
HYBRID = str(ROOT / "nbody_hybrid")

PERF_EVENTS = [
    "cycles",
    "instructions",
    "cache-references",
    "cache-misses",
    "L1-dcache-loads",
    "L1-dcache-load-misses",
    "LLC-loads",
    "LLC-load-misses",
]
PERF_HINT = "sudo sysctl kernel.perf_event_paranoid=1"
TIMING_RE = re.compile(r"(\w+)=([0-9.eE+-]+)")
DEFAULT_SIZES = [256 * 2**k for k in range(9)]
QUICK_SIZES = [256, 1024, 4096, 16384]


def candidate_counts(cores: int) -> list[int]:
    counts = {1, cores}
    v = 2
    while v < cores:
        counts.add(v)
        v *= 2
    counts.update(d for d in range(1, cores + 1) if cores % d == 0)
    return sorted(counts)


def build_configs(phys_cores: int, logical_cpus: int = 0) -> list[dict]:
    configs: list[dict] = [{"label": "seq", "mode": "seq", "np": 1, "omp": 1, "smt": 0}]
    seen = set()

    def add(label: str, p: int, t: int, smt: int) -> None:
        if (p, t) not in seen:
            seen.add((p, t))
            configs.append({"label": label, "mode": "hybrid", "np": p, "omp": t, "smt": smt})

    for limit, smt in ((phys_cores, 0), (logical_cpus, 1)):
        if limit <= 0 or (smt and limit <= phys_cores):
            continue
        counts = candidate_counts(limit)
        suffix = "_smt" if smt else ""
        for t in counts:
            add(f"omp_{t}{suffix}", 1, t, smt)
        for p in counts:
            add(f"mpi_{p}{suffix}", p, 1, smt)
        for p in counts:
            for t in counts:
                if p > 1 and t > 1 and p * t <= limit:
                    add(f"hyb_{p}x{t}{suffix}", p, t, smt)
    return configs


def perf_name(event: str) -> str:
    if "/" in event:
        event = event.split("/")[1]
    return event.split(":")[0]


def parse_perf_output(text: str) -> dict[str, str]:
    metrics = {ev: "" for ev in PERF_EVENTS}
    for line in text.splitlines():
        fields = line.split(",")
        if len(fields) < 3 or line.startswith("#"):
            continue
        name = perf_name(fields[2])
        if name in metrics and re.match(r"^[0-9.]+$", fields[0]):
            metrics[name] = fields[0]
    return metrics


def perf_works() -> bool:
    if shutil.which("perf") is None:
        return False
    with tempfile.NamedTemporaryFile("r", suffix=".perf") as out:
        proc = subprocess.run(
            ["perf", "stat", "-x,", "-o", out.name, "-e", ",".join(PERF_EVENTS), "--", "true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, LC_ALL="C"))
        return proc.returncode == 0 and parse_perf_output(out.read())["cycles"] != ""


def run_once(cmd: list[str], env: dict[str, str], use_perf: bool, timeout: float) -> dict:
    perf_file = tempfile.NamedTemporaryFile("r", suffix=".perf", delete=False)
    perf_file.close()
    full_cmd = cmd
    if use_perf:
        full_cmd = ["perf", "stat", "-x,", "-o", perf_file.name, "-e", ",".join(PERF_EVENTS),
                    "--", *cmd]
    t0 = time.perf_counter()
    proc = subprocess.Popen(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                            start_new_session=True)
    digest = hashlib.sha256()
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        err = err + b"\ntimeout\n"
        proc.returncode = 124
    wall = time.perf_counter() - t0
    digest.update(out)
    timing = {}
    for line in err.decode(errors="replace").splitlines():
        if " timing: " in line:
            timing = dict(TIMING_RE.findall(line))
    perf = {ev: "" for ev in PERF_EVENTS}
    if use_perf:
        perf = parse_perf_output(Path(perf_file.name).read_text())
    os.unlink(perf_file.name)
    return {"rc": proc.returncode, "wall": wall, "sha": digest.hexdigest(), "timing": timing,
            "perf": perf, "stderr": err.decode(errors="replace").strip()[-400:]}


def steps_for(n: int, work: float) -> int:
    return max(1, round(work / (n * n)))


def with_steps(src: Path, dst: Path, steps: int) -> None:
    with src.open() as fin, dst.open("w") as fout:
        n, _, dt = fin.readline().split()
        fout.write(f"{n} {steps} {dt}\n")
        shutil.copyfileobj(fin, fout)


def prepare_inputs(args, out_dir: Path) -> tuple[dict, list[dict]]:
    inputs_dir = out_dir / "inputs"
    manifest_path = inputs_dir / "manifest.json"
    if not manifest_path.exists():
        subprocess.run([sys.executable, str(ROOT / "tools" / "generate_inputs.py"),
                        "--out", str(inputs_dir)], check=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = []
    if not args.no_scenarios:
        names = ["l1", "l2", "l3"] if args.quick else list(manifest["scenarios"])
        for name in names:
            info = manifest["scenarios"][name]
            n = int(info["n"])
            steps = steps_for(n, args.work)
            path = inputs_dir / f"run_{name}.txt"
            with_steps(Path(info["file"]), path, steps)
            runs.append({"input": name, "n": n, "steps": steps, "file": str(path)})
    for n in args.sizes:
        steps = steps_for(n, args.work)
        path = inputs_dir / f"run_n{n}.txt"
        with path.open("w") as f:
            gen_input.write_input(f, gen_input.make_bodies(n, 1000 + n), steps, 10.0)
        runs.append({"input": f"n{n}", "n": n, "steps": steps, "file": str(path)})
    return manifest, runs


def command_for(cfg: dict, path: str, args) -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    env.update(LC_ALL="C", NBODY_TIMING="1", OMP_NUM_THREADS=str(cfg["omp"]), OMP_PLACES="cores",
               OMP_PROC_BIND="close", OMP_WAIT_POLICY="passive")
    if cfg["mode"] == "seq":
        return [SEQ, path], env
    if cfg["smt"]:
        env["OMP_PLACES"] = "threads"
    cmd = ["mpirun", "--map-by", f"slot:PE={cfg['omp']}", "--bind-to",
           "hwthread" if cfg["smt"] else "core"]
    if cfg["smt"]:
        cmd.append("--use-hwthread-cpus")
    if args.hostfile:
        cmd += ["--hostfile", args.hostfile]
    return cmd + ["-np", str(cfg["np"]), HYBRID, path], env


def write_machine(path: Path, manifest: dict, cores: int, use_perf: bool, args) -> None:
    def sh(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        except OSError:
            return "(not available)"

    caches = manifest["caches_bytes"]
    lines = [
        f"date: {time.strftime('%Y-%m-%d %H:%M:%S %z')}",
        f"physical_cores_used: {cores}",
        f"physical_cores: {manifest['physical_cores']}  logical_cpus: {manifest['logical_cpus']}",
        "caches_bytes: L1d {l1d} (per core)  L2 {l2} (per core)  L3 {l3}".format(**caches),
        f"perf_counters: {'yes' if use_perf else 'no (blocked or not installed)'}",
        f"perf_event_paranoid: {sh(['cat', '/proc/sys/kernel/perf_event_paranoid'])}",
        f"arguments: {' '.join(sys.argv[1:])}",
        f"work_interactions: {args.work:g}  repetitions: {args.reps}",
        f"kernel: {sh(['uname', '-srm'])}",
        f"gcc: {sh(['gcc', '--version']).splitlines()[0] if shutil.which('gcc') else '-'}",
        f"mpirun: {sh(['mpirun', '--version']).splitlines()[0] if shutil.which('mpirun') else '-'}",
        "",
        "lscpu:",
        sh(["lscpu"]),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ratio(a: str, b: str) -> str:
    try:
        return f"{float(a) / float(b):.6g}" if float(b) > 0 else ""
    except ValueError:
        return ""


def median_of(rows: list[dict], key: str) -> str:
    vals = [float(r[key]) for r in rows if r[key] != ""]
    return f"{statistics.median(vals):.9g}" if vals else ""


def summarize(raw: list[dict]) -> list[dict]:
    groups: dict = {}
    for r in raw:
        groups.setdefault((r["input"], r["config"]), []).append(r)
    seq_time = {inp: statistics.median(float(r["loop_s"]) for r in rows)
                for (inp, cfg), rows in groups.items() if cfg == "seq"}
    summary = []
    for (inp, cfg), rows in groups.items():
        loops = [float(r["loop_s"]) for r in rows]
        med = statistics.median(loops)
        first = rows[0]
        n, steps = int(first["n"]), int(first["steps"])
        procs = int(first["np"]) * int(first["omp_threads"])
        speedup = seq_time[inp] / med if med > 0 else 0.0
        comp, comm = median_of(rows, "comp_s"), median_of(rows, "comm_s")
        perf = {ev: median_of(rows, ev) for ev in PERF_EVENTS}
        summary.append({
            "input": inp, "n": n, "steps": steps, "working_set_kb": f"{40 * n / 1024:.1f}",
            "config": cfg, "np": first["np"], "omp_threads": first["omp_threads"],
            "smt": first["smt"], "reps": len(rows),
            "loop_median_s": f"{med:.6f}", "loop_min_s": f"{min(loops):.6f}",
            "loop_max_s": f"{max(loops):.6f}", "comp_s": comp, "comm_s": comm,
            "comm_fraction": ratio(comm, f"{med}") if comm else "",
            "ns_per_interaction": f"{med / (n * n * steps) * 1e9:.4f}",
            "speedup": f"{speedup:.4f}", "efficiency": f"{speedup / procs:.4f}",
            "ipc": ratio(perf["instructions"], perf["cycles"]),
            "cache_miss_rate": ratio(perf["cache-misses"], perf["cache-references"]),
            "l1d_miss_rate": ratio(perf["L1-dcache-load-misses"], perf["L1-dcache-loads"]),
            "llc_miss_rate": ratio(perf["LLC-load-misses"], perf["LLC-loads"]),
            **perf,
        })
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def hostfile_slots(path: str) -> int:
    total = 0
    for line in Path(path).read_text().splitlines():
        m = re.search(r"slots\s*=\s*(\d+)", line.split("#")[0])
        total += int(m.group(1)) if m else (1 if line.split("#")[0].strip() else 0)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark nbody_seq and nbody_hybrid.")
    parser.add_argument("--quick", action="store_true", help="short run to check the kit")
    parser.add_argument("--reps", type=int, help="repetitions per configuration (default 3)")
    parser.add_argument("--work", type=float, help="interactions per run (default 1e9)")
    parser.add_argument("--sizes", type=int, nargs="*", help="N values of the size sweep")
    parser.add_argument("--no-scenarios", action="store_true", help="skip l1/l2/l3/ram")
    parser.add_argument("--smt", action="store_true", help="also use logical CPUs (flagged)")
    parser.add_argument("--hostfile", help="mpirun hostfile for multi-node runs")
    parser.add_argument("--cores", type=int, help="physical cores to use (default: detected)")
    parser.add_argument("--no-perf", action="store_true", help="do not use perf stat")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per run")
    parser.add_argument("--out", help="output directory (default results/<host>/)")
    args = parser.parse_args()
    if args.reps is None:
        args.reps = int(os.environ.get("BENCH_REPEATS", "1" if args.quick else "3"))
    if args.work is None:
        args.work = 2e8 if args.quick else 1e9
    if args.sizes is None:
        args.sizes = QUICK_SIZES if args.quick else DEFAULT_SIZES
    if args.reps < 1 or args.work <= 0 or any(n < 1 for n in args.sizes):
        parser.error("--reps, --work and --sizes must be positive")
    for binary in (SEQ, HYBRID):
        if not os.access(binary, os.X_OK):
            print(f"error: {binary} not found, run make first", file=sys.stderr)
            return 1

    out_dir = Path(args.out) if args.out else ROOT / "results" / socket.gethostname()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, runs = prepare_inputs(args, out_dir)
    phys, logical = int(manifest["physical_cores"]), int(manifest["logical_cpus"])
    if args.hostfile:
        phys = args.cores or hostfile_slots(args.hostfile)
        logical = phys
    elif args.cores:
        phys = args.cores
    configs = build_configs(phys, logical if args.smt else 0)

    use_perf = not args.no_perf and os.environ.get("NO_PERF", "0") != "1" and perf_works()
    if not use_perf and not args.no_perf:
        print(f"perf cannot count here: cache columns stay empty. To enable: {PERF_HINT}")
    write_machine(out_dir / "machine.txt", manifest, phys, use_perf, args)
    print(f"physical cores used: {phys} | configurations: "
          f"{', '.join(c['label'] for c in configs)} | perf: {'yes' if use_perf else 'no'}")

    raw = []
    for run in runs:
        reference = None
        for cfg in configs:
            cmd, env = command_for(cfg, run["file"], args)
            for rep in range(1, args.reps + 1):
                res = run_once(cmd, env, use_perf, args.timeout)
                if res["rc"] != 0 or "loop_s" not in res["timing"]:
                    print(f"error: {run['input']} {cfg['label']} rep {rep} failed (rc "
                          f"{res['rc']}): {res['stderr']}", file=sys.stderr)
                    return 1
                if reference is None:
                    reference = res["sha"]
                elif res["sha"] != reference:
                    print(f"error: {run['input']} {cfg['label']} output differs from nbody_seq",
                          file=sys.stderr)
                    return 1
                t = res["timing"]
                raw.append({
                    "input": run["input"], "n": run["n"], "steps": run["steps"],
                    "config": cfg["label"], "mode": cfg["mode"], "np": cfg["np"],
                    "omp_threads": cfg["omp"], "smt": cfg["smt"], "rep": rep,
                    "wall_s": f"{res['wall']:.6f}", "loop_s": t["loop_s"],
                    "comp_s": t.get("comp_s", t["loop_s"] if cfg["mode"] == "seq" else ""),
                    "comm_s": t.get("comm_s", "0" if cfg["mode"] == "seq" else ""),
                    "sha256": res["sha"][:16], **res["perf"],
                })
                print(f"{run['input']:6s} N={run['n']:6d} steps={run['steps']:5d} | "
                      f"{cfg['label']:10s} | rep {rep}/{args.reps} | loop {float(t['loop_s']):.4f} s",
                      flush=True)
        write_csv(out_dir / "bench_raw.csv", raw)

    write_csv(out_dir / "bench_summary.csv", summarize(raw))
    print(f"results in {out_dir}/ (bench_raw.csv, bench_summary.csv, machine.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

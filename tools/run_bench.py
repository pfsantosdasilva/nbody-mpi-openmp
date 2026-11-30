#!/usr/bin/env python3
"""Executa benchmarks de nbody_seq e nbody_hybrid com perf stat e salva em CSV."""

import csv
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


PERF_EVENTS = [
    "task-clock",
    "cycles",
    "instructions",
    "cache-references",
    "cache-misses",
]


def build_configs(phys_cores: int) -> list[dict]:
    configs: list[dict] = [
        {"label": "seq", "mode": "seq", "np": 1, "omp": 1},
    ]

    pows: list[int] = []
    v = 1
    while v <= phys_cores:
        pows.append(v)
        v *= 2
    if phys_cores not in pows:
        pows.append(phys_cores)

    seen = {("seq", 1, 1)}

    # 1) Apenas OpenMP (1 rank MPI)
    for t in pows:
        key = ("hybrid", 1, t)
        if key not in seen:
            seen.add(key)
            configs.append({"label": f"omp_{t}", "mode": "hybrid", "np": 1, "omp": t})

    # 2) Apenas MPI (1 thread OpenMP por rank)
    for p in pows:
        key = ("hybrid", p, 1)
        if key not in seen:
            seen.add(key)
            configs.append({"label": f"mpi_{p}", "mode": "hybrid", "np": p, "omp": 1})

    # 3) Combinacoes hibridas (np * omp <= phys_cores)
    for p in pows:
        for t in pows:
            if p > 1 and t > 1 and (p * t) <= phys_cores:
                key = ("hybrid", p, t)
                if key not in seen:
                    seen.add(key)
                    configs.append({"label": f"hyb_{p}x{t}", "mode": "hybrid", "np": p, "omp": t})

    return configs


def parse_perf_output(stderr_txt: str) -> dict[str, str]:
    metrics: dict[str, str] = {ev: "" for ev in PERF_EVENTS}
    metrics["perf_elapsed_sec"] = ""

    for line in stderr_txt.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # Ex.: "123.45 msec task-clock" ou "1,234,567      cycles"
        m_elapsed = re.search(r"([0-9]+(?:[.,][0-9]+)?)\s+seconds time elapsed", s)
        if m_elapsed:
            metrics["perf_elapsed_sec"] = m_elapsed.group(1).replace(",", ".")
            continue

        for ev in PERF_EVENTS:
            if re.search(rf"\b{re.escape(ev)}\b", s):
                m_num = re.match(r"^([0-9]+(?:[.,][0-9]+)?)", s)
                if m_num and m_num.group(1) != "<not":
                    metrics[ev] = m_num.group(1).replace(",", "")
    return metrics


def run_once(cmd: list[str], env: dict[str, str], use_perf: bool) -> tuple[float, int, dict[str, str]]:
    if use_perf:
        full_cmd = ["perf", "stat", "-e", ",".join(PERF_EVENTS), "--", *cmd]
    else:
        full_cmd = cmd

    t0 = time.perf_counter()
    proc = subprocess.run(
        full_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
    )
    wall_sec = time.perf_counter() - t0
    perf_data = parse_perf_output(proc.stderr) if use_perf else {ev: "" for ev in PERF_EVENTS} | {"perf_elapsed_sec": ""}
    return wall_sec, proc.returncode, perf_data


def main() -> None:
    manifest_path = Path("bench/inputs/manifest.json")
    if not manifest_path.exists():
        raise SystemExit("Rode primeiro: python3 bench/generate_inputs.py")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    phys_cores = int(manifest["physical_cores"])
    scenarios = manifest["scenarios"]

    repeats = int(os.environ.get("BENCH_REPEATS", "3"))
    use_perf = shutil.which("perf") is not None and os.environ.get("NO_PERF", "0") != "1"

    configs = build_configs(phys_cores)
    out_csv = Path("bench/results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "scenario",
        "n",
        "n_steps",
        "approx_working_set_kb",
        "config",
        "mode",
        "np",
        "omp_threads",
        "rep",
        "returncode",
        "wall_sec",
        "perf_elapsed_sec",
        *PERF_EVENTS,
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for scen_name, info in scenarios.items():
            inp_file = info["file"]
            for cfg in configs:
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(cfg["omp"])
                env["OMP_PROC_BIND"] = "close"
                env["OMP_PLACES"] = "cores"

                if cfg["mode"] == "seq":
                    cmd = ["./nbody_seq", inp_file]
                else:
                    cmd = ["mpirun", "--oversubscribe", "-np", str(cfg["np"]), "./nbody_hybrid", inp_file]

                for rep in range(1, repeats + 1):
                    wall_sec, rc, perf_m = run_once(cmd, env, use_perf)
                    writer.writerow(
                        {
                            "scenario": scen_name,
                            "n": info["n"],
                            "n_steps": info["n_steps"],
                            "approx_working_set_kb": info["approx_working_set_kb"],
                            "config": cfg["label"],
                            "mode": cfg["mode"],
                            "np": cfg["np"],
                            "omp_threads": cfg["omp"],
                            "rep": rep,
                            "returncode": rc,
                            "wall_sec": f"{wall_sec:.6f}",
                            **perf_m,
                        }
                    )
                    print(
                        f"{scen_name:3s} | {cfg['label']:10s} | rep {rep}/{repeats} | "
                        f"rc={rc} | wall={wall_sec:.4f}s | misses={perf_m.get('cache-misses') or '-'}"
                    )

    print(f"\nResultados salvos em {out_csv}")


if __name__ == "__main__":
    main()

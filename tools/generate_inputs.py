#!/usr/bin/env python3
"""generate_inputs.py - Detects caches and cores on Linux and generates N-body input files.

Usage: generate_inputs.py [--out DIR]
Detects the physical cores and the L1d/L2/L3 cache sizes (sysfs, with lscpu as
fallback) and writes four input files l1.in, l2.in, l3.in and ram.in, whose
working sets (40 bytes per body: m, x, y, vx, vy) are sized to fit in L1d, L2,
L3 and main memory, plus manifest.json describing the machine and the scenarios.
The bodies are produced by gen_input.py (random masses, reproducible per seed).
The default output directory is results/<hostname>/inputs/ relative to the
project root; --out DIR chooses another one.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_input


def parse_size_bytes(text: str) -> int | None:
    if not text:
        return None
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?i?B|[KMG]?)\s*$", text, re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    mult = {
        "": 1,
        "B": 1,
        "K": 1024,
        "KB": 1024,
        "KIB": 1024,
        "M": 1024**2,
        "MB": 1024**2,
        "MIB": 1024**2,
        "G": 1024**3,
        "GB": 1024**3,
        "GIB": 1024**3,
    }
    if unit not in mult:
        return None
    return int(val * mult[unit])


def detect_sysfs_caches() -> dict[str, int]:
    """Returns sizes in bytes for L1d (per core), L2 (per core) and L3 (shared)."""
    caches: dict[str, int] = {}
    base = Path("/sys/devices/system/cpu/cpu0/cache")
    if not base.exists():
        return caches

    l3_per_index: list[int] = []
    for idx_dir in sorted(base.glob("index*")):
        level_p = idx_dir / "level"
        type_p = idx_dir / "type"
        size_p = idx_dir / "size"
        if not (level_p.exists() and size_p.exists()):
            continue
        level = level_p.read_text().strip()
        ctype = type_p.read_text().strip() if type_p.exists() else ""
        sz = parse_size_bytes(size_p.read_text().strip())
        if sz is None or sz <= 0:
            continue

        if level == "1" and "Data" in ctype:
            caches["l1d"] = sz
        elif level == "2":
            caches["l2"] = sz
        elif level == "3":
            l3_per_index.append(sz)

    if l3_per_index:
        # Sum the L3 if there are several caches/CCXs, otherwise take the reported value
        caches["l3"] = sum(l3_per_index)
    return caches


def detect_lscpu() -> tuple[int, int, dict[str, int]]:
    """Returns (physical_cores, logical_cpus, caches_fallback)."""
    phys = 0
    logical = os.cpu_count() or 1
    caches: dict[str, int] = {}

    try:
        out = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True, stderr=subprocess.DEVNULL)
        cores = set()
        cpus = set()
        for line in out.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) >= 2:
                cpus.add(parts[0])
                socket_core = (parts[2] if len(parts) >= 3 else "0", parts[1])
                cores.add(socket_core)
        if cpus:
            logical = len(cpus)
        if cores:
            phys = len(cores)
    except Exception:
        pass

    if phys <= 0:
        phys = logical

    try:
        txt = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        for line in txt.splitlines():
            if ":" not in line:
                continue
            k, v = [x.strip() for x in line.split(":", 1)]
            kl = k.lower()
            sz = parse_size_bytes(v)
            if sz:
                if "l1d" in kl and "l1d" not in caches:
                    caches["l1d"] = sz
                elif "l2" in kl and "l2" not in caches:
                    caches["l2"] = sz
                elif "l3" in kl and "l3" not in caches:
                    caches["l3"] = sz
    except Exception:
        pass

    return phys, logical, caches


BYTES_PER_BODY = 40


def bodies_for_target_bytes(target_bytes: int, bytes_per_body: int = BYTES_PER_BODY) -> int:
    n = max(4, target_bytes // bytes_per_body)
    # Safe limit for fast generation and within NBODY_MAX_BODIES (100000000)
    return min(n, 200_000)


def write_input_file(path: Path, n: int, n_steps: int, dt: float, seed: int) -> None:
    bodies = gen_input.make_bodies(n, seed)
    with path.open("w", encoding="utf-8") as f:
        gen_input.write_input(f, bodies, n_steps, dt)


def default_out_dir() -> Path:
    root = Path(__file__).resolve().parent.parent
    return root / "results" / socket.gethostname() / "inputs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate cache-targeted N-body inputs and a manifest.")
    parser.add_argument("--out", help="output directory (default: results/<hostname>/inputs/)")
    args = parser.parse_args()
    phys_cores, logical_cpus, fallback_caches = detect_lscpu()
    sys_caches = detect_sysfs_caches()
    caches = {**fallback_caches, **sys_caches}

    l1d = caches.get("l1d", 32 * 1024)
    l2 = caches.get("l2", 512 * 1024)
    l3 = caches.get("l3", 8 * 1024 * 1024)

    out_dir = Path(args.out) if args.out else default_out_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Working set targets:
    # - l1: ~50% of L1d
    # - l2: ~50% of L2 (guaranteed above L1d)
    # - l3: ~50% of L3 (guaranteed above L2)
    # - ram: ~4x the L3 (overflows the caches and goes to DRAM)
    specs = [
        ("l1", int(l1d * 0.5), 300, 10.0, 101),
        ("l2", max(int(l2 * 0.5), int(l1d * 2.0)), 120, 10.0, 202),
        ("l3", max(int(l3 * 0.5), int(l2 * 2.0)), 40, 10.0, 303),
        ("ram", max(int(l3 * 4.0), 32 * 1024 * 1024), 12, 10.0, 404),
    ]

    manifest = {
        "physical_cores": phys_cores,
        "logical_cpus": logical_cpus,
        "caches_bytes": {"l1d": l1d, "l2": l2, "l3": l3},
        "scenarios": {},
    }

    print(f"Physical cores: {phys_cores} | Logical CPUs: {logical_cpus}")
    print(f"Detected caches -> L1d: {l1d} B | L2: {l2} B | L3: {l3} B")

    for name, target_b, steps, dt, seed in specs:
        n = bodies_for_target_bytes(target_b)
        approx_ws_kb = (n * BYTES_PER_BODY) / 1024.0
        inp_path = out_dir / f"{name}.in"
        write_input_file(inp_path, n, steps, dt, seed)
        manifest["scenarios"][name] = {
            "file": str(inp_path),
            "n": n,
            "n_steps": steps,
            "dt": dt,
            "target_working_set_bytes": target_b,
            "approx_working_set_kb": round(approx_ws_kb, 1),
        }
        print(f"  [{name:3s}] N={n:6d} | steps={steps:3d} | ~working_set={approx_ws_kb:8.1f} KB -> {inp_path}")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()

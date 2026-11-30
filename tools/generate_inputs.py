#!/usr/bin/env python3
"""Detecta caches e cores no Linux e gera arquivos de entrada N-body."""

import json
import math
import os
import random
import re
import subprocess
from pathlib import Path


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
    """Retorna tamanhos em bytes para L1d (por core), L2 (por core) e L3 (compartilhada)."""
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
        # Soma L3 se houver multi-cache/CCX, ou pega o valor reportado
        caches["l3"] = sum(l3_per_index)
    return caches


def detect_lscpu() -> tuple[int, int, dict[str, int]]:
    """Retorna (physical_cores, logical_cpus, caches_fallback)."""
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


def bodies_for_target_bytes(target_bytes: int, bytes_per_body: int = 64) -> int:
    n = max(4, target_bytes // bytes_per_body)
    # Limite seguro para geracao rapida e dentro de NBODY_MAX_BODIES (100000000)
    return min(n, 200_000)


def write_input_file(path: Path, n: int, n_steps: int, dt: float, seed: int) -> None:
    rng = random.Random(seed)
    # Sistema em torno de ~1e8 m com softening de 1e12 m^2 (1000 km)
    pos_scale = 5e7
    vel_scale = 2e3
    mass_min = 1e20
    mass_max = 5e21

    with path.open("w", encoding="utf-8") as f:
        f.write(f"{n} {n_steps} {dt:.17g}\n")
        for _ in range(n):
            mass = rng.uniform(mass_min, mass_max)
            x = rng.uniform(-pos_scale, pos_scale)
            y = rng.uniform(-pos_scale, pos_scale)
            vx = rng.uniform(-vel_scale, vel_scale)
            vy = rng.uniform(-vel_scale, vel_scale)
            f.write(f"{mass:.17g} {x:.17g} {y:.17g} {vx:.17g} {vy:.17g}\n")


def main() -> None:
    phys_cores, logical_cpus, fallback_caches = detect_lscpu()
    sys_caches = detect_sysfs_caches()
    caches = {**fallback_caches, **sys_caches}

    l1d = caches.get("l1d", 32 * 1024)
    l2 = caches.get("l2", 512 * 1024)
    l3 = caches.get("l3", 8 * 1024 * 1024)

    out_dir = Path("bench/inputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Alvos de working set:
    # - l1: ~50% da L1d
    # - l2: ~50% da L2 (garantindo acima da L1d)
    # - l3: ~50% da L3 (garantindo acima da L2)
    # - ram: ~4x da L3 (estoura caches e vai para DRAM)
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

    print(f"Cores fisicos: {phys_cores} | CPUs logicas: {logical_cpus}")
    print(f"Caches detectadas -> L1d: {l1d} B | L2: {l2} B | L3: {l3} B")

    for name, target_b, steps, dt, seed in specs:
        n = bodies_for_target_bytes(target_b)
        approx_ws_kb = (n * 64) / 1024.0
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
    print(f"Manifesto salvo em {manifest_path}")


if __name__ == "__main__":
    main()

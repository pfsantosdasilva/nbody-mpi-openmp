#!/usr/bin/env bash
# run_bench.sh - One-command benchmark kit for any machine (environments A, B, C).
#
# Usage (from the project root): [BENCH_NAME=B] tools/run_bench.sh [--quick] [options]
# BENCH_NAME names the environment (default: the host name); the options are
# passed to tools/run_bench.py.
# Builds and tests the programs (make clean all test), runs the MPI_Allgatherv
# micro-benchmark for P = 1 .. physical cores, then tools/run_bench.py with the
# given options. Everything goes to results/<name>/; at the end the results
# without the generated inputs are packed into results_<name>.tar.gz, the file
# to send back. When systemd-run is available the benchmark runs in a scope
# limited to 70% of the RAM, so a runaway job cannot freeze the machine.
# Exit status: non-zero if the build, the tests or a benchmark fails.
set -euo pipefail

cd "$(dirname "$0")/.."
name="${BENCH_NAME:-$(hostname)}"
out="results/$name"
cores="$(lscpu -p=CORE,SOCKET | grep -v '^#' | sort -u | wc -l)"
mem_kb="$(awk '/MemTotal/ {print $2}' /proc/meminfo)"

capped() {
    if systemd-run --user --scope -q true 2>/dev/null; then
        systemd-run --user --scope -q -p MemoryMax="$((mem_kb * 7 / 10))K" "$@"
    else
        "$@"
    fi
}

make clean all test
mkdir -p "$out"
procs="$(seq -s ' ' 1 "$cores")"
capped make allgather-bench ALLGATHER_PROCS="$procs" ALLGATHER_OUT="$out/allgather.csv"
capped python3 tools/run_bench.py --out "$out" "$@"
tar czf "results_$name.tar.gz" --exclude=inputs "$out"
echo "Done. Send back results_$name.tar.gz (contains $out without the inputs)."

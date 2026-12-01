#!/usr/bin/env bash
# run_hybrid_tests.sh - Test runner for the hybrid MPI + OpenMP program.
#
# For every tests/inputs/NAME.txt not starting with "invalid_" it runs the
# program with mpirun --oversubscribe for P in {1,2,3,4,7} processes and
# OMP_NUM_THREADS in {1,2,4} and checks that the output is byte-identical to
# the output of the sequential program. It also runs N = 3 bodies on 5
# processes (more processes than bodies). For every tests/inputs/invalid_*.txt
# and for a missing file it checks that the program exits with status 1, prints
# a message on stderr and does not hang (30 s timeout); a wrong argument count
# must give status 2 with a usage message.
# Prints PASS/FAIL per case and a summary; exits non-zero if any case fails.
# OMP_WAIT_POLICY=passive is set because oversubscribed runs with busy-waiting
# threads are about 100 times slower.
# Every tests/merge/*.txt is also run over the same matrix with NBODY_MERGE=1
# and compared byte for byte with the sequential program in merge mode.
# The program under test is taken from $BIN (default ./nbody_hybrid) and the
# reference from $SEQ (default ./nbody_seq).

BIN="${BIN:-./nbody_hybrid}"
SEQ="${SEQ:-./nbody_seq}"
DIR="$(cd "$(dirname "$0")" && pwd)"
PROCS="1 2 3 4 7"
THREADS="1 2 4"
export OMP_WAIT_POLICY=passive
pass=0
fail=0

report() {
    if [ "$1" -eq 0 ]; then
        echo "PASS $2"
        pass=$((pass + 1))
    else
        echo "FAIL $2 ${3:+($3)}"
        fail=$((fail + 1))
    fi
}

ref="$(mktemp)"
out="$(mktemp)"
trap 'rm -f "$ref" "$out"' EXIT

run_matrix() {
    local name="$1"
    local in="$2"
    local bad=""
    "$SEQ" "$in" >"$ref" 2>/dev/null || bad=" seq failed"
    for p in $PROCS; do
        for t in $THREADS; do
            if ! OMP_NUM_THREADS="$t" timeout -k 5 30 mpirun --oversubscribe -np "$p" "$BIN" "$in" \
                >"$out" 2>/dev/null || ! cmp -s "$out" "$ref"; then
                bad="$bad P=$p,T=$t"
            fi
        done
    done
    report "$([ -z "$bad" ] && echo 0 || echo 1)" "$name" "differs for:$bad"
}

for in in "$DIR"/inputs/*.txt; do
    name="$(basename "$in" .txt)"
    case "$name" in
    invalid_*) continue ;;
    esac
    run_matrix "$name (P x T matrix)" "$in"
done

for in in "$DIR"/merge/*.txt; do
    NBODY_MERGE=1 run_matrix "merge $(basename "$in" .txt) (P x T matrix)" "$in"
done

three="$(mktemp)"
trap 'rm -f "$ref" "$out" "$three"' EXIT
printf '3 20 0.5\n1e24 0 0 0 0\n7.35e22 3.844e8 -1.5 0 1022\n5e22 -1e8 2e8 100 -50\n' >"$three"
"$SEQ" "$three" >"$ref" 2>/dev/null
if OMP_NUM_THREADS=2 timeout -k 5 30 mpirun --oversubscribe -np 5 "$BIN" "$three" >"$out" 2>/dev/null \
    && cmp -s "$out" "$ref"; then
    report 0 "more_processes_than_bodies (N=3, P=5)"
else
    report 1 "more_processes_than_bodies (N=3, P=5)" "output differs or run failed"
fi

expect_error() {
    local name="$1"
    local want="$2"
    shift 2
    local err
    err="$(OMP_NUM_THREADS=2 timeout -k 5 30 mpirun --oversubscribe -np 3 "$@" 2>&1 >/dev/null)"
    local rc=$?
    if [ "$rc" -eq "$want" ] && [ -n "$err" ]; then
        report 0 "$name"
    else
        report 1 "$name" "rc=$rc, stderr='${err}'"
    fi
}

for in in "$DIR"/inputs/invalid_*.txt; do
    expect_error "$(basename "$in" .txt)" 1 "$BIN" "$in"
done
expect_error "missing_file" 1 "$BIN" "$DIR/does_not_exist.txt"
expect_error "no_arguments" 2 "$BIN"
expect_error "too_many_arguments" 2 "$BIN" "$DIR/inputs/single_body.txt" extra

echo "----"
echo "Passed: $pass  Failed: $fail"
[ "$fail" -eq 0 ]

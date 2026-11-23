#!/usr/bin/env bash
# run_tests.sh - Test runner for the N-body programs.
#
# For every tests/inputs/NAME.txt not starting with "invalid_" it runs the
# program and diffs stdout against tests/expected/NAME.txt, then feeds that
# output back as input and checks the second output is byte-identical (round
# trip). For every tests/inputs/invalid_*.txt it checks that the program exits
# with status 1 and prints a message on stderr. It also checks the missing-file
# case (status 1) and wrong argument counts (status 2, usage on stderr).
# Prints PASS/FAIL per case and a summary; exits non-zero if any case fails.
# The program under test is taken from $BIN (default ./nbody_seq).

BIN="${BIN:-./nbody_seq}"
DIR="$(cd "$(dirname "$0")" && pwd)"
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

tmp="$(mktemp)"
tmp2="$(mktemp)"
trap 'rm -f "$tmp" "$tmp2"' EXIT

for in in "$DIR"/inputs/*.txt; do
    name="$(basename "$in" .txt)"
    case "$name" in
    invalid_*) continue ;;
    esac
    "$BIN" "$in" >"$tmp" 2>/dev/null
    rc=$?
    if [ "$rc" -ne 0 ]; then
        report 1 "$name" "exit code $rc"
    elif ! diff "$tmp" "$DIR/expected/$name.txt" >/dev/null; then
        report 1 "$name" "output differs"
    else
        report 0 "$name"
        "$BIN" "$tmp" >"$tmp2" 2>/dev/null
        rc=$?
        if [ "$rc" -eq 0 ] && cmp -s "$tmp" "$tmp2"; then
            report 0 "$name round trip"
        else
            report 1 "$name round trip" "exit code $rc or output differs"
        fi
    fi
done

expect_error() {
    local name="$1"
    local want="$2"
    shift 2
    local err
    err="$("$@" 2>&1 >/dev/null)"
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

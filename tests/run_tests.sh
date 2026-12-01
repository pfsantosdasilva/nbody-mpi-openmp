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
# Round trip: the output with N_STEPS set to 0 is reproduced exactly. Chaining: 40 steps
# followed by 60 steps equals one run of 100 steps.
# Physics checks: a zero-step run reproduces its input exactly, a single body
# moves in a straight line, two mirror-image bodies stay exactly symmetric, and
# tools/energy.py --compare accepts the momentum change and energy drift of a
# two-body orbit and of a random cluster of 100 identical bodies.
# Merging (NBODY_MERGE=1, real radius): a head-on pair, a chain A-B-C touching
# only at neighbours and a pair crossing each other within one step all end as
# one body; for tests/merge/cluster_100.txt N decreases; in every merge case the
# total mass is conserved (relative 1e-14) and so is the momentum
# (tools/energy.py --compare, energy not checked: merging is inelastic). The
# tests/inputs files whose bodies never touch give the same output with merging
# on; an invalid NBODY_RADIUS_X gives status 1.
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
        sed '1s/^\([0-9]*\) [0-9]* /\1 0 /' "$tmp" >"$tmp2"
        if "$BIN" "$tmp2" >"$tmp" 2>/dev/null && cmp -s "$tmp" "$tmp2"; then
            report 0 "$name round trip"
        else
            report 1 "$name round trip" "output differs"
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

check_exact() {
    local name="$1"
    local in="$2"
    local want="$3"
    if "$BIN" "$in" >"$tmp" 2>/dev/null && cmp -s "$tmp" "$want"; then
        report 0 "$name"
    else
        report 1 "$name" "output differs"
    fi
}

zero_input="$(mktemp)"
trap 'rm -f "$tmp" "$tmp2" "$zero_input"' EXIT
printf '3 0 0.25\n1 0.5 -1.5 2 3\n2.5 1000 -7 0 -0.125\n4 0 0 0.001 9\n' >"$zero_input"
if "$BIN" "$zero_input" >"$tmp" 2>/dev/null && cmp -s "$tmp" "$zero_input"; then
    report 0 "zero_steps_output_equals_input"
else
    report 1 "zero_steps_output_equals_input" "output differs"
fi
chain_a="$(mktemp)"
chain_b="$(mktemp)"
trap 'rm -f "$tmp" "$tmp2" "$zero_input" "$chain_a" "$chain_b"' EXIT
sed '1s/^\([0-9]*\) [0-9]* /\1 40 /' "$DIR/inputs/few_bodies.txt" >"$chain_a"
"$BIN" "$chain_a" 2>/dev/null | sed '1s/^\([0-9]*\) [0-9]* /\1 60 /' >"$chain_b"
if "$BIN" "$chain_b" 2>/dev/null | sed '1s/^\([0-9]*\) [0-9]* /\1 100 /' | cmp -s - "$DIR/expected/few_bodies.txt"; then
    report 0 "chained_runs_equal_one_run"
else
    report 1 "chained_runs_equal_one_run" "40 + 60 steps differ from 100 steps"
fi
check_exact "straight_line_exact" "$DIR/inputs/line_motion.txt" "$DIR/expected/line_motion.txt"
if [ "$(cat "$DIR/expected/line_motion.txt")" = "$(printf '1 4 0.5\n3 5 -10 2 -4')" ]; then
    report 0 "straight_line_values"
else
    report 1 "straight_line_values" "expected x=5 y=-10 v unchanged"
fi

"$BIN" "$DIR/inputs/symmetric_pair.txt" >"$tmp" 2>/dev/null
if awk 'NR == 2 { for (k = 1; k <= 5; k++) a[k] = $k }
        NR == 3 { ok = ($1 == a[1]); for (k = 2; k <= 5; k++) ok = ok && ($k + 0 == -a[k]) }
        END { exit !ok }' "$tmp"; then
    report 0 "symmetric_pair_stays_symmetric"
else
    report 1 "symmetric_pair_stays_symmetric" "mirror symmetry broken"
fi

physics_check() {
    local name="$1"
    local energy_tol="$2"
    "$BIN" "$DIR/inputs/$name.txt" >"$tmp" 2>/dev/null
    local out
    out="$(python3 "$DIR/../tools/energy.py" --compare "$DIR/inputs/$name.txt" "$tmp" \
        --energy-tol "$energy_tol" --momentum-tol 1e-12)"
    local rc=$?
    echo "$out" | sed 's/^/    /'
    report "$rc" "physics_$name" "energy or momentum out of tolerance"
}
physics_check orbit_two_body 1e-6
physics_check random_100 1e-2

final_n() {
    head -1 "$1" | cut -d' ' -f1
}

mass_kept() {
    python3 -I -c 'import sys
def mass(p):
    t = open(p).read().split()
    return sum(float(t[3 + 5 * i]) for i in range(int(t[0])))
a, b = mass(sys.argv[1]), mass(sys.argv[2])
sys.exit(0 if abs(a - b) <= 1e-14 * a else 1)' "$1" "$2"
}

for in in "$DIR"/merge/*.txt; do
    name="merge $(basename "$in" .txt)"
    if ! NBODY_MERGE=1 "$BIN" "$in" >"$tmp" 2>/dev/null; then
        report 1 "$name" "run failed"
        continue
    fi
    n0="$(final_n "$in")"
    n1="$(final_n "$tmp")"
    case "$(basename "$in")" in
    cluster_*) [ "$n1" -lt "$n0" ] ;;
    *) [ "$n1" -eq 1 ] ;;
    esac
    report $? "$name (N $n0 -> $n1)"
    mass_kept "$in" "$tmp"
    report $? "$name mass conserved"
    python3 -I "$DIR/../tools/energy.py" --compare "$in" "$tmp" --energy-tol 1e300 >/dev/null
    report $? "$name momentum conserved"
done

for name in line_motion orbit_two_body single_body tiny_values whitespace zero_steps; do
    NBODY_MERGE=1 "$BIN" "$DIR/inputs/$name.txt" 2>/dev/null | cmp -s - "$DIR/expected/$name.txt"
    report $? "merge on, no contact: $name unchanged"
done

err="$(NBODY_MERGE=1 NBODY_RADIUS_X=abc "$BIN" "$DIR/inputs/few_bodies.txt" 2>&1 >/dev/null)"
rc=$?
[ "$rc" -eq 1 ] && [ -n "$err" ]
report $? "invalid NBODY_RADIUS_X" "rc=$rc"

echo "----"
echo "Passed: $pass  Failed: $fail"
[ "$fail" -eq 0 ]

#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Full pytest sweep in memory-reclaiming file batches (closes #58 OOM)
#
# The full repo has 10k+ tests across thousands of modules. Running them in
# a single `pytest --cov` invocation can OOM
# because pytest's plugin caches + numpy fixtures + coverage tracker
# accumulate across the entire run.
#
# This script chunks every pytest-discoverable test module, exiting each
# pytest process between batches so the OS reclaims memory. Coverage
# is appended via `--cov-append` so the final `.coverage` file is
# the union of all batches.
#
# A red batch does not stop the ones behind it: one run shows every red test
# of its shard. The script then names the red batches and exits 1 without a
# report. An interrupt ends it at once.
#
# Usage:
#   bash tools/run_full_cov.sh
#   bash tools/run_full_cov.sh --html       # also write htmlcov/
#   bash tools/run_full_cov.sh --no-cov     # compatibility matrix leg
#   bash tools/run_full_cov.sh --batch-size=384
#   bash tools/run_full_cov.sh --cov-fail-under=100
#   bash tools/run_full_cov.sh --skip-slow  # exclude known-heavy dirs
#   bash tools/run_full_cov.sh --shard=1/4  # every fourth sorted module, then batch
#   bash tools/run_full_cov.sh --shard=1/4 --list-files  # NUL-delimited paths; no tests
#   bash tools/run_full_cov.sh --shard=1/8 --timings=pytest-durations.json
#   bash tools/run_full_cov.sh --no-cov --random-order=7  # mixed inside each batch; 7 repeats it
#   bash tools/run_full_cov.sh --combine-from=DIR --expect-shards=2 --cov-fail-under=100
#
# Hosted shards consume one shared plan. Local runs can discover and divide
# the module list themselves when inspecting or running individual shards.
# Each shard leaves its `.coverage` data for the union and writes no
# report, because a partial union cannot pass the exact gate. The union run
# (--combine-from) runs no tests: it requires exactly the expected number of
# `.coverage.shard-K` files in DIR, combines them, and applies the gate.

set -euo pipefail
export LC_ALL=C

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONPATH="bridge:src"
COV_DATA="$REPO_ROOT/.coverage"
JUNIT_DIR="$REPO_ROOT/test-results"
DEFAULT_BATCH_SIZE=384
DEFAULT_COV_FAIL_UNDER=100

# Known-heavy / opt-out directories. The user can flip --skip-slow to
# bypass them while iterating.
SKIP_SLOW=("tests/test_safety" "tests/test_nas" "tests/test_studio")

# Gate the union: optional external data (native platform legs) joins first.
# With SCN_COVERAGE_EXCEPTION_GATE=1 the 100 % gate is the exception gate: every missing line
# must be in tools/coverage_platform_exceptions.json, unchanged, and backed by its evidence.
#
# The report leaves out the one-file rules of the run's omit list. A rule that starts with
# ${SC_NEUROCORE_SOURCE_ROOT-*} is, with that variable set, the absolute path of the checkout's
# file, so a child that runs inside a copy of the source tree measures the copy's files, and
# relative_files records them under the real files' names. The rules are read from
# pyproject.toml here, in their wildcard form, and not kept in its report table: coverage hands
# the whole configuration to every child in one environment entry, which Windows limits to
# 32,767 characters.
report_omit_rules() {
    python - <<'PY'
import tomllib

with open("pyproject.toml", "rb") as stream:
    rules = tomllib.load(stream).get("tool", {}).get("coverage", {}).get("run", {}).get("omit", [])
prefix = "${SC_NEUROCORE_SOURCE_ROOT-*}/"
print(",".join("*/" + rule[len(prefix) :] for rule in rules if rule.startswith(prefix)))
PY
}

report_union() {
    local omitted
    local -a omit_arguments=()
    omitted=$(report_omit_rules)
    if [[ -n "$omitted" ]]; then
        omit_arguments=(--omit="$omitted")
    fi
    if [[ -n "${SCN_EXTRA_COVERAGE_DIR:-}" ]]; then
        python -m coverage combine --append --keep "$SCN_EXTRA_COVERAGE_DIR"
    fi
    if [[ "${SCN_COVERAGE_EXCEPTION_GATE:-}" == 1 ]]; then
        python -m coverage report "${omit_arguments[@]}" --skip-empty --show-missing --precision=2 --fail-under=0
        python -m coverage json "${omit_arguments[@]}" -o coverage.json --fail-under=0
        python tools/coverage_exception_gate.py --coverage-json coverage.json
    else
        python -m coverage report "${omit_arguments[@]}" --skip-empty --show-missing --precision=2 --fail-under="$cov_fail_under"
    fi
    python -m coverage xml "${omit_arguments[@]}" -o coverage.xml --fail-under=0
    if $write_html; then
        python -m coverage html "${omit_arguments[@]}" -d htmlcov --fail-under=0
    fi
}

skip_slow=false
coverage=true
write_html=false
batch_size="$DEFAULT_BATCH_SIZE"
cov_fail_under="$DEFAULT_COV_FAIL_UNDER"
shard=""
combine_from=""
expect_shards=""
list_files=false
timings=""
shard_plan=""
lane=""
random_order=""
for arg in "$@"; do
    case "$arg" in
        --skip-slow) skip_slow=true ;;
        --html)      write_html=true ;;
        --no-cov)    coverage=false ;;
        --batch-size=*) batch_size="${arg#*=}" ;;
        --cov-fail-under=*) cov_fail_under="${arg#*=}" ;;
        --shard=*)   shard="${arg#*=}" ;;
        --combine-from=*) combine_from="${arg#*=}" ;;
        --expect-shards=*) expect_shards="${arg#*=}" ;;
        --list-files) list_files=true ;;
        --timings=*) timings="${arg#*=}" ;;
        --shard-plan=*) shard_plan="${arg#*=}" ;;
        --lane=*) lane="${arg#*=}" ;;
        --random-order=*) random_order="${arg#*=}" ;;
        *)           echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done

if ! [[ "$batch_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "batch size must be a positive integer: $batch_size" >&2
    exit 2
fi
if ! [[ "$cov_fail_under" =~ ^([0-9]|[1-9][0-9]|100)$ ]]; then
    echo "coverage threshold must be an integer from 0 through 100: $cov_fail_under" >&2
    exit 2
fi
if [[ -n "$random_order" ]] && ! [[ "$random_order" =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "the seed of the random order must be a whole number: $random_order" >&2
    exit 2
fi
shard_index=1
shard_count=1
if [[ -n "$shard" ]]; then
    if ! [[ "$shard" =~ ^([1-9][0-9]*)/([1-9][0-9]*)$ ]] \
        || ((BASH_REMATCH[1] > BASH_REMATCH[2])); then
        echo "shard must be K/N with 1 <= K <= N: $shard" >&2
        exit 2
    fi
    shard_index=${BASH_REMATCH[1]}
    shard_count=${BASH_REMATCH[2]}
fi

# Check supplementary traces before removing a previous aggregate.
if $coverage && ! $list_files && ((shard_count == 1)) && [[ -n "${SCN_EXTRA_COVERAGE_DIR:-}" ]]; then
    python tools/coverage_inputs.py --parallel "$SCN_EXTRA_COVERAGE_DIR/.coverage"
fi

# Union of shard coverage: no tests run here, so a missing shard cannot pass.
if [[ -n "$combine_from" ]]; then
    if [[ -n "$shard" || -n "$shard_plan" || -n "$lane" ]] || ! $coverage || $list_files; then
        echo "--combine-from excludes --shard, --no-cov and --list-files" >&2
        exit 2
    fi
    if ! [[ "$expect_shards" =~ ^[1-9][0-9]*$ ]]; then
        echo "--combine-from needs --expect-shards=N with N >= 1" >&2
        exit 2
    fi
    mapfile -d '' -t shard_files < <(
        find "$combine_from" -maxdepth 1 -type f -name '.coverage.*' -print0 2>/dev/null | sort -z
    )
    if ((${#shard_files[@]} != expect_shards)); then
        echo "expected $expect_shards shard coverage files in $combine_from, found ${#shard_files[@]}" >&2
        exit 1
    fi
    for ((index = 1; index <= expect_shards; index++)); do
        if [[ ! -f "$combine_from/.coverage.shard-$index" ]]; then
            echo "missing coverage shard $index/$expect_shards in $combine_from" >&2
            exit 1
        fi
    done
    # Coverage can warn and skip a damaged input while the rest still reach 100%.
    # Check each shard before discarding the last union. Equal traces are valid.
    python tools/coverage_inputs.py --each "${shard_files[@]}"
    rm -f "$COV_DATA" "$COV_DATA".*
    python -m coverage combine --keep "${shard_files[@]}"
    report_union
    exit 0
elif [[ -n "$expect_shards" ]]; then
    echo "--expect-shards needs --combine-from" >&2
    exit 2
fi

if [[ -n "$shard_plan" || -n "$lane" ]]; then
    if [[ -z "$shard_plan" || -z "$lane" || -z "$shard" || -n "$timings" ]] || $skip_slow; then
        echo "A shard plan needs --lane and --shard and excludes --timings and --skip-slow" >&2
        exit 2
    fi
    selection=$(mktemp)
    trap 'rm -f "$selection"' EXIT
    python -m tools.pytest_shard_plan select --plan="$shard_plan" --lane="$lane" \
        --shard="$shard" > "$selection"
    mapfile -d '' -t test_files < "$selection"
else
    # Match pytest's default Python module patterns across the complete tests tree.
    # NUL delimiters preserve any future whitespace-bearing path without shell splitting.
    mapfile -d '' -t discovered < <(
        find tests -type f \( -name 'test_*.py' -o -name '*_test.py' \) -print0 | sort -z
    )

    test_files=()
    for path in "${discovered[@]}"; do
        # External formal proofs are independent of the Python interpreter. Run
        # them once among the coverage shards, not in every compatibility leg,
        # where concurrent solver copies only duplicate the same evidence.
        if ! $coverage && [[ "$path" == "tests/test_catalogue_formal_smoke.py" ]]; then
            echo "[primary-only] $path" >&2
            continue
        fi
        if $skip_slow; then
            skip=false
            for prefix in "${SKIP_SLOW[@]}"; do
                [[ "$path" == "$prefix/"* ]] && skip=true && break
            done
            $skip && { echo "[skip-slow] $path" >&2; continue; }
        fi
        test_files+=("$path")
    done

    if ((${#test_files[@]} == 0)); then
        echo "no pytest modules discovered" >&2
        exit 2
    fi

    if ((shard_count > ${#test_files[@]})); then
        echo "shard count $shard_count exceeds module count ${#test_files[@]}" >&2
        exit 2
    fi
    selected=()
    if [[ -n "$timings" ]]; then
        selection=$(mktemp)
        trap 'rm -f "$selection"' EXIT
        printf '%s\0' "${test_files[@]}" | python tools/pytest_shards.py select \
            --shard="$shard_index/$shard_count" --timings="$timings" > "$selection"
        mapfile -d '' -t selected < "$selection"
    else
        for ((index = shard_index - 1; index < ${#test_files[@]}; index += shard_count)); do
            selected+=("${test_files[index]}")
        done
    fi
    test_files=("${selected[@]}")
fi
if $list_files; then
    printf '%s\0' "${test_files[@]}"
    exit 0
fi
if $coverage; then
    rm -f "$COV_DATA" "$COV_DATA".*
fi
mkdir -p "$JUNIT_DIR"
if [[ -n "$shard_plan" ]]; then
    : > "$JUNIT_DIR/shard-executed.nul"
fi

ran=0
failed_batches=()
# pytest answers an interrupt with a status like any other, so the next batch would start.
trap 'exit 130' INT
total=${#test_files[@]}
batch_count=$(((total + batch_size - 1) / batch_size))
for ((offset = 0; offset < total; offset += batch_size)); do
    batch=("${test_files[@]:offset:batch_size}")
    batch_number=$((offset / batch_size + 1))
    junit_path=$(printf '%s/test-results-batch-%03d.xml' "$JUNIT_DIR" "$batch_number")
    echo
    echo "=========================================================="
    echo "  batch $batch_number/$batch_count (${#batch[@]} modules)${random_order:+ in the random order $random_order}"
    echo "=========================================================="

    pytest_args=(
        -m pytest "${batch[@]}" -q --tb=short
        --junitxml="$junit_path"
    )
    if [[ -n "$random_order" ]]; then
        pytest_args+=(-p tools.random_test_order --random-order-seed="$random_order")
    fi
    if $coverage; then
        # The canonical 100% threshold applies to the union below. Enforcing
        # it inside each partial batch rejects valid intermediate coverage.
        pytest_args+=(--cov=sc_neurocore --cov-append --cov-report= --cov-fail-under=0)
    fi

    if python "${pytest_args[@]}"; then
        if [[ -n "$shard_plan" ]]; then
            printf '%s\0' "${batch[@]}" >> "$JUNIT_DIR/shard-executed.nul"
        fi
        ran=$((ran + ${#batch[@]}))
    else
        echo "batch $batch_number failed" >&2
        failed_batches+=("$batch_number")
    fi
done
if ((${#failed_batches[@]} > 0)); then
    echo "${#failed_batches[@]} of $batch_count batches failed: ${failed_batches[*]}" >&2
    exit 1
fi

echo
echo "=========================================================="
echo "  FULL-SUITE SUMMARY"
echo "=========================================================="
echo "  Modules run: $ran"
if ((shard_count > 1)); then
    echo "  Batches run: $batch_count (shard $shard_index/$shard_count)"
else
    echo "  Batches run: $batch_count"
fi

if $coverage; then
    if ((shard_count > 1)); then
        echo "  Shard $shard_index/$shard_count: coverage data left in $COV_DATA for the union"
    else
        report_union
    fi
fi

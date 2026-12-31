#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio precision comparison coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-precision-compare"
mkdir -p "$namespace"
export COVERAGE_FILE="$namespace/.coverage"
export COVERAGE_RCFILE=tests/studio_precision_compare.coveragerc
command -v gcc
python -m coverage run -m pytest --no-cov -q \
  --basetemp="$namespace/pytest" --junitxml="$namespace/cases.xml" \
  tests/test_studio_precision_compare.py \
  tests/test_studio_precision_signed_minimum.py \
  tests/test_studio_compiler_sv_emit.py::test_compiled_divisor_refusal_points_to_the_authored_field \
  tests/test_studio_compiler_sv_emit.py::test_precision_reports_the_first_bad_operand_and_keeps_all_reasons \
  tests/test_studio_compiler_sv_emit.py::test_precision_executes_folded_constants_in_a_narrow_word \
  tests/test_studio_compiler_sv_emit.py::test_precision_checks_stored_bases_and_shift_limits \
  tests/test_studio_event_detection.py::test_the_compiler_and_the_comparison_follow_the_rule \
  tests/test_studio_event_detection.py::test_crossings_are_refused_beside_a_reset \
  tests/test_studio_event_detection.py::test_an_unknown_rule_and_an_unreadable_reset_are_named \
  tests/test_hdl_gen/test_hardware_name_refusal.py
python -m coverage json -o "$namespace/coverage.json"
python - "$namespace/coverage.json" "$namespace/.coverage" "$namespace/.coverage-precision-statements" <<'PY'
import json
import sys
from pathlib import Path

from coverage import Coverage, CoverageData

path = "src/sc_neurocore/studio/precision_compare.py"
measured = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if not measured["meta"]["branch_coverage"] or set(measured["files"]) != {path}:
    raise SystemExit("Expected statement and branch coverage of the precision module")
summary = measured["files"][path]["summary"]
if summary["excluded_lines"]:
    raise SystemExit(f"{path}: excluded statements in the precision comparison profile")
counts = (
    ("statements", summary["covered_lines"], summary["num_statements"]),
    ("branch outcomes", summary["covered_branches"], summary["num_branches"]),
)
for label, covered, total in counts:
    print(f"{path}: {covered}/{total} {label}")
    if not total or covered != total:
        raise SystemExit(f"{label} below 100%")

branch_trace = Coverage(data_file=sys.argv[2])
branch_trace.load()
if not branch_trace.get_data().has_arcs():
    raise SystemExit("Missing verified precision branch trace")
_, statements, excluded, missing, _ = branch_trace.analysis2(path)
if not statements or excluded or missing or len(statements) != summary["num_statements"]:
    raise SystemExit("Incomplete precision statements in the package projection")
statement_trace = CoverageData(basename=sys.argv[3])
statement_trace.add_lines({path: statements})
statement_trace.write()
PY
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-precision-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-precision-statements"

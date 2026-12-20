#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Isolated signed dataset checks for installed Studio releases.

set -euo pipefail
if (( $# != 2 )) || [[ $1 != /* || ! -x $1 || ! -f $1 || ! -d $2 ]]; then
    printf 'Usage: %s ABSOLUTE_INSTALLED_PYTHON REPORT_DIR\n' "$0" >&2
    exit 2
fi
interpreter=$1
reports=$(realpath -e -- "$2")
receipt="$reports/codecs-studio-dataset.json"
if [[ -e $receipt || -L $receipt ]]; then
    printf 'Use a fresh dataset report path: %s\n' "$receipt" >&2
    exit 2
fi
if [[ ! -v STUDIO_TEST_APPROVAL && ! -v SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT &&
      ! -v SC_NEUROCORE_STUDIO_DATASET_APPROVALS_SHA256 ]]; then
    printf '%s\n' 'Signed Studio dataset checks unconfigured. No dataset qualification.' >&2
    printf '%s\n' '{"schema":1,"status":"unconfigured","cases":0}' > "$receipt"
    exit 0
fi
: "${STUDIO_TEST_APPROVAL:?Set an absolute path to the project approval JSON}"
: "${SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT:?Missing dataset catalogue}"
: "${SC_NEUROCORE_STUDIO_DATASET_APPROVALS_SHA256:?Missing dataset catalogue digest}"
: "${SC_NEUROCORE_STUDIO_SPIKE_LOG_ROOT:?Missing native catalogue}"
: "${SC_NEUROCORE_STUDIO_SPIKE_LOG_CATALOGUE_SHA256:?Missing native catalogue digest}"
: "${SC_NEUROCORE_STUDIO_SPIKE_LOG_CLOSURE_MAX_BYTES:?Missing native evidence limit}"
if [[ $STUDIO_TEST_APPROVAL != /* || ! -f $STUDIO_TEST_APPROVAL ||
      $SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT != /* || ! -d $SC_NEUROCORE_STUDIO_DATASET_APPROVALS_ROOT ||
      $SC_NEUROCORE_STUDIO_SPIKE_LOG_ROOT != /* || ! -d $SC_NEUROCORE_STUDIO_SPIKE_LOG_ROOT ]]; then
    printf '%s\n' 'Expected absolute paths to an approval file and both catalogue directories.' >&2
    exit 2
fi
checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
suite="$checkout/tests/acceptance/studio_dataset_archive.py"
work=$(mktemp -d "$reports/dataset.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cd -- "$work"
unset PYTEST_ADDOPTS PYTEST_PLUGINS
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$interpreter" -IB -m pytest -c /dev/null --noconftest -p no:cacheprovider \
    -vv --junitxml="$work/results.xml" "$suite"
"$interpreter" -IB - "$work/results.xml" "$suite" "$work/result.json" <<'PY'
"""Publish only a complete, successful signed dataset test run."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

report, suite, output = map(Path, sys.argv[1:])
cases = ElementTree.parse(report).findall(".//testcase")
names = {case.attrib["name"] for case in cases}
if len(cases) != 18 or len(names) != 18 or any(
    case.find(tag) is not None for case in cases for tag in ("error", "failure", "skipped")
):
    raise SystemExit("Expected all 18 distinct signed dataset checks to pass")
result = {
    "schema": 1,
    "status": "passed",
    "cases": len(cases),
    "tests": sorted(names),
    "suite_sha256": sha256(suite.read_bytes()).hexdigest(),
}
output.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
PY
mv -- "$work/result.json" "$receipt"

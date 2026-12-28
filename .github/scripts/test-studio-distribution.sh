#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exercise the Studio distribution and installed launcher.

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
# An interrupted build must never contribute traces to the next invocation.
work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:?set RUNNER_TEMP or TMPDIR}}/studio-distribution.XXXXXXXX")
work=$(cd -- "$work" && pwd -P)
config=tests/studio_installed_acceptance.coveragerc
export COVERAGE_FILE="$work/acceptance"
export STUDIO_BUILD_COVERAGE_FILE="$work/build"

STUDIO_ACCEPTANCE_TRACE_CLI=1 python -m coverage run --rcfile="$config" -m pytest --no-cov -q \
    tests/test_studio_distribution.py tests/test_tools/test_studio_installed_acceptance.py \
    tests/test_tools/test_studio_installed_http.py
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine --rcfile="$config" "$work"
python -m coverage report --rcfile="$config" --fail-under=100 \
    tools/studio_installed_acceptance.py tools/studio_installed_http.py

# The build hook runs in the source copy and in the unpacked source distribution.
export COVERAGE_FILE="$STUDIO_BUILD_COVERAGE_FILE"
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine --rcfile=tests/studio_distribution.coveragerc "$work"
python -m coverage report --rcfile=tests/studio_distribution.coveragerc --fail-under=100 src/build_support.py

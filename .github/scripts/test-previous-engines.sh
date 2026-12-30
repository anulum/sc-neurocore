#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Check earlier Rust engines against the current public interfaces

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
python tools/coverage_inputs.py --each .coverage
work=$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:?set RUNNER_TEMP or TMPDIR}}/previous-engines.XXXXXXXX")
work=$(cd -- "$work" && pwd -P)
for profile in waveform-reader amari-field; do
    python -m pip install --only-binary=:all: --require-hashes --no-deps \
        --target "$work/$profile" -r "requirements/ci-$profile.txt"
done

# List both source directories so conftest.py never prepends the current bridge.
# The Amari test puts its own engine first in a separate interpreter.
SC_NEUROCORE_WAVEFORM_READER_ROOT="$work/waveform-reader" \
    SC_NEUROCORE_AMARI_ENGINE_ROOT="$work/amari-field" \
    PYTHONPATH="$work/waveform-reader:$PWD/src:$PWD/bridge:$PWD" \
    SC_NEUROCORE_SOURCE_ROOT="$PWD" COVERAGE_FILE="$work/.coverage" \
    python -P -m coverage run --rcfile=pyproject.toml -m pytest --no-cov -q \
    --junitxml="$work/tests.xml" \
    tests/test_waveform_channel_feedback.py::test_full_writer_selection_and_previous_readers \
    tests/test_amari_field_older_engine.py::test_an_engine_is_a_lane_only_if_its_field_takes_the_parameters

python - "$work/tests.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

cases = ET.parse(sys.argv[1]).findall(".//testcase")
if len(cases) != 2 or any(case.find("skipped") is not None for case in cases):
    raise SystemExit("Both previous-engine tests must run")
PY
python tools/coverage_inputs.py --parallel "$work/.coverage"
COVERAGE_FILE="$PWD/.coverage" python -m coverage combine --rcfile=pyproject.toml --append --keep "$work"

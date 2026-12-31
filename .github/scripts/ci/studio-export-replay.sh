#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio export and replay exact coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-replay-coverage"
mkdir -p "$namespace"
profile="$namespace/coverage.ini"
cat > "$profile" <<'INI'
[run]
branch = True
relative_files = True
parallel = True
patch = subprocess
include =
    src/sc_neurocore/studio/replay_pack.py
    src/sc_neurocore/studio/codegen.py

[report]
exclude_lines =
INI
COVERAGE_FILE="$namespace/.coverage-replay-branches" python -m coverage run \
  --rcfile="$profile" \
  -m pytest tests/test_studio_replay_pack.py tests/test_studio_replay_pack_cli.py \
  tests/test_studio_replay_pack_contradictions.py \
  tests/test_studio_native_clock_replay.py \
  tests/test_studio_catalogue_drive_defaults.py::test_replay_seals_default_current_and_preserves_an_old_implicit_drive\
  tests/test_studio_codegen_export.py tests/test_studio_endpoints_codegen.py \
  tests/test_studio_experiment_http.py::test_catalogue_pack_refuses_a_parameter_array \
  tests/test_studio_experiment_http.py::test_catalogue_pack_preserves_a_read_only_parameter_mapping -q
python tools/coverage_inputs.py --parallel "$namespace/.coverage-replay-branches"
COVERAGE_FILE="$namespace/.coverage-replay-branches" python -m coverage combine \
  --rcfile="$profile" --keep "$namespace"
COVERAGE_FILE="$namespace/.coverage-replay-branches" python -m coverage report \
  --rcfile="$profile" \
  --include='src/sc_neurocore/studio/replay_pack.py,src/sc_neurocore/studio/codegen.py' \
  --fail-under=100 --show-missing
python - "$profile" "$namespace/.coverage-replay-branches" "$namespace/.coverage-replay-statements" <<'PYTHON'
import sys

from coverage import Coverage, CoverageData

trace = Coverage(config_file=sys.argv[1], data_file=sys.argv[2])
trace.load()
if not trace.get_data().has_arcs():
    raise SystemExit("Missing export and replay branch trace")
executed = {}
for path in (
    "src/sc_neurocore/studio/codegen.py",
    "src/sc_neurocore/studio/replay_pack.py",
):
    _, statements, excluded, missing, _ = trace.analysis2(path)
    if not statements or excluded or missing:
        raise SystemExit(f"Export and replay statements are incomplete for {path}")
    executed[path] = statements
projection = CoverageData(basename=sys.argv[3])
projection.add_lines(executed)
projection.write()
PYTHON
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-replay-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-replay-statements"

#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Studio project and graph routes exact coverage

set -eo pipefail

namespace="$RUNNER_TEMP/studio-design-routes"
mkdir -p "$namespace"
export COVERAGE_FILE="$namespace/.coverage"
export COVERAGE_RCFILE="$PWD/tests/studio_project_routes.coveragerc"
export SC_NEUROCORE_WORKSPACE_TRACE_COVERAGE=1
studio_src="src/sc_neurocore/studio"
python -m coverage run \
  -m pytest --no-cov -q --basetemp="$namespace/pytest" --junitxml="$namespace/cases.xml" \
  tests/studio_workspace_durability.py \
  tests/studio_workspace_review_durability.py \
  tests/test_studio_workspace_routes.py \
  tests/test_studio_integration_project.py \
  tests/test_studio_project_manifest.py \
  tests/test_studio_evidence_bundle_routes.py::test_project_bundle_preserves_the_selected_save \
  tests/test_studio_workspace_route_refusals.py \
  tests/test_studio_workspace_revisions.py \
  tests/test_studio_workspace_records.py \
  tests/test_studio_workspace_adoption.py \
  tests/test_studio_workspace_revision_identity.py \
  tests/test_studio_workspace_portability.py \
  tests/test_studio_workspace_lost_owner.py \
  tests/test_studio_project_owner_routes.py \
  tests/test_studio_workspace_ownership.py \
  tests/test_studio_workspace_upgrade.py \
  tests/test_studio_workspace_project_identity.py \
  tests/test_studio_workspace_absent_history.py \
  tests/test_studio_workspace_catalogue_recovery.py \
  tests/test_studio_workspace_review.py::test_the_routes_comment_list_and_refuse \
  tests/test_studio_workspace_security.py \
  tests/test_studio_workspace_listing.py \
  tests/test_studio_released_coverage_paths.py \
  tests/test_studio_conflicting_edit_branch.py \
  'tests/test_studio_graph_id_boundary.py::test_a_population_id_outside_the_rule_is_refused[leading-digit]' \
  'tests/test_studio_graph_id_boundary.py::test_a_projection_id_outside_the_rule_is_refused[verilog-keyword]'\
  tests/test_studio_graph_model_contract.py \
  tests/test_studio_graph_validation_locations.py \
  tests/test_studio_network_canvas_endpoints.py \
  tests/test_studio_network_graph_input_contracts.py \
  tests/test_studio_network_graph_spec.py \
  tests/test_studio_constructor_buffer_budget.py::test_graph_checks_the_sum_of_buffers_across_populations \
  tests/test_studio_network_nir_routes.py \
  tests/test_studio_network_notebook.py
python tools/coverage_inputs.py --parallel "$COVERAGE_FILE"
python -m coverage combine "$namespace"
python -m coverage json -o "$namespace/coverage.json"
python -m coverage report --fail-under=100 --show-missing
python - "$namespace/coverage.json" "$studio_src" <<'PY'
import json
import sys
from pathlib import Path

measured = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
root = sys.argv[2]
# Compare statement and branch ratios separately as file sizes change.
floors = {
    f"{root}/api/design.py": ((238, 238), (44, 44), 0),
    f"{root}/api/project_owners.py": ((58, 58), (4, 4), 0),
    f"{root}/network_graph_spec.py": ((498, 498), (184, 184), 0),
    f"{root}/project.py": ((183, 183), (42, 42), 0),
    f"{root}/project_manifest.py": ((35, 35), (0, 0), 0),
    f"{root}/workspace_lifecycle.py": ((121, 121), (30, 30), 3),
    f"{root}/workspace_listing.py": ((62, 62), (16, 16), 0),
    f"{root}/workspace_ownership.py": ((54, 54), (10, 10), 0),
    f"{root}/workspace_portability.py": ((51, 51), (18, 18), 0),
    f"{root}/workspace_records.py": ((70, 70), (14, 14), 0),
    f"{root}/workspace_schema.py": ((83, 83), (18, 18), 0),
    f"{root}/workspace_store.py": ((284, 284), (68, 68), 0),
    f"{root}/workspace_upgrade.py": ((92, 92), (36, 36), 0),
}
if not measured["meta"]["branch_coverage"] or measured["files"].keys() != floors.keys():
    raise SystemExit("Studio workspace coverage must measure every declared file with branches.")
failures = []
for path, (statements, branches, exclusions) in floors.items():
    summary = measured["files"][path]["summary"]
    if summary["excluded_lines"] > exclusions:
        failures.append(f"{path}: more excluded lines than the accepted report")
    for kind, (floor_hits, floor_total) in (("lines", statements), ("branches", branches)):
        hits = summary[f"covered_{kind}"]
        total_key = "num_statements" if kind == "lines" else "num_branches"
        total = summary[total_key]
        if kind == "branches" and floor_total == total == 0:
            continue
        if total <= 0 or hits * floor_total < floor_hits * total:
            failures.append(f"{path}: {kind} {hits}/{total} is below {floor_hits}/{floor_total}")
    print(f"{path}: {summary['covered_lines']}/{summary['num_statements']} statements, "
          f"{summary['covered_branches']}/{summary['num_branches']} branch outcomes")
if failures:
    raise SystemExit("\n".join(failures))
PY
# The package union records statements from the verified workspace
# schema and graph specification branch traces.
python - "$namespace/.coverage" "$namespace/.coverage-workspace-statements" <<'PY'
import sys
from pathlib import Path
from coverage import Coverage, CoverageData

branch_trace = Coverage(data_file=sys.argv[1])
branch_trace.load()
trace_data = branch_trace.get_data()
if not trace_data.has_arcs():
    raise SystemExit("Missing verified Studio branch trace")
measured = {Path(name).resolve(): name for name in trace_data.measured_files()}
executed = {}
for module in ("workspace_schema.py", "network_graph_spec.py"):
    source = Path("src/sc_neurocore/studio") / module
    path = measured.get(source.resolve())
    if path is None:
        raise SystemExit(f"Missing verified Studio statements for {source}")
    _, statements, excluded, missing, _ = branch_trace.analysis2(path)
    if not statements or excluded or missing:
        raise SystemExit(f"Incomplete Studio statements for {source}")
    executed[source.as_posix()] = statements
statement_trace = CoverageData(basename=sys.argv[2])
statement_trace.add_lines(executed)
statement_trace.write()
PY
test -s "$GITHUB_WORKSPACE/.coverage"
python tools/coverage_inputs.py --each "$namespace/.coverage-workspace-statements"
COVERAGE_RCFILE=pyproject.toml COVERAGE_FILE="$GITHUB_WORKSPACE/.coverage" \
  python -m coverage combine --append --keep "$namespace/.coverage-workspace-statements"

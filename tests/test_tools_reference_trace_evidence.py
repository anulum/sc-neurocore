# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Reference-trace evidence tool

"""The evidence an operator can print without reading the code.

The tool exists so the honest boundary — which identities rest on a published
source, and whether a trace can fail at all — is reachable from a shell. These
cases drive its real entry point and require the fail-closed form to refuse
when a trace proves nothing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.studio_linked_installation import (
    REPOSITORY,
    changed_installation,
    run_in_installation,
)
from tools.reference_trace_evidence import build_evidence, main, render_report


def _answer(source: Path, *arguments: str) -> dict[str, Any]:
    """Run the command in an installation and return its status and what it says is wrong."""
    script = """
import contextlib, io, json, sys
sys.path.append(sys.argv[1])
from tools.reference_trace_evidence import main
told = io.StringIO()
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(told):
    status = main(sys.argv[2:])
print(json.dumps({"status": status, "error": told.getvalue()}))
"""
    return run_in_installation(source, script, str(REPOSITORY), *arguments)


@pytest.fixture(scope="module")
def evidence() -> dict[str, object]:
    """Build the corpus evidence once for the module."""
    return build_evidence()


class TestEvidence:
    """What the evidence of the committed corpus holds and how it is printed."""

    def test_the_evidence_carries_both_surfaces(self, evidence: dict[str, object]) -> None:
        """Both parts are there, each row is counted, and no trace is left without a control."""
        assert set(evidence) == {"adjudication", "negative_controls"}
        adjudication = evidence["adjudication"]
        controls = evidence["negative_controls"]
        assert isinstance(adjudication, dict)
        assert isinstance(controls, dict)
        assert adjudication["total"] == len(adjudication["rows"])  # type: ignore[arg-type]
        assert controls["uncontrolled_traces"] == []

    def test_the_evidence_survives_a_json_round_trip(self, evidence: dict[str, object]) -> None:
        """The evidence is made of JSON values only."""
        assert json.loads(json.dumps(evidence)) == evidence

    def test_the_report_states_the_counts_and_the_blind_spots(
        self, evidence: dict[str, object]
    ) -> None:
        """The report names the kinds of independence and the control that one trace did not notice."""
        report = render_report(evidence)

        assert "independence adjudication" in report
        assert "project_formulation" in report
        assert "every trace fails under at least one control" in report
        assert "applied but undetected:" in report
        assert "mcculloch_pitts_1943_truth_table / unit_scale" in report


class TestMalformedEvidence:
    """What the report does with evidence that is damaged or proves nothing."""

    def test_a_corpus_with_no_blind_spots_omits_the_section(self) -> None:
        """The section exists to name blind spots, not to be printed empty."""
        clean = {
            "adjudication": {
                "counts": {"published_source": 1},
                "rows": [],
                "total": 1,
                "version": "v",
            },
            "negative_controls": {
                "outcomes": [
                    {
                        "mismatched_features": 2,
                        "mutation": "sign",
                        "name": "a_trace",
                        "reason": "the drive sign was flipped",
                        "status": "detected",
                    }
                ],
                "uncontrolled_traces": [],
                "version": "v",
            },
        }

        report = render_report(clean)

        assert "applied but undetected" not in report
        assert "every trace fails under at least one control" in report

    def test_an_uncontrolled_corpus_is_named_in_the_report(self) -> None:
        """A trace without a control that breaks it is named in the report."""
        report = render_report(
            {
                "adjudication": {"counts": {}, "rows": [], "total": 0, "version": "v"},
                "negative_controls": {
                    "outcomes": [],
                    "uncontrolled_traces": ["a_trace_that_proves_nothing"],
                    "version": "v",
                },
            }
        )

        assert "UNCONTROLLED: a_trace_that_proves_nothing" in report

    def test_a_non_mapping_section_is_refused(self) -> None:
        """A section that is a list is refused instead of printed."""
        with pytest.raises(TypeError, match="expected a mapping"):
            render_report({"adjudication": [], "negative_controls": {}})

    def test_a_non_list_outcome_set_is_refused(self) -> None:
        """Outcomes that are a mapping are refused instead of printed."""
        with pytest.raises(TypeError, match="expected a list"):
            render_report(
                {
                    "adjudication": {"counts": {}, "version": "v"},
                    "negative_controls": {
                        "outcomes": {},
                        "uncontrolled_traces": [],
                        "version": "v",
                    },
                }
            )


class TestCommandLine:
    """The command, its printed answers and its exit status."""

    def test_report_prints_and_succeeds(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The report is printed, and the status is zero."""
        assert main(["--report"]) == 0

        printed = capsys.readouterr().out
        assert "negative controls" in printed

    def test_check_succeeds_while_every_trace_is_controlled(self) -> None:
        """The check passes on the committed corpus."""
        assert main(["--check"]) == 0

    def test_json_writes_a_sorted_document(self, tmp_path: Path) -> None:
        """The document holds both parts and ends with a line break."""
        destination = tmp_path / "evidence.json"

        assert main(["--json", str(destination)]) == 0

        document = json.loads(destination.read_text(encoding="utf-8"))
        assert set(document) == {"adjudication", "negative_controls"}
        assert destination.read_text(encoding="utf-8").endswith("\n")

    def test_check_refuses_an_uncontrolled_corpus(self, tmp_path: Path) -> None:
        """A trace no mutation can break must not report success."""
        fault = """
def _with_inputs(spec, inputs):
    return spec


def _with_parameter(spec, key, value):
    return spec
"""
        source = changed_installation(tmp_path, "neurons/reference_trace_mutations.py", fault)
        answer = _answer(source, "--check")
        assert answer["status"] == 1
        assert "uncontrolled reference traces prove nothing: " in answer["error"]

    def test_an_unadjudicated_corpus_is_reported_not_crashed(self, tmp_path: Path) -> None:
        """A kind of provenance that nobody decided about is named, and nothing is printed."""
        fault = "_DERIVATION_BY_KIND = {}\n"
        source = changed_installation(tmp_path, "neurons/reference_trace_provenance.py", fault)
        answer = _answer(source, "--report")
        assert answer["status"] == 1
        assert "is not adjudicated" in answer["error"]

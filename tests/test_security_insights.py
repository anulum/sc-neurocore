# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The Security Insights record has the 2.2.0 form and says only what the repository does

"""SECURITY-INSIGHTS.yml has the OpenSSF Security Insights 2.2.0 form, and every claim in it holds.

The form is the one ``spec/schema.cue`` of ``ossf/security-insights`` v2.2.0 defines. Its definitions are closed,
so a key the schema does not name is an error, as it is for ``cue vet``. The claims are held to the repository:
each document link names a tracked file, the licence and the links agree with ``pyproject.toml``, and each listed
tool runs where its ``integration`` flags say, on push or schedule (``ci``), on manual dispatch (``adhoc``) and in
the release security sweep (``release``).
"""

from __future__ import annotations

from collections.abc import Set as AbstractSet
import datetime as dt
from pathlib import Path
import re
import subprocess
import tomllib
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "SECURITY-INSIGHTS.yml"
BLOB = "https://github.com/anulum/sc-neurocore/blob/main/"
RAW = "https://raw.githubusercontent.com/anulum/sc-neurocore/main/"
URL = re.compile(r"^https?://\S+$")
EMAIL = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
VERSION = re.compile(r"^[1-9]+\.[0-9]+\.[0-9]+$")
STATUSES = {
    "active",
    "abandoned",
    "concept",
    "inactive",
    "moved",
    "suspended",
    "unsupported",
    "WIP",
}
TOOL_TYPES = {"fuzzing", "container", "secret", "SCA", "SAST", "other"}
SWEEP = ROOT / "tools" / "security_scan" / "release_security_sweep.py"

#: Where each listed tool runs: a scanner runner of ``tools/security_scan`` with the text that shows the tool in
#: it, or workflows that call the tool's action directly.
TOOL_EVIDENCE: dict[str, tuple[str, str]] = {
    "CodeQL": ("workflow:codeql.yml", "github/codeql-action/analyze"),
    "Bandit": ("runner:run_lightweight_security_scanners", "bandit"),
    "Semgrep": ("runner:run_semgrep_scanners", "semgrep"),
    "Gitleaks": ("runner:run_gitleaks_scanners", "gitleaks"),
    "OSV-Scanner": ("runner:run_osv_scanners", "osv-scanner"),
    "pip-audit": ("runner:run_python_compliance_scanners", "pip-audit"),
    "cargo-audit": ("runner:run_rust_security_scanners", "cargo-audit"),
    "cargo-deny": ("runner:run_rust_security_scanners", "cargo-deny"),
    "Trivy": ("runner:run_trivy_fs_scanners", "trivy"),
    "cargo-fuzz": ("runner:run_cargo_fuzz_scanners", "cargo-fuzz"),
    "OpenSSF Scorecard": ("workflow:scorecard.yml", "ossf/scorecard-action"),
}


def _record() -> dict[str, Any]:
    """Return the parsed Security Insights record.

    Returns
    -------
    dict of str to Any
        The record.
    """
    data = yaml.safe_load(RECORD.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _closed(
    obj: Any, where: str, required: AbstractSet[str], optional: AbstractSet[str] = frozenset()
) -> dict[str, Any]:
    """Check one closed schema object: a mapping with every required key and no key the schema lacks.

    Parameters
    ----------
    obj : Any
        The value to check.
    where : str
        Its path in the record, for the failure message.
    required : collections.abc.Set of str
        Keys the schema requires.
    optional : collections.abc.Set of str
        Keys the schema allows besides the required ones.

    Returns
    -------
    dict of str to Any
        The checked mapping.
    """
    assert isinstance(obj, dict), where
    assert required <= set(obj), (where, sorted(required - set(obj)))
    assert set(obj) <= required | optional, (where, sorted(set(obj) - required - optional))
    return obj


def _url(value: Any, where: str) -> None:
    """Check a ``#URL`` value.

    Parameters
    ----------
    value : Any
        The value.
    where : str
        Its path in the record.
    """
    assert isinstance(value, str) and URL.match(value), (where, value)


def _date(value: Any, where: str) -> None:
    """Check a ``#Date`` value: an ISO calendar date that is not in the future.

    Parameters
    ----------
    value : Any
        The value.
    where : str
        Its path in the record.
    """
    assert isinstance(value, str), where
    assert dt.date.fromisoformat(value) <= dt.datetime.now(dt.UTC).date(), (where, value)


def _contact(obj: Any, where: str) -> None:
    """Check a ``#Contact`` object.

    Parameters
    ----------
    obj : Any
        The value.
    where : str
        Its path in the record.
    """
    contact = _closed(obj, where, {"name", "primary"}, {"affiliation", "email", "social"})
    assert isinstance(contact["name"], str) and isinstance(contact["primary"], bool), where
    if "email" in contact:
        assert EMAIL.match(contact["email"]), where
    if "social" in contact:
        assert isinstance(contact["social"], str), where


def _license(obj: Any, where: str) -> None:
    """Check a ``#License`` object.

    Parameters
    ----------
    obj : Any
        The value.
    where : str
        Its path in the record.
    """
    lic = _closed(obj, where, {"url", "expression"})
    _url(lic["url"], f"{where}.url")
    assert isinstance(lic["expression"], str), where


def _documentation(obj: Any, where: str, keys: set[str]) -> None:
    """Check a documentation object: optional URL fields only.

    Parameters
    ----------
    obj : Any
        The value.
    where : str
        Its path in the record.
    keys : set of str
        The URL fields the schema allows.
    """
    for key, value in _closed(obj, where, set(), keys).items():
        _url(value, f"{where}.{key}")


def _tool(obj: Any, where: str) -> None:
    """Check a ``#SecurityTool`` object.

    Parameters
    ----------
    obj : Any
        The value.
    where : str
        Its path in the record.
    """
    tool = _closed(
        obj, where, {"name", "type", "rulesets", "integration", "results"}, {"version", "comment"}
    )
    assert tool["type"] in TOOL_TYPES, where
    assert isinstance(tool["rulesets"], list) and all(
        isinstance(r, str) for r in tool["rulesets"]
    ), where
    flags = _closed(tool["integration"], f"{where}.integration", {"adhoc", "ci", "release"})
    assert all(isinstance(v, bool) for v in flags.values()), where
    _closed(tool["results"], f"{where}.results", set(), {"adhoc", "ci", "release"})


def test_the_record_has_the_security_insights_2_2_0_form() -> None:
    """Every object has its required keys, no unknown key, and values of the schema's types."""
    record = _closed(_record(), "record", {"header"}, {"project", "repository"})
    header = _closed(
        record["header"],
        "header",
        {"last-reviewed", "last-updated", "schema-version", "url"},
        {"comment", "project-si-source"},
    )
    assert VERSION.match(header["schema-version"]) and header["schema-version"] == "2.2.0"
    _date(header["last-reviewed"], "header.last-reviewed")
    _date(header["last-updated"], "header.last-updated")
    _url(header["url"], "header.url")

    project = _closed(
        record["project"],
        "project",
        {"name", "administrators", "repositories", "vulnerability-reporting"},
        {"homepage", "roadmap", "funding", "steward", "documentation"},
    )
    for key in ("homepage", "roadmap", "funding"):
        if key in project:
            _url(project[key], f"project.{key}")
    assert project["administrators"], "At least one administrator."
    for i, admin in enumerate(project["administrators"]):
        _contact(admin, f"project.administrators[{i}]")
    assert project["repositories"], "At least one repository."
    for i, repo in enumerate(project["repositories"]):
        _url(
            _closed(repo, f"project.repositories[{i}]", {"name", "comment", "url"})["url"],
            "repositories.url",
        )
    vuln = _closed(
        project["vulnerability-reporting"],
        "project.vulnerability-reporting",
        {"reports-accepted", "bug-bounty-available"},
        {
            "bug-bounty-program",
            "contact",
            "comment",
            "policy",
            "pgp-key",
            "in-scope",
            "out-of-scope",
        },
    )
    assert isinstance(vuln["reports-accepted"], bool) and isinstance(
        vuln["bug-bounty-available"], bool
    )
    if "contact" in vuln:
        _contact(vuln["contact"], "project.vulnerability-reporting.contact")
    if "policy" in vuln:
        _url(vuln["policy"], "project.vulnerability-reporting.policy")
    _documentation(
        project.get("documentation", {}),
        "project.documentation",
        {
            "design",
            "detailed-guide",
            "code-of-conduct",
            "quickstart-guide",
            "release-process",
            "support-policy",
            "signature-verification",
        },
    )

    repository = _closed(
        record["repository"],
        "repository",
        {
            "status",
            "url",
            "accepts-change-request",
            "accepts-automated-change-request",
            "core-team",
            "license",
            "security",
        },
        {"bug-fixes-only", "no-third-party-packages", "documentation", "release"},
    )
    assert repository["status"] in STATUSES
    _url(repository["url"], "repository.url")
    assert isinstance(repository["accepts-change-request"], bool)
    assert isinstance(repository["accepts-automated-change-request"], bool)
    assert repository["core-team"], "At least one core-team member."
    for i, member in enumerate(repository["core-team"]):
        _contact(member, f"repository.core-team[{i}]")
    _license(repository["license"], "repository.license")
    _documentation(
        repository.get("documentation", {}),
        "repository.documentation",
        {
            "contributing-guide",
            "dependency-management-policy",
            "governance",
            "review-policy",
            "security-policy",
        },
    )
    security = _closed(
        repository["security"], "repository.security", {"assessments"}, {"champions", "tools"}
    )
    assessments = _closed(
        security["assessments"], "repository.security.assessments", {"self"}, {"third-party"}
    )
    _closed(assessments["self"], "assessments.self", {"comment"}, {"name", "evidence", "date"})
    for i, tool in enumerate(security.get("tools", [])):
        _tool(tool, f"repository.security.tools[{i}]")
    release = _closed(
        repository["release"],
        "repository.release",
        {"automated-pipeline", "distribution-points"},
        {"changelog", "license", "attestations"},
    )
    assert isinstance(release["automated-pipeline"], bool)
    assert release["distribution-points"], "At least one distribution point."
    for i, point in enumerate(release["distribution-points"]):
        _closed(point, f"repository.release.distribution-points[{i}]", {"uri", "comment"})
    _url(release["changelog"], "repository.release.changelog")
    _license(release["license"], "repository.release.license")


def _urls(value: Any) -> list[str]:
    """Return every string in a nested record value that looks like a URL.

    Parameters
    ----------
    value : Any
        A record value.

    Returns
    -------
    list of str
        The URLs, in document order.
    """
    if isinstance(value, dict):
        return [url for item in value.values() for url in _urls(item)]
    if isinstance(value, list):
        return [url for item in value for url in _urls(item)]
    return [value] if isinstance(value, str) and URL.match(value) else []


def test_every_repository_link_names_a_tracked_file() -> None:
    """A link into this repository's main branch names a file Git tracks, so the record cannot point at nothing."""
    tracked = set(
        subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True)
        .stdout.decode("utf-8")
        .split("\0")
    )
    links = [url for url in _urls(_record()) if url.startswith((BLOB, RAW))]
    assert links, "The record links the repository's own documents."
    for url in links:
        path = url.removeprefix(BLOB).removeprefix(RAW)
        assert path in tracked, url


def test_the_record_agrees_with_the_package_metadata() -> None:
    """Licence, repository, changelog and the PyPI distribution point are those of ``pyproject.toml``."""
    record = _record()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    repository = record["repository"]
    assert repository["license"]["expression"] == project["license"]
    assert repository["release"]["license"] == repository["license"]
    assert repository["url"] == project["urls"]["Source"] == record["project"]["homepage"]
    assert repository["release"]["changelog"] == project["urls"]["Changelog"]
    assert record["project"]["documentation"]["detailed-guide"] == project["urls"]["Documentation"]
    points = [point["uri"] for point in repository["release"]["distribution-points"]]
    assert f"https://pypi.org/project/{project['name']}/" in points


def test_each_distribution_point_claims_only_what_the_release_workflows_do() -> None:
    """PyPI is fed by trusted publishing and GitHub Releases carry provenance attestations; no tag signature is claimed.

    No workflow verifies a tag signature, so the record must not say that releases come from signed tags.
    """
    points = {
        point["uri"]: point["comment"]
        for point in _record()["repository"]["release"]["distribution-points"]
    }
    pypi = points["https://pypi.org/project/sc-neurocore/"]
    releases = points["https://github.com/anulum/sc-neurocore/releases"]
    publish = _workflow("publish.yml")
    release = _workflow("release.yml")
    release_build = _workflow("release-build.yml")
    assert "trusted publishing" in pypi and "provenance attestations" in pypi
    assert "id-token: write" in publish and "pypa/gh-action-pypi-publish@" in publish
    assert "provenance attestation" in releases
    # The reusable build workflow attests the attachments; the release job, which needs the whole
    # build workflow, publishes them afterwards and attests nothing itself.
    assert "actions/attest-build-provenance@" in release_build
    assert "uses: ./.github/workflows/release-build.yml" in release
    assert "softprops/action-gh-release@" in release
    assert "actions/attest-build-provenance@" not in release
    for comment in points.values():
        assert "signed version tag" not in comment and "signed tag" not in comment, comment


def _workflow(name: str) -> str:
    """Return one workflow's text.

    Parameters
    ----------
    name : str
        The workflow file name.

    Returns
    -------
    str
        Its text.
    """
    return (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")


def _triggers(text: str) -> set[str]:
    """Return the events of a workflow's ``on`` block that the integration flags depend on.

    Parameters
    ----------
    text : str
        The workflow text.

    Returns
    -------
    set of str
        The subset of ``push``, ``schedule`` and ``workflow_dispatch`` the workflow declares.
    """
    document = yaml.safe_load(text)
    on = document.get("on", document.get(True)) or {}
    return {event for event in ("push", "schedule", "workflow_dispatch") if event in on}


@pytest.mark.parametrize("name", sorted(TOOL_EVIDENCE))
def test_each_tool_runs_where_its_integration_flags_say(name: str) -> None:
    """Each integration flag is true exactly where the tool runs.

    ``ci`` holds when a push or scheduled workflow runs the tool, ``adhoc`` when a dispatchable one does, and
    ``release`` when the release security sweep runs it.

    Parameters
    ----------
    name : str
        The tool's name in the record.
    """
    tools = {tool["name"]: tool for tool in _record()["repository"]["security"]["tools"]}
    assert set(tools) == set(TOOL_EVIDENCE)
    source, marker = TOOL_EVIDENCE[name]
    kind, target = source.split(":", 1)
    workflows = sorted(path.name for path in (ROOT / ".github" / "workflows").glob("*.yml"))
    if kind == "runner":
        runner = ROOT / "tools" / "security_scan" / f"{target}.py"
        assert marker in runner.read_text(encoding="utf-8"), (name, runner)
        callers = [wf for wf in workflows if f"tools/security_scan/{target}.py" in _workflow(wf)]
        in_release = f"{target}.py" in SWEEP.read_text(encoding="utf-8")
    else:
        assert marker in _workflow(target), (name, target)
        callers = [target]
        in_release = any(marker in _workflow(wf) for wf in ("release-build.yml", "publish.yml"))
    assert callers, name
    events = set().union(*(_triggers(_workflow(wf)) for wf in callers))
    flags = tools[name]["integration"]
    assert flags["ci"] == bool(events & {"push", "schedule"}), (name, callers, events)
    assert flags["adhoc"] == ("workflow_dispatch" in events), (name, callers, events)
    assert flags["release"] == in_release, name
    if in_release:
        for wf in ("release-build.yml", "publish.yml"):
            assert "tools/security_scan/release_security_sweep.py" in _workflow(wf), wf

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The development container carries the CI toolchain, verified downloads only

"""The development container pins the toolchain the CI pins, and CI builds it and checks it.

``.devcontainer/Dockerfile`` starts from the deploy image's digest-pinned Python base and installs
Rust, Node and Go at the versions of ``tools/toolchain_manifest.toml``, each download checked against
a pinned SHA-256. ``devcontainer.yml`` builds the image and runs
``tools/check_devcontainer_versions.py`` on the version lines the tools print inside it.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib

import pytest
import yaml

from tools import check_devcontainer_versions as check

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / ".devcontainer" / "Dockerfile"


def _args() -> dict[str, str]:
    """Return the ``ARG NAME=value`` defaults of the development Dockerfile.

    Returns
    -------
    dict of str to str
        Each build argument's default.
    """
    return dict(
        re.findall(r"^ARG (\w+)=(\S+)$", DOCKERFILE.read_text(encoding="utf-8"), flags=re.M)
    )


def test_the_container_pins_the_manifest_toolchain() -> None:
    """Python, Rust, Node and Go are the manifest's main Python, stable Rust, Node and Go."""
    manifest = tomllib.loads((ROOT / "tools/toolchain_manifest.toml").read_text(encoding="utf-8"))
    args = _args()
    assert args["PYTHON_VERSION"] == manifest["python"]["main"]
    assert args["RUST_VERSION"] == manifest["rust"]["stable"]
    assert args["NODE_VERSION"] == manifest["node"]["version"]
    assert args["GO_VERSION"] == manifest["go"]["version"]
    toolchain = tomllib.loads((ROOT / "engine/rust-toolchain.toml").read_text(encoding="utf-8"))
    assert args["RUST_VERSION"] == toolchain["toolchain"]["channel"]


def test_the_container_starts_from_the_deploy_image_base() -> None:
    """Both images use the same digest-pinned Python base."""
    base = re.compile(r"^FROM (python:\$\{PYTHON_VERSION\}-slim@sha256:[0-9a-f]{64})", flags=re.M)
    deploy = set(base.findall((ROOT / "deploy/Dockerfile").read_text(encoding="utf-8")))
    development = base.findall(DOCKERFILE.read_text(encoding="utf-8"))
    assert len(development) == 1 and development[0] in deploy


def test_every_download_is_checked_before_use() -> None:
    """Each downloaded file is verified against a pinned 64-hex SHA-256 before it is run or unpacked."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    downloads = re.findall(r"curl [^\n]*-\w*o (/tmp/\S+)", text)
    assert sorted(downloads) == ["/tmp/go.tar.gz", "/tmp/node.tar.xz", "/tmp/rustup-init"]
    args = _args()
    for name, target in (
        ("RUSTUP", "/tmp/rustup-init"),
        ("NODE", "/tmp/node.tar.xz"),
        ("GO", "/tmp/go.tar.gz"),
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", args[f"{name}_SHA256"]), name
        check_line = f'echo "${{{name}_SHA256}}  {target}" | sha256sum --check --strict'
        assert check_line in text, name
        # The check follows the download and precedes any use of the file.
        assert text.index(check_line) > text.index(target)
    assert not re.search(r"\|\s*(?:sh|bash)(?:\s|$)", text, flags=re.M), (
        "no script is piped into a shell"
    )


def test_the_devcontainer_builds_this_dockerfile_and_installs_like_ci() -> None:
    """devcontainer.json builds the Dockerfile from the repository root and installs the dev extras."""
    config = json.loads((ROOT / ".devcontainer/devcontainer.json").read_text(encoding="utf-8"))
    assert config["build"] == {"dockerfile": "Dockerfile", "context": ".."}
    assert "tools/ci_install_dev.py" in config["postCreateCommand"]
    assert "core.hooksPath .githooks" in config["postCreateCommand"]
    # The image names its user by number; the container starts as that user by name, so an
    # updated host identity applies to the container process as well as to the editor session.
    assert config["containerUser"] == config["remoteUser"] == "dev"
    dockerfile = (ROOT / ".devcontainer/Dockerfile").read_text(encoding="utf-8")
    assert "useradd --create-home --uid 1000 --gid 1000 --shell /bin/bash dev" in dockerfile
    assert re.findall(r"(?m)^USER .*$", dockerfile) == ["USER 1000:1000"]


def test_ci_builds_the_container_and_checks_its_versions() -> None:
    """The workflow builds the image, prints each tool's version inside it and runs the checker."""
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/devcontainer.yml").read_text(encoding="utf-8")
    )
    runs = "\n".join(step.get("run", "") for step in workflow["jobs"]["build"]["steps"])
    assert "docker build --file .devcontainer/Dockerfile" in runs
    for tool in ("python --version", "rustc --version", "node --version", "go version"):
        assert tool in runs, tool
    assert "python tools/check_devcontainer_versions.py devcontainer-versions.txt" in runs


def _report(**overrides: str) -> str:
    """Return a version report as the container prints it, with optional replacements.

    Parameters
    ----------
    **overrides : str
        Replacement lines by tool.

    Returns
    -------
    str
        The report.
    """
    expected = check.expected_lines()
    lines = {
        "python": expected["python"],
        "rustc": f"{expected['rustc']}(abcdef 2026-11-01)",
        "node": expected["node"],
        "go": f"{expected['go']}linux/amd64",
    }
    lines.update(overrides)
    return "\n".join(lines.values()) + "\n"


def test_the_checker_accepts_the_pinned_versions(tmp_path: Path) -> None:
    """A report with every pinned version passes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the report.
    """
    report = tmp_path / "versions.txt"
    report.write_text(_report(), encoding="utf-8")
    assert check.mismatches(report.read_text(encoding="utf-8")) == []
    assert check.main([str(report)]) == 0


@pytest.mark.parametrize(
    ("tool", "line"),
    [
        ("python", "Python 3.12.15"),
        ("rustc", "rustc 1.100.10 (abcdef 2026-11-01)"),
        ("node", "v26.14.1"),
        ("go", "go version go1.27.51 linux/amd64"),
    ],
)
def test_the_checker_refuses_any_other_version(tmp_path: Path, tool: str, line: str) -> None:
    """A different version, even one that shares a prefix with the pin, fails.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Holds the report.
    tool : str
        The tool whose line is replaced.
    line : str
        Its wrong version line.
    """
    report = tmp_path / "versions.txt"
    report.write_text(_report(**{tool: line}), encoding="utf-8")
    problems = check.mismatches(report.read_text(encoding="utf-8"))
    assert len(problems) == 1 and problems[0].startswith(tool)
    assert check.main([str(report)]) == 1

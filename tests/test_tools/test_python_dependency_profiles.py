# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Python lock profile acceptance

"""Exercise maintained lock parsing and marker/local-build refusal boundaries."""

from __future__ import annotations

import hashlib
import re
import shlex
import shutil
import tomllib
from pathlib import Path

import pytest
import yaml
from packaging.markers import Marker, default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from tools.security_scan.python_dependency_profiles import (
    CPU_INDEX,
    REQUIRED_PROFILES,
    dependency_batches,
    discover_dependency_profiles,
    read_dependency_profile,
)

REPO = Path(__file__).resolve().parents[2]


_WORKSPACE_PREFIXES = ("$GITHUB_WORKSPACE/", "${GITHUB_WORKSPACE}/")


def _workflow_profile(argument: str) -> str:
    """Return a ``-r`` argument as a repository-relative path.

    A step that runs outside the checkout names the profile under
    ``$GITHUB_WORKSPACE``, the checkout root. Any other shell expansion would
    hide which file is installed, so it is refused.
    """
    for prefix in _WORKSPACE_PREFIXES:
        if argument.startswith(prefix):
            argument = argument[len(prefix) :]
            break
    if "$" in argument:
        raise ValueError(f"unresolved shell expansion in a hashlocked profile: {argument}")
    return argument


def test_workflow_profile_resolves_the_checkout_root_and_refuses_other_expansions() -> None:
    """Both spellings of the checkout root resolve; any other variable is refused."""
    assert _workflow_profile("requirements/wheels-test.txt") == "requirements/wheels-test.txt"
    assert _workflow_profile("$GITHUB_WORKSPACE/requirements/wheels-test.txt") == (
        "requirements/wheels-test.txt"
    )
    assert _workflow_profile("${GITHUB_WORKSPACE}/requirements/wheels-test.txt") == (
        "requirements/wheels-test.txt"
    )
    with pytest.raises(ValueError, match="unresolved shell expansion"):
        _workflow_profile("$RUNNER_TEMP/requirements/wheels-test.txt")


def _wheel_consumer_matrix() -> list[tuple[str, str]]:
    """Read the actual hosted consumer matrix and its excluded combinations."""
    workflow = yaml.safe_load((REPO / ".github/workflows/v3-wheels.yml").read_text())
    matrix = workflow["jobs"]["test-wheels"]["strategy"]["matrix"]
    return [
        (os_name, version)
        for os_name in matrix["os"]
        for version in matrix["python-version"]
        if {"os": os_name, "python-version": version} not in matrix.get("exclude", [])
    ]


@pytest.mark.parametrize("os_name,python_version", _wheel_consumer_matrix())
def test_hosted_wheel_profile_supplies_compatible_runtime_and_build_dependencies(
    os_name: str, python_version: str
) -> None:
    """Resolve real hosted lock markers against package and build requirements.

    Reject conflicting active pins before installation on every supported
    consumer platform/interpreter. All branches remain hashlocked and audited.
    """
    workflow = yaml.safe_load((REPO / ".github/workflows/v3-wheels.yml").read_text())
    commands = [
        line
        for step in workflow["jobs"]["test-wheels"]["steps"]
        for line in step.get("run", "").replace("\\\n", " ").splitlines()
        if "pip install" in line and "requirements/" in line
    ]
    assert commands, "Wheel consumer must install a maintained hashlocked profile"
    profiles: list[str] = []
    for command in commands:
        arguments = shlex.split(command)
        assert "--require-hashes" in arguments
        profiles.extend(
            _workflow_profile(arguments[index + 1])
            for index, argument in enumerate(arguments[:-1])
            if argument == "-r"
        )
    assert profiles
    environment = {key: str(value) for key, value in default_environment().items()}
    platform = {
        "ubuntu-24.04": ("Linux", "linux", "posix"),
        "windows-2025-vs2026": ("Windows", "win32", "nt"),
        "macos-26": ("Darwin", "darwin", "posix"),
    }[os_name]
    environment.update(
        python_version=python_version,
        python_full_version=f"{python_version}.0",
        platform_system=platform[0],
        sys_platform=platform[1],
        os_name=platform[2],
    )
    selected: dict[str, set[str]] = {}
    for profile in profiles:
        for dependency in read_dependency_profile(REPO, profile).dependencies:
            if dependency.marker is None or Marker(dependency.marker).evaluate(environment):
                selected.setdefault(dependency.name, set()).add(dependency.version)
    assert all(len(versions) == 1 for versions in selected.values()), selected
    metadata = tomllib.loads((REPO / "pyproject.toml").read_text())
    requirements = metadata["project"]["dependencies"] + metadata["build-system"]["requires"]
    requirements.extend(
        line
        for line in (REPO / "requirements/wheels-test.in").read_text().splitlines()
        if line.strip() and not line.startswith(("#", "-r"))
    )
    for text in requirements:
        requirement = Requirement(text)
        if requirement.marker is not None and not requirement.marker.evaluate(environment):
            continue
        name = canonicalize_name(requirement.name)
        assert name in selected, (os_name, python_version, text)
        assert next(iter(selected[name])) in requirement.specifier, (name, selected[name], text)


def test_all_real_maintained_locks_and_additional_profiles_are_inventoried() -> None:
    """Require every live hashlock, including supported local CPU provenance."""
    profiles = discover_dependency_profiles(REPO)
    paths = {p.path for p in profiles}
    expected = {p.relative_to(REPO).as_posix() for p in (REPO / "requirements").glob("*.txt")}
    assert paths == expected - {"requirements/semgrep-overrides.txt"}
    assert set(REQUIRED_PROFILES) <= paths
    for profile in profiles:
        assert profile.sha256 == hashlib.sha256((REPO / profile.path).read_bytes()).hexdigest()
        requested = {(d.name, d.audit_version) for d in profile.dependencies}
        batches = dependency_batches(profile)
        assert {(d.name, d.audit_version) for b in batches for d in b} == requested
        assert all(len({d.name for d in b}) == len(b) for b in batches)
        assert all(d.hashes for d in profile.dependencies)
    cpu = next(p for p in profiles if p.path == "requirements/ci-torch-cpu.txt")
    torch = next(d for d in cpu.dependencies if d.name == "torch")
    assert torch.version.endswith("+cpu") and "+" not in torch.audit_version
    mnist = next(p for p in profiles if p.path == "requirements/ci-studio-mnist.txt")
    torchvision = next(d for d in mnist.dependencies if d.name == "torchvision")
    assert torchvision.version.endswith("+cpu") and "+" not in torchvision.audit_version


def test_inactive_marker_and_different_versions_are_retained(tmp_path: Path) -> None:
    """Audit both versions rather than evaluating markers on the test host."""
    path = "requirements/runtime.txt"
    target = tmp_path / path
    target.parent.mkdir()
    original = (REPO / path).read_text()
    target.write_text(
        original + '\nnumpy==2.2.6; python_version < "0" --hash=sha256:' + "0" * 64 + "\n"
    )
    profile = read_dependency_profile(tmp_path, path)
    numpy = [d for d in profile.dependencies if d.name == "numpy"]
    assert len(numpy) == 2 and numpy[-1].marker == 'python_version < "0"'
    batches = dependency_batches(profile)
    assert len(batches) == 2
    assert {d.version for b in batches for d in b if d.name == "numpy"} == {
        d.version for d in numpy
    }


@pytest.mark.parametrize(
    "text",
    [
        "",
        "numpy",
        "numpy>=2",
        "numpy==2.*",
        "numpy==2.5.3",
        "-r elsewhere.txt",
        "numpy @ https://example.invalid/numpy.whl",
        "numpy==2.5.3 \\",
        "numpy==2.5.3 --hash=md5:" + "0" * 32,
        "numpy==2.5.3+private --hash=sha256:" + "0" * 64,
        "--extra-index-url https://example.invalid/simple",
    ],
)
def test_unsafe_or_unresolved_profile_input_is_refused(tmp_path: Path, text: str) -> None:
    """Reject inputs that cannot establish an exact audited identity."""
    path = tmp_path / "requirements/runtime.txt"
    path.parent.mkdir()
    path.write_text(text + "\n")
    with pytest.raises(ValueError):
        read_dependency_profile(tmp_path, "requirements/runtime.txt")


@pytest.mark.parametrize(
    "mutation",
    ["remove-runtime", "bad-override", "empty-override", "marked-override", "unhashed-extra"],
)
def test_inventory_refuses_missing_profiles_or_unreviewed_constraints(
    tmp_path: Path, mutation: str
) -> None:
    """Fail discovery using complete copied canonical locks with one defect."""
    shutil.copytree(REPO / "requirements", tmp_path / "requirements")
    if mutation == "remove-runtime":
        (tmp_path / "requirements/runtime.txt").unlink()
    elif mutation == "unhashed-extra":
        (tmp_path / "requirements/unreviewed.txt").write_text("numpy==2.5.3\n")
    else:
        text = {
            "bad-override": "click==0.1\n",
            "empty-override": "# empty\n",
            "marked-override": 'click==8.3.3; python_version < "0"\n',
        }[mutation]
        (tmp_path / "requirements/semgrep-overrides.txt").write_text(text)
    with pytest.raises(ValueError):
        discover_dependency_profiles(tmp_path)


@pytest.mark.parametrize(
    ("profile", "foreign_package"),
    [("ci-torch-cpu", "torchvision"), ("ci-studio-mnist", "torch")],
)
def test_cpu_mapping_requires_exact_profile_and_official_index(
    tmp_path: Path, profile: str, foreign_package: str
) -> None:
    """A local CPU build requires its own reviewed profile and official index."""
    path = f"requirements/{profile}.txt"
    raw = (REPO / path).read_text()
    target = tmp_path / path
    target.parent.mkdir()
    target.write_text(raw.replace(CPU_INDEX, "https://example.invalid/cpu"))
    with pytest.raises(ValueError):
        read_dependency_profile(tmp_path, path)
    target.write_text(re.sub(r"(?m)^torch(?:vision)?(?===)", foreign_package, raw))
    with pytest.raises(ValueError, match="Local build has no reviewed advisory mapping"):
        read_dependency_profile(tmp_path, path)
    (tmp_path / "requirements/runtime.txt").write_text(raw)
    with pytest.raises(ValueError):
        read_dependency_profile(tmp_path, "requirements/runtime.txt")


def _locked_cpu_torch() -> str:
    """Return the version of the CPU build that the lock pins."""
    lock = (REPO / "requirements/ci-torch-cpu.txt").read_text(encoding="utf-8")
    pinned = re.findall(r"(?m)^torch==(\S+)", lock)
    assert len(pinned) == 1 and pinned[0].endswith("+cpu"), pinned
    return str(pinned[0])


def test_every_torch_version_a_workflow_expects_is_the_locked_one() -> None:
    """No step compares the installed torch with a version that the lock no longer pins."""
    expected: dict[str, set[str]] = {}
    for path in sorted((REPO / ".github/workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        found = set(re.findall(r"torch\.__version__ == [\"']([^\"']+)[\"']", text))
        assert text.count("torch.__version__ ==") == len(
            re.findall(r"torch\.__version__ == [\"'][^\"']+[\"']", text)
        ), f"{path.name} compares the torch version with something else than a literal"
        if found:
            expected[path.name] = found
    assert len(expected) >= 7, sorted(expected)
    assert set().union(*expected.values()) == {_locked_cpu_torch()}, expected


def test_every_development_install_in_ci_takes_the_hash_locked_cpu_torch() -> None:
    """Each workflow step that runs ``ci_install_dev.py`` installs the CPU torch lock first.

    The development extras include ``training``. Without the lock, pip resolves the default
    CUDA torch build and several gigabytes of NVIDIA wheels, which once exhausted the disk of
    a hosted runner. The step must install the lock with hashes before the extras and check
    the CPU build afterwards.
    """
    install = "python -m pip install --require-hashes --only-binary :all: -r requirements/ci-torch-cpu.txt"
    check = (
        f"assert torch.__version__ == '{_locked_cpu_torch()}'; assert torch.version.cuda is None"
    )
    steps: list[str] = []
    for path in sorted((REPO / ".github/workflows").glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                run = step.get("run", "")
                if "python tools/ci_install_dev.py" not in run:
                    continue
                steps.append(f"{path.name}:{job_name}")
                lines = [line.strip() for line in run.splitlines()]
                position = lines.index("python tools/ci_install_dev.py")
                assert install in lines[:position], f"{path.name}:{job_name} installs CUDA torch"
                assert any(check in line for line in lines[position + 1 :]), path.name
    assert len(steps) >= 8, steps


_CPU_TORCH_LOCK = "-r requirements/ci-torch-cpu.txt"
_PIP_INSTALL = re.compile(r"\bpip(?:3(?:\.\d+)?)? install\b")
# The helper installs the ``training`` extra, so calling it counts as a torch install.
_TORCH_INSTALL = re.compile(
    r"\bpip(?:3(?:\.\d+)?)? install\b(?=.*(?:\[[^\]]*\btraining\b[^\]]*\]|(?<![\w./-])torch(?![\w.-])))"
    r"|\bpython3?\s+(?:\S+/)?ci_install_dev\.py\b"
)


def _torch_installs_without_the_cpu_lock(run: str) -> list[str]:
    """Return the install lines of a step that reach torch before its CPU lock.

    Parameters
    ----------
    run : str
        Shell text of one workflow step.

    Returns
    -------
    list of str
        Commands installing the ``training`` extra or a ``torch`` requirement, or
        running ``ci_install_dev.py``, that are not preceded, in the same step, by
        the hash-locked CPU torch install. Backslash-continued lines are joined first.
    """
    offenders = []
    locked = False
    joined = re.sub(r"\\\n", " ", run)
    for line in (line.strip() for line in joined.splitlines()):
        if _PIP_INSTALL.search(line) and _CPU_TORCH_LOCK in line:
            locked = True
        elif _TORCH_INSTALL.search(line) and not locked:
            offenders.append(line)
    return offenders


def test_no_workflow_installs_torch_around_the_cpu_lock() -> None:
    """Installing ``[training]`` or ``torch``, directly or through the helper, needs the CPU lock first.

    Without the lock earlier in the same step, pip would resolve the CUDA build and
    its NVIDIA wheels.
    """
    offenders = []
    for path in sorted((REPO / ".github/workflows").glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job_name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                for line in _torch_installs_without_the_cpu_lock(step.get("run", "")):
                    offenders.append(f"{path.name}:{job_name}: {line}")
    assert offenders == []


@pytest.mark.parametrize(
    ("run", "refused"),
    [
        ("python -m pip install -e '.[dev,training]'", True),
        ("pip install torch==2.15.0", True),
        ("python -m pip install --upgrade pip torch", True),
        (
            f"python -m pip install --require-hashes {_CPU_TORCH_LOCK}\npip install -e '.[training]'",
            False,
        ),
        ("python -m pip install -e '.[dev]'", False),
        ("pip install torchvision-stubs-free-package", False),
        ("python -m pip install \\\n  -e '.[dev,training]'", True),
        ("pip3 install torch", True),
        ("python tools/ci_install_dev.py", True),
        (
            f"python -m pip install --require-hashes {_CPU_TORCH_LOCK}\npython tools/ci_install_dev.py",
            False,
        ),
        (
            f"pip3 install --require-hashes \\\n  {_CPU_TORCH_LOCK}\npip install -e '.[training]'",
            False,
        ),
        ("python -m pytest tests/test_ci_install_dev.py", False),
    ],
)
def test_the_torch_install_scan_recognises_a_bypass(run: str, refused: bool) -> None:
    """The scan finds a direct training or torch install and accepts one after the lock.

    Parameters
    ----------
    run : str
        Step shell text.
    refused : bool
        Whether the step reaches torch without the CPU lock.
    """
    assert bool(_torch_installs_without_the_cpu_lock(run)) is refused

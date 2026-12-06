# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The documentation ratchet's baseline compiler is installed before it runs

"""Real Git histories prove which toolchain the baseline installer asks rustup for."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
import subprocess

import pytest
import yaml

from tools.install_baseline_rust_toolchain import install_command, main, revision_pin

ROOT = Path(__file__).resolve().parents[2]


def _git(root: Path, *words: str) -> str:
    """Run Git in a test repository and return its standard output.

    Parameters
    ----------
    root : Path
        Repository root.
    *words : str
        Git arguments.

    Returns
    -------
    str
        Standard output, stripped.
    """
    return subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *words],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(root: Path, files: dict[str, str | None]) -> str:
    """Write or delete files, commit them and return the commit.

    Parameters
    ----------
    root : Path
        Repository root.
    files : dict of str to str or None
        Relative name, mapped to its text, or to ``None`` to delete it.

    Returns
    -------
    str
        The new commit's full identifier.
    """
    for name, text in files.items():
        path = root / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "change")
    return _git(root, "rev-parse", "HEAD")


def _pin(channel: str) -> str:
    """Return the text of a TOML toolchain file that pins one channel.

    Parameters
    ----------
    channel : str
        Toolchain name.

    Returns
    -------
    str
        A ``[toolchain]`` table.
    """
    return f'[toolchain]\nchannel = "{channel}"\n'


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """Return an empty Git repository with an engine manifest.

    Parameters
    ----------
    tmp_path : Path
        Directory the repository is created in.

    Returns
    -------
    Path
        The repository root.
    """
    _git(tmp_path, "init", "-q", "--initial-branch=main")
    (tmp_path / "engine").mkdir()
    (tmp_path / "engine/Cargo.toml").write_text("[package]\nname = 'e'\n", encoding="utf-8")
    return tmp_path


def _calls() -> tuple[list[list[str]], Callable[[list[str]], int]]:
    """Return a list that records commands and a runner that appends to it.

    Returns
    -------
    tuple of (list of list of str, callable)
        The record and the runner, which reports success.
    """
    calls: list[list[str]] = []

    def run(command: list[str]) -> int:
        calls.append(command)
        return 0

    return calls, run


def test_a_raised_pin_installs_the_baseline_toolchain(repository: Path) -> None:
    """The previous pin is installed when the checkout moved to another.

    Parameters
    ----------
    repository : Path
        Test repository.
    """
    before = _commit(repository, {"engine/rust-toolchain.toml": _pin("1.98.1")})
    _commit(repository, {"engine/rust-toolchain.toml": _pin("1.100.1")})
    calls, run = _calls()
    environment = {"SC_NEUROCORE_POLICY_BASELINE": before}
    assert main(["--repo", str(repository)], environment=environment, run=run) == 0
    assert calls == [install_command("1.98.1")]
    assert install_command("1.98.1") == [
        "rustup",
        "toolchain",
        "install",
        "1.98.1",
        "--profile",
        "minimal",
        "--no-self-update",
    ]


def test_a_push_event_installs_the_pin_of_its_before_commit(
    repository: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """In CI the push's ``before`` is the baseline, as the ratchet reads it.

    Parameters
    ----------
    repository : Path
        Test repository.
    tmp_path_factory : pytest.TempPathFactory
        Source of a directory for the event file.
    """
    before = _commit(repository, {"engine/rust-toolchain.toml": _pin("1.98.1")})
    after = _commit(repository, {"engine/rust-toolchain.toml": _pin("1.100.1")})
    event = tmp_path_factory.mktemp("event") / "event.json"
    event.write_text(json.dumps({"before": before, "after": after}), encoding="utf-8")
    environment = {
        "GITHUB_ACTIONS": "true",
        "GITHUB_SHA": after,
        "GITHUB_EVENT_NAME": "push",
        "GITHUB_EVENT_PATH": str(event),
    }
    calls, run = _calls()
    assert main(["--repo", str(repository)], environment=environment, run=run) == 0
    assert calls == [install_command("1.98.1")]


def test_the_same_pin_or_no_pin_installs_nothing(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is installed when the baseline pins the checkout's toolchain or none.

    Parameters
    ----------
    repository : Path
        Test repository.
    capsys : pytest.CaptureFixture of str
        Captured output.
    """
    unpinned = _commit(repository, {"README.md": "x\n"})
    same = _commit(repository, {"engine/rust-toolchain.toml": _pin("1.100.1")})
    _commit(repository, {"README.md": "y\n"})
    calls, run = _calls()
    for baseline in (same, unpinned):
        environment = {"SC_NEUROCORE_POLICY_BASELINE": baseline}
        assert main(["--repo", str(repository)], environment=environment, run=run) == 0
    assert calls == []
    output = capsys.readouterr().out
    assert "pins Rust 1.100.1, as the checkout does" in output
    assert "pins no Rust toolchain; nothing to install" in output


def test_the_nearest_pin_of_the_revision_is_read(repository: Path) -> None:
    """A root pin counts when the engine has none; an engine pin wins over the root's.

    Parameters
    ----------
    repository : Path
        Test repository.
    """
    root_only = _commit(repository, {"rust-toolchain": "1.97.0\n"})
    both = _commit(repository, {"engine/rust-toolchain.toml": _pin("1.98.1")})
    root_pin = revision_pin(repository, root_only)
    engine_pin = revision_pin(repository, both)
    assert root_pin is not None and root_pin.channel == "1.97.0"
    assert engine_pin is not None and engine_pin.channel == "1.98.1"


def test_failures_are_reported_and_a_dry_run_installs_nothing(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failing rustup gives 1, an unreadable baseline 2, a dry run no install.

    Parameters
    ----------
    repository : Path
        Test repository.
    capsys : pytest.CaptureFixture of str
        Captured output.
    """
    before = _commit(repository, {"engine/rust-toolchain.toml": _pin("1.98.1")})
    _commit(repository, {"engine/rust-toolchain.toml": _pin("1.100.1")})
    environment = {"SC_NEUROCORE_POLICY_BASELINE": before}
    assert main(["--repo", str(repository)], environment=environment, run=lambda _: 3) == 1
    calls, run = _calls()
    assert main(["--repo", str(repository), "--dry-run"], environment=environment, run=run) == 0
    assert calls == []
    assert "rustup toolchain install 1.98.1 --profile minimal" in capsys.readouterr().out
    missing = {"SC_NEUROCORE_POLICY_BASELINE": "0" * 40}
    assert main(["--repo", str(repository)], environment=missing, run=run) == 2
    assert capsys.readouterr().out.startswith("error: ")


def _steps(workflow: str, job: str) -> list[str]:
    """Return the ``run`` text of every step of one workflow job.

    Parameters
    ----------
    workflow : str
        File name under ``.github/workflows``.
    job : str
        Job identifier.

    Returns
    -------
    list of str
        Each step's ``run`` text, stripped; empty for action steps.
    """
    data = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8"))
    return [str(step.get("run", "")).strip() for step in data["jobs"][job]["steps"]]


@pytest.mark.parametrize(
    ("workflow", "job", "ratchet"),
    [
        ("ci.yml", "rust-documentation", "python -m tools.rust_doc_ratchet"),
        ("pre-commit.yml", "pre-commit", "pre-commit run --show-diff-on-failure"),
    ],
    ids=["ci", "pre-commit"],
)
def test_every_job_that_runs_the_ratchet_installs_the_baseline_toolchain_first(
    workflow: str, job: str, ratchet: str
) -> None:
    """The installer runs in each job that runs the ratchet, before the ratchet.

    Parameters
    ----------
    workflow : str
        Workflow file.
    job : str
        Job that runs the ratchet, directly or as a pre-commit hook.
    ratchet : str
        Beginning of the step that runs it.
    """
    runs = _steps(workflow, job)
    installer = runs.index("python -m tools.install_baseline_rust_toolchain")
    measured = next(index for index, run in enumerate(runs) if run.startswith(ratchet))
    assert installer < measured

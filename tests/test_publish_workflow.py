# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Release workflow contracts

"""Release-workflow contracts: trusted publishing, idempotent uploads and the wheel matrix."""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from tools.release_lifecycle import PACKAGES


def _repo_root() -> Path:
    """Return the repository root for release workflow contract checks."""
    return Path(__file__).resolve().parents[1]


def _workflow() -> dict[str, Any]:
    """Load the live publish workflow as a mapping."""
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)
    return cast(dict[str, Any], workflow)


def _run_text(job: dict[str, Any]) -> str:
    """Return the concatenated shell commands from a workflow job."""
    steps = job["steps"]
    assert isinstance(steps, list)
    return "\n".join(step["run"] for step in steps if isinstance(step, dict) and "run" in step)


def _uses_step(job: dict[str, Any], action_prefix: str) -> dict[str, Any]:
    """Return the single step of ``job`` whose ``uses`` starts with ``action_prefix``."""
    steps = job["steps"]
    assert isinstance(steps, list)
    matches = [
        step
        for step in steps
        if isinstance(step, dict) and str(step.get("uses", "")).startswith(action_prefix)
    ]
    assert len(matches) == 1
    return cast(dict[str, Any], matches[0])


def test_python_and_engine_pypi_publish_use_oidc_trusted_publishing() -> None:
    """Both PyPI publish jobs run in the pypi environment with an OIDC token permission."""
    jobs = _workflow()["jobs"]

    python_publish = jobs["publish-python-pypi"]
    assert python_publish["environment"] == "pypi"
    assert python_publish["permissions"] == {"id-token": "write"}

    engine_publish = jobs["publish-engine-pypi"]
    assert engine_publish["environment"] == "pypi"
    assert engine_publish["permissions"] == {"id-token": "write"}

    # Neither upload carries an API token, so PyPI authenticates the job's OIDC
    # identity and the action keeps its default provenance attestations.
    for job_name in ("publish-python-pypi", "publish-engine-pypi"):
        upload = _uses_step(jobs[job_name], "pypa/gh-action-pypi-publish@")["with"]
        assert "password" not in upload and "user" not in upload
        assert "attestations" not in upload
    workflow_text = (_repo_root() / ".github" / "workflows" / "publish.yml").read_text("utf-8")
    assert "secrets.PYPI" not in workflow_text
    security = " ".join((_repo_root() / "SECURITY.md").read_text("utf-8").split())
    assert "Both PyPI packages, `sc-neurocore` and `sc-neurocore-engine`" in security


def test_pypi_publish_steps_are_idempotent_for_tag_retries() -> None:
    """A retried tag run skips files PyPI already holds instead of failing the upload."""
    jobs = _workflow()["jobs"]

    for job_name in ("publish-python-pypi", "publish-engine-pypi"):
        publish_step = _uses_step(jobs[job_name], "pypa/gh-action-pypi-publish@")
        assert publish_step["with"]["skip-existing"] is True


def test_no_upload_skips_a_file_whose_bytes_were_not_compared() -> None:
    """Each uploaded file passed a job that compares it with the file PyPI may hold.

    The uploads skip an existing file by its name alone, so the job that hands the files
    over has to refuse a rebuilt one that differs.
    """
    jobs = _workflow()["jobs"]
    for upload, producer, folder in (
        ("publish-python-pypi", "build-python-dist", "dist"),
        ("publish-engine-pypi", "smoke-engine-wheels", "dist-engine"),
    ):
        assert producer in jobs[upload]["needs"]
        steps = jobs[producer]["steps"]
        compared = [step for step in steps if "pypi_release_digests.py" in step.get("run", "")]
        assert [step["run"] for step in compared] == [
            f"python tools/pypi_release_digests.py {folder}"
        ]
        assert "if" not in compared[0] and not compared[0].get("continue-on-error")


_CRATE_STATUS = (
    "python3 tools/crates_io_release_status.py engine/Cargo.toml --packages target/package"
)
_CRATE_PACK = "cargo package --manifest-path engine/Cargo.toml --locked --no-verify"


def test_crates_publish_skips_existing_engine_version_before_upload() -> None:
    """The crate job asks the shared status tool and uploads only an unpublished version."""
    publish_text = _run_text(_workflow()["jobs"]["publish-crate"])

    assert f'STATUS="$({_CRATE_STATUS})"' in publish_text
    assert "published)" in publish_text and "unpublished)" in publish_text
    assert "already exists on crates.io; skipping publish." in publish_text
    assert publish_text.index("unpublished)") < publish_text.index(
        "cargo publish --manifest-path engine/Cargo.toml"
    )
    assert "Unexpected crates.io release status" in publish_text


def test_rollback_plan_completes_a_partial_publication_only_by_existing_mechanisms() -> None:
    """The plan's recovery of a partly published tag names only what the workflows provide.

    Re-running a tag run is safe only because both PyPI uploads skip existing files and the
    crate job skips a listed version; the GitHub Release backfill is a ``release.yml``
    dispatch with ``tag`` and ``publish`` inputs that checks out that tag.
    """
    plan = " ".join(
        (_repo_root() / "docs" / "development" / "release_rollback.md").read_text("utf-8").split()
    )
    section = plan[
        plan.index("## Partial publication") : plan.index("## Withdraw the faulty version")
    ]
    for workflow_name in ("publish.yml", "docker.yml", "release.yml"):
        assert f"`{workflow_name}`" in section
        events = cast(dict[Any, Any], _named_workflow(workflow_name)).get(True, {})
        assert events["push"]["tags"] == ["v*"]
    assert "`skip-existing`" in section
    jobs = _workflow()["jobs"]
    for job_name in ("publish-python-pypi", "publish-engine-pypi"):
        assert _uses_step(jobs[job_name], "pypa/gh-action-pypi-publish@")["with"]["skip-existing"]
    assert "skipping publish." in _run_text(jobs["publish-crate"])
    assert "dispatching `release.yml` with `tag`" in section and "`publish` set to true" in section
    release = _named_workflow("release.yml")
    inputs = cast(dict[Any, Any], release).get(True, {})["workflow_dispatch"]["inputs"]
    assert inputs["tag"]["required"] is True and inputs["publish"]["type"] == "boolean"
    checkout = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]["steps"][1]
    assert "inputs.publish && inputs.tag" in checkout["with"]["ref"]
    # GHCR: once a tag is pushed, missing tags come from it through the alias job, not a rebuild.
    assert "`alias_from` and `alias_to` inputs of `docker.yml`" in section
    docker = _named_workflow("docker.yml")
    assert {"alias_from", "alias_to"} <= set(
        cast(dict[Any, Any], docker).get(True, {})["workflow_dispatch"]["inputs"]
    )
    alias_run = _run_text(docker["jobs"]["alias-image"])
    assert "docker buildx imagetools create" in alias_run and "build-push-action" not in str(
        docker["jobs"]["alias-image"]
    )


_UNTRUSTED_CONTEXT = re.compile(r"\$\{\{[^}]*\b(?:inputs\.|github\.event\.|github\.head_ref)")


def _script_interpolations(run: str) -> list[str]:
    """Return the lines of a step script that expand dispatch or event data as script text.

    Parameters
    ----------
    run : str
        Shell text of one workflow step.

    Returns
    -------
    list of str
        Lines in which an ``inputs``, ``github.event`` or ``github.head_ref`` expression is
        substituted into the script itself, where its value would be parsed as shell.
    """
    return [line.strip() for line in run.splitlines() if _UNTRUSTED_CONTEXT.search(line)]


def test_no_workflow_script_expands_dispatch_or_event_data_as_shell() -> None:
    """Dispatch inputs and event data reach every step script through ``env``, never as its text."""
    offenders = []
    for path in sorted((_repo_root() / ".github" / "workflows").glob("*.yml")):
        workflow = _named_workflow(path.name)
        for job_name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                for line in _script_interpolations(step.get("run", "")):
                    offenders.append(f"{path.name}:{job_name}: {line}")
    assert offenders == []


@pytest.mark.parametrize(
    ("run", "expanded"),
    [
        ('RELEASE_TAG="${{ inputs.tag }}"', True),
        ("-max_total_time=${{ github.event.inputs.max_total_time || '300' }}", True),
        ('echo "${{ github.head_ref }}"', True),
        ('RELEASE_TAG="${DISPATCH_TAG}"', False),
        ('if [ "${GITHUB_EVENT_NAME}" = "workflow_dispatch" ]; then', False),
        ("echo ${{ steps.meta.outputs.version }}", False),
    ],
)
def test_the_script_scan_recognises_an_expanded_input(run: str, expanded: bool) -> None:
    """The scan finds an input or event expression in script text and accepts env references.

    Parameters
    ----------
    run : str
        Step shell text.
    expanded : bool
        Whether the text substitutes dispatch or event data into the script.
    """
    assert bool(_script_interpolations(run)) is expanded


def test_both_crate_jobs_query_the_registry_through_one_tool() -> None:
    """A dispatch without publishing proves the same registry query the tag run needs."""
    jobs = _workflow()["jobs"]
    dry_run, publish = _run_text(jobs["dry-run-crate"]), _run_text(jobs["publish-crate"])
    assert _CRATE_STATUS in dry_run and _CRATE_STATUS in publish
    assert dry_run.index(_CRATE_PACK) < dry_run.index(_CRATE_STATUS)
    assert dry_run.index(_CRATE_STATUS) < dry_run.index("cargo publish")
    assert publish.index(_CRATE_PACK) < publish.index(_CRATE_STATUS)


def test_no_workflow_queries_the_crates_registry_by_hand() -> None:
    """Every crates.io API query goes through the tool that identifies the project."""
    for path in sorted((_repo_root() / ".github" / "workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        assert "crates.io/api" not in text, f"{path.name} queries crates.io outside the tool"


def test_publish_workflow_builds_and_smoke_tests_engine_wheels_before_upload() -> None:
    """Engine wheels are built and installed in a smoke test before the PyPI upload."""
    jobs = _workflow()["jobs"]

    build_text = _run_text(jobs["build-engine-wheels"])
    assert "maturin build --release --locked --out ../dist-engine/" in build_text

    smoke = jobs["smoke-engine-wheels"]
    assert smoke["needs"] == ["build-engine-wheels", "build-engine-linux-arm", "build-python-dist"]
    smoke_text = _run_text(smoke)
    assert smoke_text.index("pip install --require-hashes -r requirements/wheels-test.txt") < (
        smoke_text.index("pip install --no-deps dist-engine/*.whl")
    )
    assert "ZipFile(wheels[0])" not in smoke_text
    assert "PYTHONPATH=dist-engine/smoke" not in smoke_text
    assert "pip install --upgrade pip" not in smoke_text
    assert "import sc_neurocore_engine" in smoke_text
    assert "simd_tier()" in smoke_text

    assert jobs["publish-engine-pypi"]["needs"] == ["smoke-engine-wheels", "security-sweep"]


def test_every_uploaded_engine_wheel_is_smoke_tested_on_its_own_platform() -> None:
    """The smoke matrix installs exactly the artefacts the build jobs upload, each natively.

    Each build job names its artefact ``engine-wheel-<platform>-py<version>``; the smoke
    job downloads one such artefact per matrix cell, on a runner of that platform with that
    Python, so a wheel that cannot be installed or imported anywhere stops the upload.
    """
    jobs = _workflow()["jobs"]
    build = jobs["build-engine-wheels"]["strategy"]["matrix"]
    arm = jobs["build-engine-linux-arm"]["strategy"]["matrix"]
    built = {
        (os_name, version) for os_name in build["os"] for version in build["python-version"]
    } | {("linux-arm64", version) for version in arm["python-version"]}
    assert jobs["build-engine-wheels"]["steps"][-1]["with"]["name"] == (
        "engine-wheel-${{ matrix.os }}-py${{ matrix.python-version }}"
    )
    assert jobs["build-engine-linux-arm"]["steps"][-1]["with"]["name"] == (
        "engine-wheel-linux-arm64-py${{ matrix.python-version }}"
    )

    smoke = jobs["smoke-engine-wheels"]
    matrix = smoke["strategy"]["matrix"]
    runners = {
        "ubuntu-24.04": "ubuntu-24.04",
        "windows-2025-vs2026": "windows-2025-vs2026",
    }
    runners |= {"macos-26": "macos-26", "linux-arm64": "ubuntu-24.04-arm"}
    assert {target["artifact"]: target["runner"] for target in matrix["target"]} == runners
    smoked = {
        (target["artifact"], version)
        for target in matrix["target"]
        for version in matrix["python-version"]
    }
    assert smoked == built
    assert smoke["strategy"]["fail-fast"] is False
    assert smoke["runs-on"] == "${{ matrix.target.runner }}"
    setup = _uses_step(smoke, "actions/setup-python@")
    assert setup["with"]["python-version"] == "${{ matrix.python-version }}"
    downloads = [
        step["with"]
        for step in smoke["steps"]
        if str(step.get("uses", "")).startswith("actions/download-artifact@")
    ]
    native_download, base_download = downloads
    assert native_download == {
        "name": "engine-wheel-${{ matrix.target.artifact }}-py${{ matrix.python-version }}",
        "path": "dist-engine/",
    }
    assert base_download == {"name": "python-dist", "path": "dist-base/"}
    install = next(
        step
        for step in smoke["steps"]
        if "pip install --no-deps dist-engine/*.whl" in step.get("run", "")
    )
    assert install["shell"] == "bash"
    # The installed engine must report the project version, so a stale wheel cannot pass.
    checkout = _uses_step(smoke, "actions/checkout@")["with"]
    assert checkout["sparse-checkout"].splitlines() == [
        "pyproject.toml",
        "requirements/wheels-test.txt",
        "examples/simulation_aer_loopback.py",
        "tools/installed_codec_acceptance.py",
        "tools/installed_codec_cases.py",
        "tools/installed_codec_stream_reset.py",
        "tools/installed_simulation_recording.py",
        "tools/installed_codec_wire.py",
        "tools/installed_codec_wire_v4_3.json",
        "tools/pypi_release_digests.py",
    ]
    run = install["run"]
    assert 'tomllib.loads(Path("pyproject.toml")' in run
    assert 'importlib.metadata.version("sc-neurocore-engine")' in run
    assert "set(found.values()) != {expected}" in run

    steps = smoke["steps"]
    accept = next(
        step for step in steps if "tools/installed_codec_acceptance.py" in step.get("run", "")
    )
    evidence = _uses_step(smoke, "actions/upload-artifact@")
    assert steps.index(install) < steps.index(accept) < steps.index(evidence)
    assert "if" not in accept and "continue-on-error" not in accept
    assert "--profile native" in accept["run"]
    assert '"$checkout"/dist-engine/*.whl' in accept["run"]
    assert '"$checkout"/dist-base/*.whl' in accept["run"]
    assert accept["run"].index("tools/installed_codec_acceptance.py") < accept["run"].index(
        "tools/installed_codec_wire.py"
    )
    assert "--acceptance engine-codec-acceptance.json" in accept["run"]
    assert "--output engine-codec-wire-replay.json" in accept["run"]
    assert accept["run"].index("tools/installed_codec_wire.py") < accept["run"].index(
        "tools/installed_codec_stream_reset.py"
    )
    assert "--output engine-codec-stream-reset.json" in accept["run"]
    assert accept["run"].index("tools/installed_codec_stream_reset.py") < accept["run"].index(
        "tools/installed_simulation_recording.py"
    )
    assert "--output engine-codec-simulation.json" in accept["run"]
    _check_aer_loopbacks(accept["run"], release=False)
    assert evidence["with"]["path"].splitlines() == [
        "${{ runner.temp }}/engine-codec-acceptance.json",
        "${{ runner.temp }}/engine-codec-wire-replay.json",
        "${{ runner.temp }}/engine-codec-stream-reset.json",
        "${{ runner.temp }}/engine-codec-simulation.json",
        "${{ runner.temp }}/engine-codec-aer-python-python.json",
        "${{ runner.temp }}/engine-codec-aer-python-rust.json",
        "${{ runner.temp }}/engine-codec-aer-rust-python.json",
        "${{ runner.temp }}/engine-codec-aer-rust-rust.json",
    ]
    assert evidence["with"]["if-no-files-found"] == "error"


def test_publish_workflow_engine_wheel_release_matrix_matches_ci() -> None:
    """Release builds the same prebuilt engine wheel targets as wheel CI."""
    jobs = _workflow()["jobs"]
    build_matrix = jobs["build-engine-wheels"]["strategy"]["matrix"]
    arm_matrix = jobs["build-engine-linux-arm"]["strategy"]["matrix"]

    assert build_matrix["os"] == ["ubuntu-24.04", "windows-2025-vs2026", "macos-26"]
    assert build_matrix["python-version"] == ["3.14", "3.15"]
    assert arm_matrix["python-version"] == build_matrix["python-version"]

    build_text = _run_text(jobs["build-engine-wheels"])
    arm_text = _run_text(jobs["build-engine-linux-arm"])
    assert "maturin build --release --locked --out ../dist-engine/" in build_text
    assert "aarch64-unknown-linux-gnu" in arm_text
    assert "--interpreter python${{ matrix.python-version }}" in arm_text


def test_rust_engine_release_fallback_docs_name_wheel_and_source_paths() -> None:
    """Docs keep the prebuilt wheel path and local Rust fallback discoverable."""
    root = _repo_root()
    docs = "\n".join(
        (
            (root / "README.md").read_text(encoding="utf-8"),
            (root / "docs" / "guides" / "install_profiles.md").read_text(encoding="utf-8"),
            (root / "docs" / "studio" / "index.md").read_text(encoding="utf-8"),
            (root / "docs" / "development" / "v3_migration.md").read_text(encoding="utf-8"),
        )
    )

    assert "python -m pip install sc_neurocore_engine" in docs
    assert "python -m maturin develop --release" in docs
    assert "CPython 3.14 and 3.15" in docs
    assert "Linux x86_64/aarch64, macOS, and Windows" in docs
    assert "local Rust toolchain" in docs


def test_python_dist_is_accepted_installed_before_it_can_be_published() -> None:
    """The wheel PyPI receives serves its Studio from a clean installation."""
    jobs = _workflow()["jobs"]
    build = _run_text(jobs["build-python-dist"])
    steps = [step for step in jobs["build-python-dist"]["steps"] if isinstance(step, dict)]
    names = [step.get("name", step.get("run", step.get("uses", ""))) for step in steps]

    assert names.index("Accept the installed Studio the wheel provides") > names.index(
        "Build the package with the release recipe"
    )
    assert "--require-hashes" in build
    assert "--no-deps dist/sc_neurocore-*.whl" in build
    assert 'tools/studio_installed_acceptance.py --python "$RUNNER_TEMP/installed/bin/python"' in (
        build
    )
    assert jobs["publish-python-pypi"]["needs"] == ["build-python-dist", "security-sweep"]
    assert (_repo_root() / "tools" / "studio_installed_acceptance.py").is_file()


@pytest.mark.parametrize(
    ("workflow", "build_job", "engine_wheels", "distribution_artifact"),
    [
        (
            "publish.yml",
            "build-python-dist",
            '"$GITHUB_WORKSPACE"/dist-engine/*.whl',
            "python-dist",
        ),
        (
            "release-build.yml",
            "build-and-verify",
            '"$RUNNER_TEMP"/studio-native-wheel/*.whl',
            "release-bundle",
        ),
    ],
)
def test_release_artifacts_follow_successful_codec_acceptance(
    workflow: str, build_job: str, engine_wheels: str, distribution_artifact: str
) -> None:
    """Gate the shipped base wheel on installed Python and matching Rust acceptance."""
    steps = _named_workflow(workflow)["jobs"][build_job]["steps"]
    by_name = {step.get("name"): step for step in steps if "name" in step}
    installed = by_name["Accept the installed Studio the wheel provides"]
    codec = by_name["Accept codecs in the release wheel"]
    receipts = by_name["Preserve installed release codec evidence"]
    (upload,) = (
        step for step in steps if step.get("with", {}).get("name") == distribution_artifact
    )
    assert steps.index(installed) < steps.index(codec) < steps.index(receipts) < steps.index(upload)
    assert "if" not in codec and "continue-on-error" not in codec
    assert ".github/scripts/accept-release-codecs.sh" in codec["run"]
    assert "--installed-only" not in codec["run"]
    script = (_repo_root() / ".github/scripts/accept-release-codecs.sh").read_text("utf-8")
    assert [line.strip() for line in script.splitlines() if line.strip().startswith("studio=")] == [
        "studio=(--studio)",
        "studio=()",
    ]
    assert "if [[ ${1-} == --installed-only ]]; then\n    studio=()\n    shift" in script
    assert 'reports="$reports/installed-only"' in script
    for interpreter, profile in (
        ("native_python", "native"),
        ("base_python", "python"),
    ):
        replay = f'"${interpreter}" -I -B "$wire"'
        assert script.index(f'--output "$reports/codecs-{profile}.json"') < script.index(replay)
        assert f'--acceptance "$reports/codecs-{profile}.json"' in script
        assert f'--output "$reports/codecs-{profile}-wire.json"' in script
        reset = f'"${interpreter}" -I -B "$reset"'
        assert script.index(replay) < script.index(reset)
        assert f'--output "$reports/codecs-{profile}-reset.json"' in script
        simulation = f'"${interpreter}" -I -B "$simulation"'
        assert script.index(reset) < script.index(simulation)
        (command,) = [
            shlex.split(line)
            for line in script.replace("\\\n", " ").splitlines()
            if simulation in line
        ]
        assert ("${studio[@]}" in command) == (profile == "native")
        release_command = ["--studio" if arg == "${studio[@]}" else arg for arg in command]
        assert release_command.count("--studio") == (1 if profile == "native" else 0)
        assert (
            command[command.index("--output") + 1] == f"$reports/codecs-{profile}-simulation.json"
        )
    _check_aer_loopbacks(script, release=True)
    assert receipts["with"]["path"].endswith("/release-codecs/codecs-*.json")
    assert '"$RUNNER_TEMP/installed/bin/python"' in codec["run"]
    assert '"$GITHUB_WORKSPACE"/dist/sc_neurocore-*.whl' in codec["run"]
    assert engine_wheels in codec["run"]
    assert receipts["with"]["if-no-files-found"] == "error"


def _check_aer_loopbacks(script: str, *, release: bool) -> None:
    """Verify both directions, interpreter selection and distinct retained reports."""
    prefix = "$reports/codecs-aer" if release else "engine-codec-aer"
    commands = script.replace("\\\n", " ").splitlines()
    runs = [shlex.split(line) for line in commands if "simulation_aer_loopback.py" in line]
    assert len(runs) == 4
    for sender in ("python", "rust"):
        for receiver in ("python", "rust"):
            interpreter = "python"
            if release:
                interpreter = "$base_python" if sender == receiver == "python" else "$native_python"
            assert [
                interpreter,
                "-I",
                "-B",
                "$checkout/examples/simulation_aer_loopback.py",
                "--sender",
                sender,
                "--receiver",
                receiver,
                ">",
                f"{prefix}-{sender}-{receiver}.json",
            ] in runs


def _named_workflow(name: str) -> dict[str, Any]:
    """Load one workflow of the checkout by file name.

    Parameters
    ----------
    name : str
        File name under ``.github/workflows``.

    Returns
    -------
    dict
        The parsed workflow.
    """
    workflow = yaml.safe_load((_repo_root() / ".github" / "workflows" / name).read_text("utf-8"))
    assert isinstance(workflow, dict)
    return cast(dict[str, Any], workflow)


def _step(job: dict[str, Any], name: str) -> tuple[int, dict[str, Any]]:
    """Return the position and body of the single step called ``name``.

    Parameters
    ----------
    job : dict
        Workflow job.
    name : str
        Step name.

    Returns
    -------
    tuple of int and dict
        Index of the step and the step.
    """
    found = [
        (i, s) for i, s in enumerate(job["steps"]) if isinstance(s, dict) and s.get("name") == name
    ]
    assert len(found) == 1, name
    return found[0]


#: Every file the release attaches, as the workflow's job produces them.
RELEASE_ATTACHMENTS = (
    "dist/sc_neurocore-4.0.0.tar.gz",
    "dist/sc_neurocore-4.0.0-py3-none-any.whl",
    "sbom.json",
    "sbom-engine-rust.json",
    "sbom-studio-frontend.json",
    "vex.cdx.json",
    "security/ci-security-packet/release_security_artifact_index.json",
    "security/ci-security-packet/security/release_security_sweep_summary.json",
    "lifecycle/pypi-sc-neurocore-4.0.0-cle.json",
    "lifecycle/pypi-sc-neurocore-engine-4.0.0-cle.json",
    "lifecycle/cargo-sc_neurocore_engine-4.0.0-cle.json",
)


def _run_release_notes_step(
    tmp_path: Path, notes: str, *, omit: tuple[str, ...] = (), empty: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run the release-notes step of ``release.yml`` against written notes and dummy artefacts.

    Parameters
    ----------
    tmp_path : Path
        Working directory that stands in for the checkout.
    notes : str
        Text of ``docs/development/RELEASE_NOTES_v4.0.0.md`` in that checkout.
    omit : tuple of str
        Entries of ``RELEASE_ATTACHMENTS`` that are not written.
    empty : str or None
        One entry of ``RELEASE_ATTACHMENTS`` that is written with no bytes.

    Returns
    -------
    subprocess.CompletedProcess
        The finished step, with ``GITHUB_OUTPUT`` written to ``tmp_path/github_output``.
    """
    release = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]
    script = _step(release, "Release notes for this tag")[1]["run"]
    (tmp_path / "docs/development").mkdir(parents=True)
    (tmp_path / "docs/development/RELEASE_NOTES_v4.0.0.md").write_text(notes, "utf-8")
    for name in RELEASE_ATTACHMENTS:
        if name in omit:
            continue
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"" if name == empty else b"artefact " + name.encode())
    return subprocess.run(
        [
            "bash",
            "-e",
            "-c",
            script,
        ],
        cwd=tmp_path,
        env={
            "PATH": os.environ["PATH"],
            "RELEASE_TAG": "v4.0.0",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(tmp_path / "github_output"),
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_release_body_is_the_curated_notes_with_checksums_and_fits_github(
    tmp_path: Path,
) -> None:
    """The GitHub Release body is the version's curated notes plus every attachment's SHA-256.

    GitHub refuses bodies over 125,000 characters, and the full ``[4.0.0]`` CHANGELOG section is
    several times larger; a refused body would fail the release after the registries published.

    Parameters
    ----------
    tmp_path : Path
        Working directory for the step run.
    """
    notes = (_repo_root() / "docs/development/RELEASE_NOTES_v4.0.0.md").read_text("utf-8")
    assert len(notes.encode()) < 100_000, "leave room for the checksum table"
    assert "Studio 1.0.0" not in notes, "4.0.0 ships SNN Studio as a development preview"
    done = _run_release_notes_step(tmp_path, notes)
    assert done.returncode == 0, done.stderr
    body = (tmp_path / "release_notes.md").read_text("utf-8")
    assert body.startswith(notes)
    rows = [line for line in body.splitlines() if line.startswith("| `")]
    assert len(rows) == len(RELEASE_ATTACHMENTS), rows
    for name in RELEASE_ATTACHMENTS:
        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        assert f"| `{Path(name).name}` | `{digest}` |" in body
    # The step's glob expands distributions in C-locale order, then the fixed attachments follow.
    dists = sorted(name for name in RELEASE_ATTACHMENTS if name.startswith("dist/"))
    fixed = [name for name in RELEASE_ATTACHMENTS if not name.startswith("dist/")]
    attached = "".join(f"{name}\n" for name in [*dists, *fixed])
    output = (tmp_path / "github_output").read_text("utf-8")
    assert output == (
        f"notes_file={tmp_path / 'release_notes.md'}\n"
        f"files<<RELEASE_ATTACHMENTS\n{attached}RELEASE_ATTACHMENTS\n"
    )


def test_release_attaches_exactly_the_files_whose_checksums_it_publishes() -> None:
    """The release job verifies the staged checksum manifest and attaches only that verified list."""
    builder = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]
    release = _named_workflow("release.yml")["jobs"]["release"]
    notes_index, _ = _step(builder, "Release notes for this tag")
    upload_index, _ = _step(builder, "Upload staged release bundle")
    assert notes_index < upload_index
    verify_index, _ = _step(release, "Verify staged release bundle")
    create_index, create = _step(release, "Create GitHub Release")
    assert verify_index < create_index
    assert create["with"]["files"].split("\n")[0] == "${{ steps.bundle.outputs.files }}"


@pytest.mark.parametrize("name", RELEASE_ATTACHMENTS)
def test_release_body_refuses_a_missing_or_empty_attachment(tmp_path: Path, name: str) -> None:
    """Each attachment must exist with content before the release can be created.

    Parameters
    ----------
    tmp_path : Path
        Working directory for the step runs.
    name : str
        The attachment that is withheld or left empty.
    """
    notes = "# Notes\n"
    hollow = _run_release_notes_step(tmp_path / "hollow", notes, empty=name)
    assert hollow.returncode != 0 and f"missing release attachment: {name}" in hollow.stderr
    if not name.startswith("dist/"):
        # A fixed attachment is named explicitly; a missing one must stop the step. Package
        # distributions come from a glob, whose empty case is the test below.
        absent = _run_release_notes_step(tmp_path / "absent", notes, omit=(name,))
        assert absent.returncode != 0 and f"missing release attachment: {name}" in absent.stderr


def test_release_body_refuses_a_release_without_package_distributions(tmp_path: Path) -> None:
    """No built distribution stops the step instead of releasing only the SBOMs.

    Parameters
    ----------
    tmp_path : Path
        Working directory for the step run.
    """
    dists = tuple(name for name in RELEASE_ATTACHMENTS if name.startswith("dist/"))
    done = _run_release_notes_step(tmp_path, "# Notes\n", omit=dists)
    assert done.returncode != 0 and "no package distributions to attach" in done.stderr


def test_release_body_refuses_missing_or_oversized_notes(tmp_path: Path) -> None:
    """The step fails closed instead of handing GitHub a body it would refuse.

    Parameters
    ----------
    tmp_path : Path
        Working directory for the step runs.
    """
    oversized = _run_release_notes_step(tmp_path / "big", "x" * 125_001)
    assert oversized.returncode != 0 and "GitHub allows 125000" in oversized.stderr
    empty = _run_release_notes_step(tmp_path / "empty", "")
    assert empty.returncode != 0 and "missing curated release notes" in empty.stderr


def test_release_sboms_describe_what_users_install() -> None:
    """The attached SBOMs cover the accepted install environment, locked Rust graph, and Studio UI."""
    job = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]
    sbom_position, sbom = _step(job, "Generate SBOM")
    assert sbom_position > _step(job, "Accept the installed Studio the wheel provides")[0]
    assert 'cyclonedx-py environment "$RUNNER_TEMP/installed/bin/python"' in sbom["run"]
    assert "syft scan file:Cargo.lock -o cyclonedx-json=sbom-engine-rust.json" in sbom["run"]
    assert (
        "syft scan file:studio/frontend/package-lock.json -o cyclonedx-json=sbom-studio-frontend.json"
        in sbom["run"]
    )
    published = [
        s
        for s in _named_workflow("release.yml")["jobs"]["release"]["steps"]
        if "softprops/action-gh-release@" in str(s.get("uses", ""))
    ]
    # The release job takes its files from the verified staged bundle manifest.
    assert published[0]["with"]["files"].split("\n")[0] == "${{ steps.bundle.outputs.files }}"
    attachments = _step(job, "Release notes for this tag")[1]["run"]
    assert re.search(r"^\s+sbom\.json$", attachments, re.MULTILINE)
    assert re.search(r"^\s+sbom-engine-rust\.json$", attachments, re.MULTILINE)
    assert re.search(r"^\s+sbom-studio-frontend\.json$", attachments, re.MULTILINE)


def test_release_carries_the_lifecycle_document_of_every_package() -> None:
    """The documents are written before the attachments are staged, from the release tag's history."""
    job = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]
    position, step = _step(job, "Write the lifecycle documents of the release")
    assert position < _step(job, "Release notes for this tag")[0]
    assert "python tools/release_lifecycle.py" in step["run"]
    assert re.fullmatch(r"[0-9a-f]{64}", step["env"]["CLE_SCHEMA_SHA256"])
    checkout = next(s for s in job["steps"] if "actions/checkout@" in str(s.get("uses", "")))
    assert checkout["with"]["fetch-depth"] == 0, "the earlier release tags must be there"
    attached = {name for name in RELEASE_ATTACHMENTS if name.startswith("lifecycle/")}
    assert attached == {
        f"lifecycle/{package.removeprefix('pkg:').replace('/', '-')}-4.0.0-cle.json"
        for package in PACKAGES
    }


def test_the_vex_document_covers_every_attached_sbom() -> None:
    """The VEX step reads the finished SBOMs, and both formats are checked before staging."""
    job = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]
    sboms = [name for name in RELEASE_ATTACHMENTS if name.startswith("sbom")]
    created, sbom = _step(job, "Generate SBOM")
    assert 'python -m tools.release_sbom --version "${RELEASE_TAG#v}" sbom.json' in sbom["run"]
    position, vex = _step(job, "Write the VEX document of the release")
    assert created < position < _step(job, "Release notes for this tag")[0]
    assert re.findall(r"--sbom (\S+)", vex["run"]) == sboms
    assert "JsonStrictValidator(SchemaVersion.V1_6)" in vex["run"]


def test_a_release_carries_the_csaf_documents_of_what_it_fixes(tmp_path: Path) -> None:
    """The documents of this version are attached with a digest; those of another are not."""
    for version in ("4.0.0", "3.9.0"):
        directory = tmp_path / "security/advisories" / version
        directory.mkdir(parents=True)
        (directory / f"fixed-in-{version}.json").write_text("{}", "utf-8")
    done = _run_release_notes_step(tmp_path, "# Notes")
    assert done.returncode == 0, done.stderr
    sums = (tmp_path / "release-bundle/SHA256SUMS").read_text("utf-8")
    assert "  fixed-in-4.0.0.json\n" in sums
    assert "3.9.0" not in sums


def test_unpublished_dispatch_runs_the_full_crate_verify_build() -> None:
    """``publish=false`` still proves the crate, while the upload job stays skipped."""
    jobs = _workflow()["jobs"]
    dry_run = jobs["dry-run-crate"]
    assert dry_run["if"] == (
        "github.event_name == 'workflow_dispatch' && github.event.inputs.publish != 'true'"
    )
    commands = _run_text(dry_run)
    assert "cargo publish --manifest-path engine/Cargo.toml --dry-run --locked" in commands
    published = [line for line in commands.splitlines() if "cargo publish" in line]
    assert published and not any("--no-verify" in line for line in published)
    assert "--dry-run" not in _run_text(jobs["publish-crate"])


def test_container_image_is_scanned_before_any_push() -> None:
    """No image tag reaches GHCR before the CRITICAL/HIGH gate passed, and only the scanned image does.

    The one image build loads into the local daemon. The push step rebuilds nothing: it checks
    that every tag names the scanned image, and only then pushes that image.
    """
    job = _named_workflow("docker.yml")["jobs"]["build-push"]
    build_at, build = _step(job, "Build the image locally")
    scan_at, scan = _step(job, "Trivy fail on CRITICAL/HIGH")
    push_at, push = _step(job, "Push the scanned image")
    assert build_at < scan_at < push_at
    assert build["with"]["load"] is True and build["with"]["push"] is False
    assert "--exit-code 1" in scan["run"]
    assert push["env"]["IMAGE_REF"] == scan["env"]["IMAGE_REF"]
    builds = [
        s
        for s in job["steps"]
        if isinstance(s, dict) and str(s.get("uses", "")).startswith("docker/build-push-action@")
    ]
    assert builds == [build]
    assert not any(
        isinstance(s, dict) and s.get("with", {}).get("push") is True for s in job["steps"]
    )
    commands = push["run"]
    same_image = commands.index(
        'test "$(docker image inspect --format \'{{.Id}}\' "${tag}")" = "${scanned}"'
    )
    # Every tag is checked before the first push, so a mismatch publishes nothing.
    assert (
        commands.index('scanned="$(docker image inspect')
        < same_image
        < commands.index("done", same_image)
        < commands.index('docker push "${tag}"')
    )
    assert _step(job, "Extract metadata")[1]["with"]["flavor"].split() == ["latest=auto"]


def test_an_image_gets_another_tag_only_signed_scanned_and_under_its_own_digest() -> None:
    """The alias job names one digest from its first look at the source tag to the new tag.

    ``imagetools create`` wraps a single image in a new index unless it is told not to, and
    the signature and the attestations belong to the digest of the image.
    """
    job = _named_workflow("docker.yml")["jobs"]["alias-image"]
    names = (
        "Validate alias tags",
        "Resolve the digest of the source image",
        "Verify the signature of the source image",
        "Scan the source image again",
        "Create OCI tag alias",
    )
    order = [_step(job, name)[0] for name in names]
    assert order == sorted(order)
    _, source, verify, scan, create = (_step(job, name)[1] for name in names)
    image = "${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}@${{ steps.source.outputs.digest }}"
    assert source["id"] == "source" and "^sha256:[0-9a-f]{64}$" in source["run"]
    assert verify["env"]["IMAGE"] == scan["env"]["IMAGE"] == image
    assert create["env"]["DIGEST"] == "${{ steps.source.outputs.digest }}"
    assert "ALIAS_FROM" not in create["run"]
    assert "imagetools create --prefer-index=false" in create["run"]
    assert create["run"].index("imagetools create") < create["run"].index('= "${DIGEST}"')
    build_scan = _step(
        _named_workflow("docker.yml")["jobs"]["build-push"], "Trivy fail on CRITICAL/HIGH"
    )[1]
    scanner = re.search(r"aquasec/trivy:\S+", build_scan["run"])
    assert scanner is not None and scanner[0] in scan["run"]
    assert "--severity CRITICAL,HIGH" in scan["run"]


@pytest.mark.parametrize(
    ("ref", "accepted"),
    [
        ("refs/heads/main", True),
        ("refs/tags/v5.0.0", True),
        ("refs/tags/v5.0.0-rc.1", True),
        ("refs/heads/main-trial", False),
        ("refs/heads/feature", False),
        ("refs/tags/nightly", False),
        ("refs/pull/7/merge", False),
    ],
)
def test_the_alias_job_accepts_signatures_of_main_and_of_version_tags(
    ref: str, accepted: bool
) -> None:
    """The pattern of the certificate identity names the workflow and the refs that may sign."""
    job = _named_workflow("docker.yml")["jobs"]["alias-image"]
    run = _step(job, "Verify the signature of the source image")[1]["run"]
    workflow = re.search(r'workflow="([^"]+)"', run)
    pattern = re.search(r'--certificate-identity-regexp "([^"]+)"', run)
    assert workflow is not None and pattern is not None
    identity = pattern[1].replace("${workflow}", workflow[1])
    identity = identity.replace("${GITHUB_REPOSITORY}", "anulum/sc-neurocore")
    path = "github.com/anulum/sc-neurocore/.github/workflows/docker.yml"
    assert bool(re.search(identity, f"https://{path}@{ref}")) is accepted
    assert not re.search(identity, f"https://{path.replace('docker', 'other')}@{ref}")


def test_a_rollback_to_an_image_with_findings_is_asked_for() -> None:
    """A finding stops the alias job unless the dispatch accepts it, and the scan always runs."""
    docker = _named_workflow("docker.yml")
    accept = cast(dict[Any, Any], docker)[True]["workflow_dispatch"]["inputs"][
        "alias_accept_findings"
    ]
    assert (accept["type"], accept["default"]) == ("boolean", False)
    scan = _step(docker["jobs"]["alias-image"], "Scan the source image again")[1]
    assert scan["env"]["EXIT_CODE"] == "${{ inputs.alias_accept_findings && '0' || '1' }}"
    assert '--exit-code "${EXIT_CODE}"' in scan["run"] and "if" not in scan
    plan = (_repo_root() / "docs" / "development" / "release_rollback.md").read_text("utf-8")
    assert "`alias_accept_findings`" in plan and "--prefer-index=false" in plan


_ATTEST = "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8"


def test_release_files_and_image_get_signed_build_provenance() -> None:
    """Every Release file and the pushed image carry a Sigstore-signed build provenance.

    The reusable ``release-build.yml`` attests exactly the files the release job attaches: both
    jobs list them with the same step from the same verified checksum manifest, under the same
    condition, and the release job starts only after the whole build workflow, attestation
    included, has finished. The Docker job attests the digest the registry reported for the
    pushed image and stores the attestation in the registry.
    """
    build = _named_workflow("release-build.yml")["jobs"]
    assert build["build-and-verify"]["permissions"] == {"contents": "read"}
    attest_job = build["attest"]
    release_jobs = _named_workflow("release.yml")["jobs"]
    release = release_jobs["release"]
    assert release["permissions"] == {"contents": "write"}
    assert release["needs"] == ["build-and-verify"]
    assert release_jobs["build-and-verify"]["uses"] == "./.github/workflows/release-build.yml"
    assert attest_job["if"] == release["if"]
    attest_verify_at, attest_verify = _step(attest_job, "Verify staged release bundle")
    attest_at, attest = _step(attest_job, "Attest the release attachments")
    assert attest_verify_at < attest_at
    _, release_verify = _step(release, "Verify staged release bundle")
    _, create = _step(release, "Create GitHub Release")
    assert attest_verify["run"] == release_verify["run"]
    assert attest["uses"] == _ATTEST
    signed = attest["with"]["subject-path"].split("\n")
    assert attest["with"].keys() == {"subject-path"}
    # The signature bundle is the one attached file that cannot be signed by itself.
    assert create["with"]["files"].split("\n") == [
        *signed[:-1],
        "release-evidence/sc_neurocore-provenance.sigstore.json",
        "",
    ]

    docker = _named_workflow("docker.yml")["jobs"]["build-push"]
    assert docker["permissions"]["id-token"] == "write"
    assert docker["permissions"]["attestations"] == "write"
    push_at, _ = _step(docker, "Push the scanned image")
    wait_at, _ = _step(docker, "Wait for GHCR image availability")
    digest_at, digest = _step(docker, "Resolve the pushed image digest")
    image_at, image = _step(docker, "Attest the pushed image")
    assert push_at < wait_at < digest_at < image_at
    assert '[[ "${digest}" =~ ^sha256:[0-9a-f]{64}$ ]]' in digest["run"]
    assert image["uses"] == _ATTEST
    assert image["with"] == {
        "subject-name": "${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}",
        "subject-digest": "${{ steps.digest.outputs.digest }}",
        "push-to-registry": True,
    }

    security = (_repo_root() / "SECURITY.md").read_text("utf-8")
    assert "gh attestation verify oci://ghcr.io/anulum/sc-neurocore:<version>" in security
    assert "gh attestation verify sc_neurocore-<version>.tar.gz" in security


def test_nothing_is_signed_before_a_second_machine_has_built_the_same_bytes() -> None:
    """The rebuild uses the recipe on its own checkout, and only then receives the first build."""
    build = _named_workflow("release-build.yml")["jobs"]
    first, second = build["build-and-verify"], build["reproduce"]
    assert build["attest"]["needs"] == ["build-and-verify", "reproduce"]
    again, rebuild = _step(second, "Build the package again")
    received, _ = _step(second, "Download staged release bundle")
    compared, compare = _step(second, "Compare the two builds")
    assert again < received < compared
    assert "python tools/build_release_payload.py --output rebuilt" in rebuild["run"]
    assert rebuild["env"] == _step(first, "Build sdist")[1]["env"]
    assert "compare_release_payloads.py release-bundle rebuilt" in compare["run"]
    assert "if" not in compare and not compare.get("continue-on-error")

    def setup(job: dict[str, Any], action: str) -> Any:
        return next(s["with"] for s in job["steps"] if str(s.get("uses", "")).startswith(action))

    for action in ("actions/checkout@", "actions/setup-python@", "actions/setup-node@"):
        assert setup(first, action) == setup(second, action), action


def test_the_release_accepts_only_files_its_own_build_signed() -> None:
    """The release job checks every attachment against the attached bundle before it publishes."""
    release = _named_workflow("release.yml")["jobs"]["release"]
    verified, verify = _step(release, "Verify the signature of every attachment")
    assert verified < _step(release, "Create GitHub Release")[0]
    assert "--bundle release-evidence/sc_neurocore-provenance.sigstore.json" in verify["run"]
    assert "/.github/workflows/release-build.yml" in verify["run"]
    assert verify["env"]["ATTACHMENTS"] == "${{ steps.bundle.outputs.files }}"


def test_the_pushed_image_is_signed_and_its_evidence_is_read_back() -> None:
    """Signature, provenance and bill of materials name the pushed digest and are found again."""
    job = _named_workflow("docker.yml")["jobs"]["build-push"]
    digest = "${{ steps.digest.outputs.digest }}"
    image = "${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}"
    order = [
        _step(job, name)[0]
        for name in (
            "Attest the pushed image",
            "Write the bill of materials of the pushed image",
            "Attest the bill of materials",
            "Install cosign",
            "Sign the pushed image and verify the signature",
            "Find the evidence among the referrers of the image",
        )
    ]
    assert order == sorted(order)
    written = _step(job, "Write the bill of materials of the pushed image")[1]["with"]
    attested = _step(job, "Attest the bill of materials")[1]["with"]
    assert written["image"] == f"{image}@{digest}"
    assert written["output-file"] == attested["sbom-path"]
    assert (attested["subject-name"], attested["subject-digest"]) == (image, digest)
    assert attested["push-to-registry"] is True
    signed = _step(job, "Sign the pushed image and verify the signature")[1]
    assert signed["env"] == {"IMAGE": f"{image}@{digest}"}
    assert signed["run"].index("cosign sign --yes") < signed["run"].index("cosign verify")
    assert "/.github/workflows/docker.yml@${GITHUB_REF}" in signed["run"]
    found = _step(job, "Find the evidence among the referrers of the image")[1]
    assert found["env"]["DIGEST"] == digest
    required = re.findall(r"--require (\w+)", found["run"])
    assert required == ["provenance", "sbom", "signature"]


def test_release_fuzz_subset_can_import_the_package() -> None:
    """The release sweep's fuzz subset imports the package, so the runtime lock is installed with it."""
    release = _named_workflow("release-build.yml")["jobs"]["build-and-verify"]
    tools = _step(release, "Install release security sweep tools")[1]["run"]
    assert "-r requirements/fuzz.txt -r requirements/runtime.txt" in tools


def test_container_build_context_holds_every_wheel_build_input() -> None:
    """Docker copies each source the wheel build hook packages, and does not ignore it.

    ``src/build_support.py`` refuses to build a wheel without the model reference pages and the
    conversion-benchmark sources; a context that drops them fails the image build.
    """
    root = _repo_root()
    hook = (root / "src" / "build_support.py").read_text("utf-8")
    benchmarks = re.findall(r'"((?:bench_|_)ann_to_snn_replay[a-z_]*\.py)"', hook)
    assert sorted(benchmarks) == [
        "_ann_to_snn_replay_measurement.py",
        "_ann_to_snn_replay_profiles.py",
        "bench_ann_to_snn_replay.py",
    ]
    assert '"docs" / "api" / "models"' in hook
    dockerfile = (root / "deploy" / "Dockerfile").read_text("utf-8")
    build_at = dockerfile.index("RUN python -m build --wheel")
    assert dockerfile.index("COPY docs/api/models/ ./docs/api/models/") < build_at
    copy_line = next(line for line in dockerfile.splitlines() if "./benchmarks/" in line)
    assert dockerfile.index(copy_line) < build_at
    ignore = [line.strip() for line in (root / ".dockerignore").read_text("utf-8").splitlines()]
    for kept in ["docs/api/models/", "docs/api/models/*.md"] + [
        f"benchmarks/{b}" for b in benchmarks
    ]:
        assert kept in copy_line or kept.startswith("docs/")
        assert ignore.index(f"!{kept}") > max(
            ignore.index("docs/"), ignore.index("*.md"), ignore.index("benchmarks/")
        )
    for name in benchmarks:
        assert (root / "benchmarks" / name).is_file()
    assert list((root / "docs" / "api" / "models").glob("*.md"))


def test_release_path_builds_resolve_only_the_committed_locks() -> None:
    """Every engine build and Rust tool install on a release path refuses to re-resolve its lock.

    Without ``--locked`` maturin and ``cargo install`` silently pick newer dependency versions than
    the committed lock, so a published wheel or a security tool could differ from what CI tested.
    """
    root = _repo_root()
    sources = [
        root / ".github" / "workflows" / name
        for name in ("publish.yml", "release.yml", "fuzz.yml", "security-scanners.yml")
    ] + [root / "deploy" / "Dockerfile"]
    commands = [
        (source.name, line.strip())
        for source in sources
        for line in source.read_text("utf-8").splitlines()
        if re.search(r"\bmaturin build\b|\bcargo install\b", line)
        and not line.lstrip().startswith("#")
    ]
    assert len(commands) >= 7, commands
    assert [command for command in commands if "--locked" not in command[1]] == []


def test_wheel_workflows_carry_no_step_for_the_untracked_windows_extension() -> None:
    """The Windows extension left the tree in February 2026, so no workflow deletes it any more.

    A fresh checkout cannot contain the file, and no earlier step of these jobs writes it; a step
    that removes it only suggests a tracked binary that the repository no longer has.
    """
    tracked = subprocess.run(
        ["git", "ls-files", "--", "bridge/sc_neurocore_engine/*.pyd"],
        cwd=_repo_root(),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert tracked == ""
    for name in ("publish.yml", "v3-wheels.yml", "v3-engine.yml"):
        text = (_repo_root() / ".github" / "workflows" / name).read_text("utf-8")
        assert "cp312-win_amd64.pyd" not in text, name


def _shares_a_cache(step: dict[str, Any]) -> bool:
    """Say whether one step of a release job can restore files that another run stored.

    Parameters
    ----------
    step : dict
        A step of a workflow job.

    Returns
    -------
    bool
        True for a cache action, for a ``cache`` input that names a package manager, and
        for the two setup actions that keep a cache unless they are told not to.
    """
    action = str(step.get("uses", "")).split("@")[0]
    inputs = step.get("with", {})
    if action.startswith("actions/cache") or "cache" in action.rsplit("/", 1)[-1]:
        return True
    if action == "actions/setup-go":
        return inputs.get("cache") is not False
    if action == "actions/setup-node":
        return "cache" in inputs or inputs.get("package-manager-cache") is not False
    return inputs.get("cache", False) is not False or bool(inputs.get("cache-from"))


@pytest.mark.parametrize("name", ["publish.yml", "release-build.yml", "release.yml", "docker.yml"])
def test_released_files_are_built_without_a_shared_cache(name: str) -> None:
    """No job that builds or publishes a released file restores what another run stored.

    Parameters
    ----------
    name : str
        Workflow that builds or publishes released files.
    """
    offenders = [
        f"{job_name}: {step['uses']}"
        for job_name, job in _named_workflow(name)["jobs"].items()
        for step in job.get("steps", [])
        if "uses" in step and _shares_a_cache(step)
    ]
    assert offenders == []


@pytest.mark.parametrize(
    ("step", "shared"),
    [
        ({"uses": "actions/setup-node@0", "with": {"node-version": "26.15.1"}}, True),
        ({"uses": "actions/setup-node@0", "with": {"cache": "npm"}}, True),
        ({"uses": "actions/setup-node@0", "with": {"package-manager-cache": False}}, False),
        ({"uses": "actions/setup-go@0", "with": {"go-version": "1.27.5"}}, True),
        ({"uses": "actions/setup-go@0", "with": {"cache": False}}, False),
        ({"uses": "actions/setup-python@0", "with": {"cache": "pip"}}, True),
        ({"uses": "actions/setup-python@0"}, False),
        ({"uses": "actions/cache/restore@0"}, True),
        ({"uses": "docker/build-push-action@0", "with": {"cache-from": "type=gha"}}, True),
    ],
)
def test_the_cache_scan_recognises_a_shared_cache(step: dict[str, Any], shared: bool) -> None:
    """The scan finds the stated and the automatic caches of the actions in use.

    Parameters
    ----------
    step : dict
        A workflow step.
    shared : bool
        Whether the step can restore files of another run.
    """
    assert _shares_a_cache(step) is shared

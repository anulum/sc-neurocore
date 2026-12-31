#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Complete native Go gate Python statement and branch union

set -eo pipefail

python - <<'PY_NATIVE_UNION'
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from tools.go_coverage_trace import union_config
root = Path.cwd()
inputs = Path(os.environ["RUNNER_TEMP"]) / "native-go-python-inputs"
output = Path(os.environ["RUNNER_TEMP"]) / "native-go-python-union"
config = union_config(root, output,
    (inputs / "linux/source-platform.json", inputs / "windows/source-platform.json"),
    frozenset({"linux", "win32"}))
with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
    stream.write("trace_written=true\n")
def command(label: str, argv: list[str], accepted: tuple[int, ...] = (0,)) -> None:
    """Retain each actual counter command's terminal without inventing a failed spawn."""
    directory = output / "commands" / label
    directory.mkdir(parents=True)
    started = time.monotonic()
    result: subprocess.CompletedProcess[str] | None = None
    operation_error: str | None = None
    try:
        result = subprocess.run(argv, capture_output=True, text=True, check=False)
    except BaseException as error:
        operation_error = repr(error)
        raise
    finally:
        with (directory / "receipt.json").open("x") as stream:
            stream.write(json.dumps({"argv": argv,
                "returncode": None if result is None else result.returncode,
                "stdout": None if result is None else result.stdout,
                "stderr": None if result is None else result.stderr,
                "operation_error": operation_error,
                "elapsed_seconds": time.monotonic() - started}, indent=2) + "\n")
    if result is None:
        raise RuntimeError("No actual counter process terminal was retained")
    print(result.stdout, end="")
    print(result.stderr, end="", file=sys.stderr)
    if result.returncode not in accepted:
        raise RuntimeError("Actual native gate Python counter command refused: " + label)
coverage = [sys.executable, "-I", "-B", "-m", "coverage"]
command("combine-real-platforms", coverage + ["combine", "--rcfile", str(config), "--keep",
    str(inputs / "linux"), str(inputs / "windows")])
before = output / "before-report-contracts.json"
# Status 2 is retained as a genuine provisional coverage refusal;
# this JSON is observational, never a passing counter fixture.
command("actual-provisional-report", coverage + ["json", "--rcfile", str(config),
    "-o", str(before)], accepted=(0, 2))
contracts = root / "tests/native_go_coverage_contracts"
command("actual-report-contracts", coverage + ["run", "--rcfile", str(config), "-m", "pytest",
    "-q", "-o", "addopts=", "-o", "pythonpath=", "-p", "no:cacheprovider",
    "--rootdir", str(contracts), "--confcutdir", str(contracts),
    "--basetemp", str(output / "pytest-tmp"), "--junitxml", str(output / "report-contracts.xml"),
    "--native-go-python-report", str(before), "--native-go-report-repository", str(root),
    str(contracts / "report_contract.py")])
command("append-report-contract-counters", coverage + ["combine", "--rcfile", str(config),
    "--append", "--keep", str(output)])
command("actual-final-report", coverage + ["json", "--rcfile", str(config),
    "-o", str(output / "python-source-coverage.json")], accepted=(0, 2))
command("require-every-own-statement-and-branch", coverage + ["report", "--rcfile", str(config),
    "--fail-under=100", "--show-missing"])
PY_NATIVE_UNION

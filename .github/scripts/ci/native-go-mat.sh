#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Complete native Go MAT statement gate

set -eo pipefail

python - <<'PY_GATE'
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tools.go_coverage_budget import derive_profile
from tools.go_coverage_trace import write_config
allocation = Path(os.environ["RUNNER_TEMP"])
# Explicit policy fractions, separate from observed host capacity.
profile = derive_profile(
    float(os.environ["SCN_NATIVE_GO_JOB_TIMEOUT_MINUTES"]) * 60,
    float(os.environ["SCN_NATIVE_GO_JOB_STARTED_EPOCH"]),
    allocation, runtime_fraction=1 / 4, stop_fraction=1 / 200,
)
output = allocation / "native-go-mat"
trace_config = write_config(Path.cwd(), allocation / "native-go-mat-python-linux")
compiler = shutil.which("go")
if compiler is None:
    raise RuntimeError("The same-job Go producer is unavailable")
argv = [sys.executable, "-I", "-B", "-m", "coverage", "run", "--rcfile", str(trace_config),
        "tools/go_mat_coverage.py",
        "--repository", str(Path.cwd()), "--output", str(output),
        "--go", str(Path(compiler).resolve(strict=True)),
        "--seconds", str(profile["seconds"]), "--jobs", str(profile["jobs"]),
        "--stop-seconds", str(profile["stop_seconds"]),
        "--python-coverage-config", str(trace_config)]
with (allocation / "native-go-mat-profile.json").open("x") as stream:
    stream.write(json.dumps({"profile": profile, "argv": argv,
                             "clock_origin_scope":
                                 "first owned test-job step before checkout/toolchains"},
                            indent=2) + "\n")
with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
    stream.write("profile_written=true\n")
started = time.monotonic()
terminal: dict[str, object] = {"returncode": None, "operation_error": None}
try:
    result = subprocess.run(argv, check=True)
    terminal["returncode"] = result.returncode
except subprocess.CalledProcessError as error:
    terminal["returncode"] = error.returncode
    terminal["operation_error"] = repr(error)
    raise
except BaseException as error:
    terminal["operation_error"] = repr(error)
    raise
finally:
    terminal["elapsed_seconds"] = time.monotonic() - started
    with (allocation / "native-go-mat-terminal.json").open("x") as stream:
        stream.write(json.dumps(terminal, indent=2) + "\n")
PY_GATE

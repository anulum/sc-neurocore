#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hosted step: Exercise actual native Go gate Windows refusal

set -eo pipefail

python - <<'PY_PLATFORM'
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from tools.go_coverage_trace import write_config
root = Path.cwd()
# Dedicated counter namespace, outside the SHD/package coverage tree.
allocation = Path(os.environ["RUNNER_TEMP"]).resolve() / "native-go-mat-python-windows"
config = write_config(root, allocation)
with Path(os.environ["GITHUB_OUTPUT"]).open("a") as stream:
    stream.write("trace_written=true\n")
started = time.monotonic()
result = None
error = None
argv = None
budget = {}
try:
    ceiling = int(os.environ["SCN_NATIVE_GO_PLATFORM_JOB_TIMEOUT_MINUTES"]) * 60
    reserve = int(os.environ["SCN_NATIVE_GO_PLATFORM_RESERVE_MINUTES"]) * 60
    elapsed = time.time() - int(os.environ["SCN_NATIVE_GO_PLATFORM_STARTED_MS"]) / 1000
    if not 0 < reserve < ceiling or elapsed < 0:
        raise RuntimeError("The actual job clock or governance reserve is invalid")
    seconds = math.floor(ceiling - reserve - elapsed)
    budget = {"governance_seconds": ceiling, "reserve_seconds": reserve,
              "actual_setup_elapsed_seconds": elapsed, "inner_seconds": seconds}
    if not 0 < seconds < ceiling:
        raise RuntimeError("No bounded Windows refusal budget remains after actual setup")
    compiler = shutil.which("go")
    if compiler is None:
        raise RuntimeError("The actual maintained Windows compiler input is unavailable")
    argv = [
        sys.executable, "-I", "-B", "-m", "coverage", "run", "--rcfile", str(config),
        "tests/native_go_coverage_platform.py", "--repository", str(root),
        "--allocation", str(allocation), "--go", str(Path(compiler).resolve(strict=True)),
        "--job-seconds", str(seconds), "--python-coverage-config", str(config),
    ]
    with (allocation / "platform.stdout.log").open("xb") as stdout, \
         (allocation / "platform.stderr.log").open("xb") as stderr:
        result = subprocess.run(argv, stdout=stdout, stderr=stderr,
                                timeout=seconds, check=False)
    if result.returncode != 0:
        raise RuntimeError("The actual native Go Windows refusal contract failed")
except BaseException as exception:
    error = repr(exception)
    raise
finally:
    with (allocation / "actual-enclosing-job-budget-and-terminal.json").open("x") as stream:
        json.dump({"repository": str(root), "platform": sys.platform,
                   "budget": budget, "argv": argv,
                   "returncode": None if result is None else result.returncode,
                   "operation_error": error,
                   "elapsed_seconds": time.monotonic() - started,
                   "Windows_backend_qualification": False}, stream, indent=2)
        stream.write("\n")
PY_PLATFORM

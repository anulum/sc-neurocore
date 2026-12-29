#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Install and check the two Studio release profiles

set -euo pipefail

if (( $# != 2 )); then
    printf 'Usage: %s CORE_WHEEL ENGINE_WHEEL\n' "$0" >&2
    exit 2
fi

core=$(realpath -e -- "$1")
engine=$(realpath -e -- "$2")
checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd -- "$checkout"
base=${RUNNER_TEMP:?}/installed/bin/python
cpu=$RUNNER_TEMP/installed-training/bin/python
root=$RUNNER_TEMP/installed-studio-browser

# A second invocation must never accept reports or packages from a previous run.
mkdir -- "$root" "$RUNNER_TEMP/installed-training"
mkdir -- "$root/base" "$root/cpu"
sha256sum -- "$core" "$engine" > "$root/wheel.sha256"
python -m venv "$RUNNER_TEMP/installed-training"
"$cpu" -m pip install --require-hashes --only-binary :all: \
    -r requirements/runtime.txt -r requirements/hub.txt -r requirements/ci-torch-cpu.txt
"$cpu" -m pip install --no-deps "$core" "$engine"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for profile in base cpu; do
    interpreter=$base
    if [[ $profile == cpu ]]; then
        interpreter=$cpu
    fi
    "$interpreter" -m pip check
    "$interpreter" -I tools/studio_installed_profile.py "$profile" "$core" "$engine" \
        > "$root/$profile/inventory.json"
    "$interpreter" -I tests/acceptance/studio_training_profile.py "$profile" \
        > "$root/$profile/worker.json"
done
"$base" -I tests/test_tools/test_studio_installed_profile.py "$RUNNER_TEMP" "$core" "$engine"
sha256sum --strict --check "$root/wheel.sha256"

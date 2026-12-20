#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verify codecs in the base wheel used for release.

set -euo pipefail

# Release callers always require Studio. Local wheel checks can run without POSIX jobs.
studio=(--studio)
if [[ ${1-} == --installed-only ]]; then
    studio=()
    shift
    printf '%s\n' 'Installed codecs only. This run does not qualify a release.' >&2
fi
if (( $# != 4 )); then
    printf 'Usage: %s [--installed-only] NATIVE_PYTHON BASE_WHEEL ENGINE_WHEEL REPORT_DIR\n' "$0" >&2
    exit 2
fi

checkout=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
native_python=$1
if [[ "$native_python" != /* || ! -x "$native_python" ]]; then
    printf 'NATIVE_PYTHON must be an absolute path to the installed environment interpreter.\n' >&2
    exit 2
fi
base_wheel=$(realpath -e -- "$2")
engine_wheel=$(realpath -e -- "$3")
mkdir -p -- "$4"
reports=$(realpath -e -- "$4")
if (( ${#studio[@]} == 0 )); then
    reports="$reports/installed-only"
    mkdir -- "$reports"
fi
consumer=$(mktemp -d "$reports/consumer.XXXXXXXX")
trap 'rm -rf -- "$consumer"' EXIT
cd -- "$consumer"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2
unset PYTHONPATH
acceptance="$checkout/tools/installed_codec_acceptance.py"
wire="$checkout/tools/installed_codec_wire.py"
reset="$checkout/tools/installed_codec_stream_reset.py"
simulation="$checkout/tools/installed_simulation_recording.py"

"$native_python" -I -B "$acceptance" --checkout "$checkout" --profile native \
    --base-wheel "$base_wheel" --engine-wheel "$engine_wheel" \
    --output "$reports/codecs-native.json"
"$native_python" -I -B "$wire" --checkout "$checkout" \
    --acceptance "$reports/codecs-native.json" --output "$reports/codecs-native-wire.json"
"$native_python" -I -B "$reset" --checkout "$checkout" \
    --acceptance "$reports/codecs-native.json" --output "$reports/codecs-native-reset.json"
"$native_python" -I -B "$simulation" --checkout "$checkout" --base-wheel "$base_wheel" --engine-wheel "$engine_wheel" \
    --acceptance "$reports/codecs-native.json" "${studio[@]}" --output "$reports/codecs-native-simulation.json"
"${native_python%/*}/sc-neurocore" codec inspect waveform --variant lossless \
    > "$reports/codecs-native-cli.json"
"$native_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender python --receiver rust \
  > "$reports/codecs-aer-python-rust.json"
"$native_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender rust --receiver python \
  > "$reports/codecs-aer-rust-python.json"
"$native_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender rust --receiver rust \
  > "$reports/codecs-aer-rust-rust.json"

"$native_python" -I -m venv "$consumer/python-only"
# Resolve the environment just created, including native Windows under Git Bash.
if [[ -x "$consumer/python-only/Scripts/python.exe" ]]; then
    base_python="$consumer/python-only/Scripts/python.exe"
else
    base_python="$consumer/python-only/bin/python"
fi
"$base_python" -m pip install --require-hashes -r "$checkout/requirements/runtime.txt"
"$base_python" -m pip install --no-deps "$base_wheel"
"$base_python" -I -B "$acceptance" --checkout "$checkout" --profile python \
    --base-wheel "$base_wheel" --output "$reports/codecs-python.json"
"$base_python" -I -B "$wire" --checkout "$checkout" \
    --acceptance "$reports/codecs-python.json" --output "$reports/codecs-python-wire.json"
"$base_python" -I -B "$reset" --checkout "$checkout" \
    --acceptance "$reports/codecs-python.json" --output "$reports/codecs-python-reset.json"
"$base_python" -I -B "$simulation" --checkout "$checkout" --base-wheel "$base_wheel" \
    --acceptance "$reports/codecs-python.json" --output "$reports/codecs-python-simulation.json"
"${base_python%/*}/sc-neurocore" codec inspect waveform --variant lossless \
    > "$reports/codecs-python-cli.json"
"$base_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender python --receiver python \
  > "$reports/codecs-aer-python-python.json"

check_discovery() {
    local interpreter=$1 profile=$2
    local launcher="${interpreter%/*}/sc-neurocore"
    local report="$reports/codecs-$profile-discovery.json"
    "$launcher" codec discover > "$consumer/catalogue.json"
    "$launcher" codec discover --probe > "$report"
    "$interpreter" -I -B - "$report" <<'PY'
import json
import sys
from dataclasses import asdict
from pathlib import Path

from sc_neurocore.spike_codec import list_codec_descriptors, probe_codec

catalogue = list_codec_descriptors()
expected = {"codecs": [asdict(item) for item in catalogue]}
assert len(catalogue) == 8
assert json.loads(Path("catalogue.json").read_bytes()) == json.loads(json.dumps(expected))
expected["availability"] = [
    asdict(probe_codec(item.name, variant.name))
    for item in catalogue for variant in item.variants
]
assert len(expected["availability"]) == 18
assert json.loads(Path(sys.argv[1]).read_bytes()) == json.loads(json.dumps(expected))
PY
}

paired_exchange() {
    "$1" -I -B - "$checkout" "$2" "$3" "$4" <<'PY'
import json
import sys
from pathlib import Path

import sc_neurocore
import scpn_neurocore

root = Path(sys.argv[1])
for module in (sc_neurocore, scpn_neurocore):
    package = Path(module.__file__).resolve()
    assert package.is_relative_to(Path(sys.prefix).resolve())
    assert not package.is_relative_to(root)
sys.path.insert(0, str(root))
from tests.scpn_wheel_exchange import paired_receipt

backend, action, folder = sys.argv[2:]
assert action in {"pack", "unpack"}
receipt = paired_receipt(Path(folder), backend, writing=action == "pack")
assert len(receipt) == 10
print(json.dumps(receipt, sort_keys=True))
PY
}

check_discovery "$base_python" python
check_discovery "$native_python" native
paired_exchange "$base_python" python pack paired-python > "$reports/codecs-paired-python.json"
paired_exchange "$native_python" rust unpack paired-python > "$reports/codecs-paired-python-rust.json"
paired_exchange "$native_python" rust pack paired-rust > "$reports/codecs-paired-rust.json"
paired_exchange "$base_python" python unpack paired-rust > "$reports/codecs-paired-rust-python.json"
cmp "$reports/codecs-paired-python.json" "$reports/codecs-paired-python-rust.json"
cmp "$reports/codecs-paired-rust.json" "$reports/codecs-paired-rust-python.json"
cmp "$reports/codecs-paired-python.json" "$reports/codecs-paired-rust.json"

if (( ${#studio[@]} )); then
    bash "$checkout/.github/scripts/accept-studio-dataset.sh" "$native_python" "$reports"
fi

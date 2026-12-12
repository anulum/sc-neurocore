#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verify codecs in the base wheel used for release.

set -euo pipefail

if (( $# != 4 )); then
    printf 'Usage: %s NATIVE_PYTHON BASE_WHEEL ENGINE_WHEEL REPORT_DIR\n' "$0" >&2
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
    --acceptance "$reports/codecs-native.json" --studio --output "$reports/codecs-native-simulation.json"
"${native_python%/*}/sc-neurocore" codec inspect waveform --variant lossless \
    > "$reports/codecs-native-cli.json"
"$native_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender python --receiver rust \
  > "$reports/codecs-aer-python-rust.json"
"$native_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender rust --receiver python \
  > "$reports/codecs-aer-rust-python.json"
"$native_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender rust --receiver rust \
  > "$reports/codecs-aer-rust-rust.json"

"$native_python" -I -m venv "$consumer/python-only"
base_python="$consumer/python-only/bin/python"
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
"$consumer/python-only/bin/sc-neurocore" codec inspect waveform --variant lossless \
    > "$reports/codecs-python-cli.json"
"$base_python" -I -B "$checkout/examples/simulation_aer_loopback.py" --sender python --receiver python \
  > "$reports/codecs-aer-python-python.json"

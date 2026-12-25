#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — ASIC flow driver

# Write the scripts of the ASIC flow for one design and run their steps with the real tools.
# The scripts come from sc_neurocore.asic_flow; docs/api/asic_flow.md describes each step.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
package="$(cd "$here/../.." && pwd)"

usage() {
    cat << 'TEXT'
Usage: run_asic_flow.sh [OPTION]... [STEP]...

Steps: synth (default), floorplan, pnr, sta, drc, lvs, gdsii, all, clean.
A step runs those before it.

  --target FILE     Verilog or SystemVerilog source; may be repeated
  --top MODULE      top module of these sources
  --process NAME    sky130 (default) or gf180mcu
  --clock-mhz MHZ   clock frequency, 100 by default
  --output DIR      folder for scripts and results, build/asic/MODULE by default

Without --target and --top, the design is the safety monitor of this package. PDK_ROOT
names the folder of the installed processes. PYTHON names the interpreter to use.
TEXT
}

die() {
    echo "run_asic_flow.sh: $*" >&2
    exit 2
}

targets=()
steps=()
top=""
process="sky130"
clock_mhz="100"
output=""
while [ $# -gt 0 ]; do
    case "$1" in
        --target | --top | --process | --clock-mhz | --output)
            [ $# -ge 2 ] || die "$1 needs a value"
            case "$1" in
                --target) targets+=("$2") ;;
                --top) top="$2" ;;
                --process) process="$2" ;;
                --clock-mhz) clock_mhz="$2" ;;
                --output) output="$2" ;;
            esac
            shift 2
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        synth | floorplan | pnr | sta | drc | lvs | gdsii | all | clean)
            steps+=("$1")
            shift
            ;;
        *) die "unknown option or step '$1'; --help lists them" ;;
    esac
done

if [ ${#targets[@]} -eq 0 ] && [ -z "$top" ]; then
    targets=("$package/hdl_gen/safety/safety_monitor.sv")
    top="neuro_safe_monitor"
fi
[ ${#targets[@]} -gt 0 ] || die "--top needs the sources of the design: --target FILE"
[ -n "$top" ] || die "--target needs the name of the top module: --top MODULE"
case "$process" in
    sky130 | gf180mcu) ;;
    *) die "--process is sky130 or gf180mcu, got '$process'" ;;
esac
[[ "$clock_mhz" =~ ^[0-9]*\.?[0-9]+$ && "$clock_mhz" =~ [1-9] ]] ||
    die "--clock-mhz needs a positive number, got '$clock_mhz'"
[ -n "${PDK_ROOT:-}" ] || die "PDK_ROOT does not name the folder of the installed processes"
[ ${#steps[@]} -gt 0 ] || steps=(synth)
output="${output:-build/asic/$top}"

"${PYTHON:-python3}" -P - "$package/.." "$output" "$process" "$top" "$clock_mhz" "${targets[@]}" << 'PROGRAM'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from sc_neurocore.asic_flow.asic_flow import DesignParams, generate_asic_flow_bundle

output, process, top, clock_mhz, *targets = sys.argv[2:]
sources = [Path(target).resolve() for target in targets]
if missing := [str(source) for source in sources if not source.is_file()]:
    sys.exit(f"run_asic_flow.sh: no such source: {', '.join(missing)}")
design = DesignParams(
    top_module=top,
    rtl_files=[str(source) for source in sources],
    target_frequency_mhz=float(clock_mhz),
)
generate_asic_flow_bundle(output, pdk_type=process, design=design)
PROGRAM

make -C "$output" "${steps[@]}"
echo "run_asic_flow.sh: the results are in $output"

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Yosys synthesis of one chosen HDL module for Xilinx 7-series

# Usage: MODULE=sc_lif_neuron yosys -c tools/yosys_synth.tcl
#
# Keep source selection, ROM preparation, timeout handling and cleanup
# identical to the command-line runner. Tcl propagates a failed child.
set mod sc_lif_neuron
if {[info exists ::env(MODULE)]} {
    set mod $::env(MODULE)
}
set runner [file join [file dirname [file normalize [info script]]] yosys_synth.py]
exec python3 $runner --module=$mod --markdown >@stdout 2>@stderr

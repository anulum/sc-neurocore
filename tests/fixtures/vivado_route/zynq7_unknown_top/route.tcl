# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Recorded Vivado route script; the bytes Vivado ran follow this header
set part [lindex $argv 0]
set top [lindex $argv 1]
set period [expr {1000.0 / [lindex $argv 2]}]
read_verilog -sv target.sv
synth_design -top $top -part $part -mode out_of_context -verilog_define SYNTHESIS=1
report_utilization -file vivado_synthesis.txt
set synth_info [open vivado_design.tsv w]
puts $synth_info "part	[get_property PART [current_design]]"
puts $synth_info "version	[version -short]"
close $synth_info
set port [get_ports -quiet clk]
if {[llength $port]} {create_clock -name design_clk -period $period $port}
opt_design
place_design
route_design
report_utilization -file vivado_utilization.txt
report_route_status -file vivado_route.txt
set route_info [open vivado_timing.tsv w]
puts $route_info "fully_routed	[report_route_status -boolean_check ROUTED_FULLY]"
set clock [get_clocks -quiet design_clk]
if {[llength $clock]} {
    set paths [get_timing_paths -quiet -setup -from $clock -to $clock -max_paths 1]
    if {[llength $paths]} {
        set path [lindex $paths 0]
        puts $route_info "slack_ns	[get_property SLACK $path]"
        puts $route_info "requirement_ns	[get_property REQUIREMENT $path]"
    }
}
close $route_info

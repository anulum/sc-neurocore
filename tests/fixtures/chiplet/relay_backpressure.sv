// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Stall the receiving clock while the middle die relays spikes.
`timescale 1ps/1ps
module tb;
reg local_v=0;wire local_r;reg rst_n=1,stim=0,sink=0;
reg [9:0] tag=0;
reg [2:0] running=7;
reg clk0=0,clk1=0,clk2=0;
wire ready,valid0,valid1,valid2;
wire [9:0] id0,id1,id2;
wire signed [15:0] weight0,weight1,weight2;
always #2500 if(running[0]) clk0=~clk0;
always #4000 if(running[1]) clk1=~clk1;
always #6250 if(running[2]) clk2=~clk2;
sc_chiplet_top dut(.rst_n(rst_n),
    .clk_die_0(clk0),
    .die_0_spike_valid(stim),
    .die_0_spike_ready(ready),
    .die_0_spike_id(tag),
    .die_0_out_ready(1'b1),
    .die_0_out_valid(valid0),
    .die_0_out_id(id0),
    .die_0_out_weight(weight0),
    .clk_die_1(clk1),
    .die_1_spike_valid(local_v),
    .die_1_spike_ready(local_r),
    .die_1_spike_id(10'd5),
    .die_1_out_ready(1'b1),
    .die_1_out_valid(valid1),
    .die_1_out_id(id1),
    .die_1_out_weight(weight1),
    .clk_die_2(clk2),
    .die_2_spike_valid(1'b0),
    .die_2_spike_ready(),
    .die_2_spike_id(tag),
    .die_2_out_ready(sink),
    .die_2_out_valid(valid2),
    .die_2_out_id(id2),
    .die_2_out_weight(weight2));
integer i, received=0, overlap=0;
reg blocked=0, router_blocked=0, inbound_blocked=0;
reg [63:0] word, inbound_word;
reg [29:0] event_word;
wire [29:0] current_event = {dut.die_1_inst.router_ev_dest, dut.die_1_inst.router_ev_weight};

always @(posedge clk1) if (dut.rst_n_die_1) begin
    if (blocked && (dut.link_1_2_tvalid !== 1 || dut.link_1_2_tdata !== word))
        $fatal(1, "stalled relay packet changed");
    if (router_blocked && (dut.die_1_inst.router_ev_valid !== 1 || current_event !== event_word))
        $fatal(1, "stalled router event changed");
    if (inbound_blocked && (dut.link_0_1_rx_tvalid !== 1 || dut.link_0_1_rx_tdata !== inbound_word))
        $fatal(1, "stalled bridge input changed");
    blocked <= dut.link_1_2_tvalid && !dut.link_1_2_tready;
    router_blocked <= dut.die_1_inst.router_ev_valid && !dut.die_1_inst.router_ev_ready;
    inbound_blocked <= dut.link_0_1_rx_tvalid && !dut.link_0_1_rx_tready;
    word <= dut.link_1_2_tdata;
    event_word <= current_event;
    inbound_word <= dut.link_0_1_rx_tdata;
    if (blocked && router_blocked && inbound_blocked) overlap = overlap + 1;
    if (valid1 === 1) $fatal(1, "unexpected local delivery");
end

always @(posedge clk2) if (valid2 && sink) begin
    if (received < 9) begin
        if (id2 !== received || $signed(weight2) !== -102-received)
            $fatal(1, "transit order or weight");
    end else if (received != 9 || id2 !== 19 || weight2 !== 127)
        $fatal(1, "unexpected local packet");
    received = received + 1;
end

initial begin
    #101 rst_n=0;
    #60000 rst_n=1;
    repeat(6) @(negedge clk2);
    running[2]=0;
    // Eight packets fill the FIFO. The ninth must wait at the relay.
    for(i=0;i<9;i=i+1) begin
        @(negedge clk0);tag=i;stim=1;
        @(posedge clk0);while(ready!==1) @(posedge clk0);
        @(negedge clk0);stim=0;
        repeat(10) @(posedge clk0);
    end
    wait(dut.link_1_2_tvalid===1 && dut.link_1_2_tready===0);
    repeat(3) @(posedge clk1);
    @(negedge clk1);local_v=1;
    @(posedge clk1);while(local_r!==1) @(posedge clk1);
    @(negedge clk1);local_v=0;
    repeat(16) @(posedge clk1);
    @(negedge clk1);#131 running[2]=1;sink=1;
    repeat(180) @(posedge clk2);
    if (received!=10 || overlap<3) $fatal(1,"missing delivery or contention");
    $display("RELAY_PASS");
    $finish;
end
initial #15000000 $fatal(1,"timeout");
endmodule

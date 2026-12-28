// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Chiplet output arbitration
// This fixture isolates the arbiter by driving the local router output directly.
`timescale 1ns/1ps
module tb;
reg clk=0, rst=1;
reg [2:0] take;
reg [3:0] dst[0:2];
wire [2:0] offered, consumed;
wire [63:0] data[0:2];
wire [9:0] nid;
wire [15:0] wt;
wire local_v=dst[0]!=3;
wire [13:0] local_dest={dst[0],10'd10};
assign data[0]={38'd0,wt,nid};
sc_chiplet_die_0 dut(.clk(clk),.rst_n(rst),
.local_spike_valid(1'b0),.local_spike_id(10'd0),
.local_out_valid(offered[0]),.local_out_ready(take[0]),.local_out_id(nid),.local_out_weight(wt),
.link_in_1_tvalid(dst[1]!=3),.link_in_1_tdata({34'd0,dst[1],16'hfffe,10'd11}),.link_in_1_tready(consumed[1]),
.link_in_2_tvalid(dst[2]!=3),.link_in_2_tdata({34'd0,dst[2],16'hfffd,10'd12}),.link_in_2_tready(consumed[2]),
.link_out_1_tvalid(offered[1]),.link_out_1_tdata(data[1]),.link_out_1_tready(take[1]),
.link_out_2_tvalid(offered[2]),.link_out_2_tdata(data[2]),.link_out_2_tready(take[2]));
assign consumed[0]=dut.router_ev_ready;
integer first[0:2], winner[0:2];
integer i,j,m,q,retained;
integer changed[0:2],free_while_held=0,reset_checks=0,cases=0,local_first=0;
reg [2:0] expect_debit;
reg [63:0] expected;
task tick;
 begin #1 clk=1; #1 clk=0; end
endtask
// First offer (0), rival arrival (1), drain (3), first offer after reset (2).
task observe(input integer stage);
 integer a,b,sel;
 begin
  #1;
  expect_debit=0;
  for(b=0;b<3;b=b+1) begin
   sel=-1;
   for(a=2;a>=0;a=a-1) if(dst[a]==b) sel=a;
   if(stage==0) first[b]=sel;
   if(stage==1 && first[b]>=0) begin
    if(first[b]==0) local_first=local_first+1;
    if(retained) sel=first[b];
    if(sel!=first[b]) changed[b]=changed[b]+1;
   end
   if(stage==3 && retained && winner[b]>=0 && !m[b]) sel=winner[b];
   winner[b]=sel;
   if(offered[b] !== (sel>=0)) $fatal(1,"valid %d %d",stage,b);
   if(sel>=0) begin
    expected=b;
    expected=(expected<<26)|((65535-sel)<<10)|(10+sel);
    if(data[b]!==expected) $fatal(1,"word %d %d %h %h",stage,b,data[b],expected);
    if(take[b]) expect_debit[sel]=1;
   end
  end
  if(consumed!==expect_debit) $fatal(1,"debit %b %b",consumed,expect_debit);
 end
endtask
initial begin
 if(!$value$plusargs("RETAIN=%d",retained)) $fatal;
 // Drive the arbiter boundary so the local router has independently timed arrivals.
 force dut.router_ev_valid=local_v;
 force dut.router_ev_dest=local_dest;
 force dut.router_ev_weight=16'hffff;
 for(i=0;i<3;i=i+1) changed[i]=0;
 for(i=0;i<343;i=i+1) for(m=0;m<8;m=m+1) begin
  // Per source, three existing destinations or four choices after an idle cycle.
  rst=0;take=0;q=i;
  for(j=0;j<3;j=j+1) begin
   dst[j]=q%7<3?q%7:3;q=q/7;
  end
  tick;rst=1;observe(0);tick;
  q=i;take=m;
  for(j=0;j<3;j=j+1) begin
   if(dst[j]==3) dst[j]=q%7-3;q=q/7;
  end
  observe(1);
  if((offered & take)!=0 && (offered & ~take)!=0) free_while_held=free_while_held+1;
  tick;
  for(j=0;j<3;j=j+1) if(expect_debit[j]) dst[j]=3;
  take=7;
  observe(3);tick;rst=0;#1;rst=1;
  // Establish a lower-priority transit reservation, reset without a clock, then change source.
  dst[0]=3;dst[1]=3;dst[2]=i%3;take=0;
  observe(0);tick;
  rst=0;#1;dst[2]=3;dst[0]=i%3;take=7;#1;rst=1;
  observe(2);tick;rst=0;#1;rst=1;
  reset_checks=reset_checks+1;
  cases=cases+1;
 end
 $display("%0d %0d %0d %0d %0d %0d %0d %0d",retained,cases,changed[0],changed[1],changed[2],free_while_held,local_first,reset_checks);
 $finish;
end
endmodule

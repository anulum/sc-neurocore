// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Formal verification harness for sc_shd_event_axi

`default_nettype none

module sc_shd_event_axi_formal (
    input wire        clk,
    input wire        rst_n,
    input wire [8:0]  S_AXI_AWADDR,
    input wire [2:0]  S_AXI_AWPROT,
    input wire        S_AXI_AWVALID,
    input wire [31:0] S_AXI_WDATA,
    input wire [3:0]  S_AXI_WSTRB,
    input wire        S_AXI_WVALID,
    input wire        S_AXI_BREADY,
    input wire [8:0]  S_AXI_ARADDR,
    input wire [2:0]  S_AXI_ARPROT,
    input wire        S_AXI_ARVALID,
    input wire        S_AXI_RREADY
);
    wire        S_AXI_AWREADY;
    wire        S_AXI_WREADY;
    wire [1:0]  S_AXI_BRESP;
    wire        S_AXI_BVALID;
    wire        S_AXI_ARREADY;
    wire [31:0] S_AXI_RDATA;
    wire [1:0]  S_AXI_RRESP;
    wire        S_AXI_RVALID;

    wire [3:0]   f_core_state;
    // LOAD_WORDS of the wrapper under proof; sc_shd_event_axi.sby sets the same value by chparam.
    localparam [31:0] F_LOAD_WORDS = 32'd2;

`ifdef COMPLETION
    wire f_core_done, f_core_done_d, f_done_sticky, f_rd_en;
    wire [8:0] f_axi_araddr;
`endif
    wire         f_core_busy;
    wire         f_core_error;
    wire         f_core_frame_ready;
    wire         f_sealed;
    wire         f_crc_mismatch;
    wire         f_count_short;
    wire         f_refused_busy;
    wire         f_refused_range;
    wire         f_commit_refused;
    wire         f_start_r;
    wire         f_frame_valid_r;
    wire         f_load_we_r;
    wire [2:0]   f_load_commit_sel;
    wire [6:0]   f_load_commit_grp;
    wire [7:0]   f_load_commit_addr;
    wire [15:0]  f_core_t_orig;
    wire [31:0]  f_load_count;
    wire [31:0]  f_load_crc32;
    wire [31:0]  f_expected_crc32;
    wire [31:0]  f_crc_state;
    wire [559:0] f_frame_buf;
    wire [8:0]   f_axi_awaddr;
    wire         f_wr_en;
    wire         f_wr_aligned;
    wire         f_is_ctrl_w;
    wire         f_start_req;
    wire         f_start_admissible;
    wire         f_loader_busy_err;
    wire         f_loader_range_err;
    wire         f_commit_err;

    // Exposed internal wires are added to sc_shd_event_axi as output ports by
    // Yosys `expose` prior to elaborating sc_shd_event_axi_formal, and verified
    // driver-complete by `check -assert`.
    sc_shd_event_axi uut (
        .S_AXI_ACLK      (clk),
        .S_AXI_ARESETN   (rst_n),
        .S_AXI_AWADDR    (S_AXI_AWADDR),
        .S_AXI_AWPROT    (S_AXI_AWPROT),
        .S_AXI_AWVALID   (S_AXI_AWVALID),
        .S_AXI_AWREADY   (S_AXI_AWREADY),
        .S_AXI_WDATA     (S_AXI_WDATA),
        .S_AXI_WSTRB     (S_AXI_WSTRB),
        .S_AXI_WVALID    (S_AXI_WVALID),
        .S_AXI_WREADY    (S_AXI_WREADY),
        .S_AXI_BRESP     (S_AXI_BRESP),
        .S_AXI_BVALID    (S_AXI_BVALID),
        .S_AXI_BREADY    (S_AXI_BREADY),
        .S_AXI_ARADDR    (S_AXI_ARADDR),
        .S_AXI_ARPROT    (S_AXI_ARPROT),
        .S_AXI_ARVALID   (S_AXI_ARVALID),
        .S_AXI_ARREADY   (S_AXI_ARREADY),
        .S_AXI_RDATA     (S_AXI_RDATA),
        .S_AXI_RRESP     (S_AXI_RRESP),
        .S_AXI_RVALID    (S_AXI_RVALID),
        .S_AXI_RREADY    (S_AXI_RREADY),
        .sealed          (f_sealed),
        .crc_mismatch    (f_crc_mismatch),
        .count_short     (f_count_short),
        .refused_busy    (f_refused_busy),
        .refused_range   (f_refused_range),
        .commit_refused  (f_commit_refused),
        .start_r         (f_start_r),
        .frame_valid_r   (f_frame_valid_r),
        .load_we_r       (f_load_we_r),
        .load_commit_sel (f_load_commit_sel),
        .load_commit_grp (f_load_commit_grp),
        .load_commit_addr(f_load_commit_addr),
        .core_t_orig     (f_core_t_orig),
        .load_count      (f_load_count),
        .load_crc32      (f_load_crc32),
        .expected_crc32  (f_expected_crc32),
        .crc_state       (f_crc_state),
        .frame_buf       (f_frame_buf),
`ifdef COMPLETION
        .core_done (f_core_done),
        .core_done_d (f_core_done_d),
        .done_sticky (f_done_sticky),
        .rd_en (f_rd_en),
        .axi_araddr (f_axi_araddr),
`endif
        .core_busy       (f_core_busy),
        .core_error      (f_core_error),
        .core_frame_ready(f_core_frame_ready),
        .axi_awaddr      (f_axi_awaddr),
        .wr_en           (f_wr_en),
        .wr_aligned      (f_wr_aligned),
        .is_ctrl_w       (f_is_ctrl_w),
        .start_req       (f_start_req),
        .start_admissible(f_start_admissible),
        .loader_busy_err (f_loader_busy_err),
        .loader_range_err(f_loader_range_err),
`ifdef COMPLETION
        .commit_err      (f_commit_err)
`else
        .commit_err      (f_commit_err),
        .\u_core.state   (f_core_state)
`endif
    );

`ifdef FORMAL
    reg past_valid = 1'b0;
    always @(posedge clk) begin
        if (!past_valid)
            assume(!rst_n);
        past_valid <= 1'b1;
    end

    // Standard AXI4-Lite master stability assumptions while VALID && !READY:
    always @(posedge clk) begin
        if (past_valid && $past(rst_n) && rst_n) begin
            if ($past(S_AXI_AWVALID && !S_AXI_AWREADY)) begin
                assume(S_AXI_AWVALID);
                assume($stable(S_AXI_AWADDR));
                assume($stable(S_AXI_AWPROT));
            end
            if ($past(S_AXI_WVALID && !S_AXI_WREADY)) begin
                assume(S_AXI_WVALID);
                assume($stable(S_AXI_WDATA));
                assume($stable(S_AXI_WSTRB));
            end
            if ($past(S_AXI_ARVALID && !S_AXI_ARREADY)) begin
                assume(S_AXI_ARVALID);
                assume($stable(S_AXI_ARADDR));
                assume($stable(S_AXI_ARPROT));
            end
        end
    end

`ifdef COMPLETION
    // Abstract the core and load qualification. A gated core
    // may hold done high while idle. The bus and status registers are real.
    wire rise = f_core_done && !f_core_done_d;
    wire busy = f_start_r || f_core_busy;
    wire ctrl_read = f_rd_en && f_axi_araddr[8:2] == 0;
    reg started = 0;
    always @(posedge clk) begin
        if (!rst_n) started <= 0;
        else if (f_start_r) started <= 1;
    end
    always @(posedge clk) begin
        if (past_valid) begin
            if (!$past(rst_n)) begin
                assume(!f_core_busy && !f_core_done);
                assert(!busy && !f_done_sticky && !S_AXI_RVALID);
                cover($past(started && rise));
                cover($past(started && f_core_busy));
            end else begin
                if ($past(f_start_r))
                    assume(f_core_busy && !f_core_done);
                else if ($past(f_core_busy))
                    assume(f_core_busy != f_core_done);
                else
                    assume(!f_core_busy && (!f_core_done || $past(f_core_done)));

                if ($past(busy))
                    assert(busy || rise);
                if (f_start_r)
                    assert(!f_done_sticky && !rise);
                else if ($past(rise))
                    assert(f_done_sticky);

                // A simultaneous read observes the preceding request.
                // The next read after restart belongs to the new request.
                if ($past(ctrl_read)) begin
                    assert(S_AXI_RVALID);
                    assert(S_AXI_RDATA[1] == $past(busy));
                    assert(S_AXI_RDATA[2] == $past(f_done_sticky || rise));
                    if ($past(busy || rise))
                        assert(|S_AXI_RDATA[2:1]);
                    if ($past(f_start_r))
                        assert(S_AXI_RDATA[2:1] == 2'b01);
                    cover($past(rise) && S_AXI_RDATA[2]);
                    cover($past(rise) && f_start_r && !f_done_sticky);
                end
            end
        end
    end
`else
    // Core FSM reachable-state strengthening invariants for unbounded induction:
    always @(posedge clk) begin
        if (rst_n) begin
            assert(f_core_state <= 4'd11);
            assert((f_core_state == 4'd0) == !f_core_busy);
            assert(!f_core_error);
            if (S_AXI_AWREADY || S_AXI_WREADY)
                assert(!S_AXI_BVALID && !f_start_r && !f_frame_valid_r && !f_load_we_r);
        end
    end

    // 1. Reset clears seal, pulses, sticky flags, and AXI handshakes.
    always @(posedge clk) begin
        if (past_valid && !$past(rst_n)) begin
            assert(!f_sealed);
            assert(!f_count_short);
            assert(f_load_count == 32'd0);
            assert(f_load_crc32 == 32'd0);
            assert(!f_start_r);
            assert(!f_frame_valid_r);
            assert(!f_load_we_r);
            assert(!f_commit_refused);
            assert(!f_refused_busy);
            assert(!f_refused_range);
            assert(!S_AXI_AWREADY);
            assert(!S_AXI_WREADY);
            assert(!S_AXI_BVALID);
            assert(!S_AXI_ARREADY);
            assert(!S_AXI_RVALID);
        end
    end

    // 2. Seal invariant: sealed implies a complete load (load_count == LOAD_WORDS, set to
    //    F_LOAD_WORDS by chparam in sc_shd_event_axi.sby) and load_crc32 == expected_crc32.
    always @(posedge clk) begin
        if (rst_n && f_sealed) begin
            assert(f_load_count == F_LOAD_WORDS);
            assert(f_load_crc32 == f_expected_crc32);
        end
    end

    // 3. Start admission invariants:
    //    - never started unsealed;
    //    - never started with t_orig outside [1, 1024];
    //    - never started while core_busy or alongside load_we.
    always @(posedge clk) begin
        if (rst_n && f_start_r) begin
            assert(f_sealed);
            assert(f_load_count == F_LOAD_WORDS);
            assert(f_load_crc32 == f_expected_crc32);
            assert(f_core_t_orig >= 16'd1);
            assert(f_core_t_orig <= 16'd1024);
            assert(!f_core_busy);
            assert(!f_load_we_r);
        end
    end

    // 4. Stepping protocol invariant: frame_valid is pulsed only while frame_ready.
    always @(posedge clk) begin
        if (rst_n && f_frame_valid_r) begin
            assert(f_core_frame_ready);
            assert(!f_start_r);
        end
    end

    // 5. Loader write-enable invariant: load_we pulses only while core is idle and
    //    always carries an in-range committed target (sc_shd_event_p.v:56-62, 97-102, 167-178).
    always @(posedge clk) begin
        if (rst_n && f_load_we_r) begin
            assert(!f_core_busy);
            assert(!f_start_r);
            assert(!f_sealed);
            assert(
                ((f_load_commit_sel == 3'd0) && (f_load_commit_grp < 7'd16) && (f_load_commit_addr < 8'd140)) ||
                ((f_load_commit_sel == 3'd1) && (f_load_commit_grp < 7'd16) && (f_load_commit_addr < 8'd128)) ||
                ((f_load_commit_sel == 3'd2) && (f_load_commit_grp < 7'd3)  && (f_load_commit_addr < 8'd128)) ||
                ((f_load_commit_sel == 3'd3) && (f_load_commit_grp == 7'd0) && (f_load_commit_addr < 8'd140)) ||
                ((f_load_commit_sel == 3'd4) && (f_load_commit_grp == 7'd0) && (f_load_commit_addr < 8'd128))
            );
        end
    end

    // 6. Single-cycle pulse invariants for start, frame_valid, and load_we,
    //    plus frame_buf zeroing immediately after frame_valid.
    always @(posedge clk) begin
        if (past_valid && $past(rst_n) && rst_n) begin
            if ($past(f_start_r))
                assert(!f_start_r);
            if ($past(f_frame_valid_r)) begin
                assert(!f_frame_valid_r);
                assert(f_frame_buf == 560'd0);
            end
            if ($past(f_load_we_r))
                assert(!f_load_we_r);
        end
    end

    // 7. Negative-path response invariants:
    //    - completed write to reserved scale offsets 0x08, 0x0C, 0x10 returns SLVERR;
    //    - unsealed or out-of-range CTRL.start returns SLVERR without starting;
    //    - loader write while busy returns SLVERR, sets refused_busy, and keeps state;
    //    - out-of-range LOAD_WDATA_HI commit returns SLVERR, sets refused_range,
    //      clears sealed, suppresses load_we, and preserves count and CRC;
    //    - SPIKE_COMMIT while !status_frame_ready returns SLVERR, sets commit_refused,
    //      and leaves frame_buf unchanged.
    always @(posedge clk) begin
        if (past_valid && $past(rst_n) && rst_n && $past(f_wr_en)) begin
            if ($past((f_axi_awaddr[8:2] == 7'h02) || (f_axi_awaddr[8:2] == 7'h03) || (f_axi_awaddr[8:2] == 7'h04))) begin
                assert(S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
            end
            if ($past(f_wr_aligned && f_is_ctrl_w && f_start_req && !f_start_admissible)) begin
                assert(S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
                assert(!f_start_r);
            end
            if ($past(f_wr_aligned && f_loader_busy_err)) begin
                assert(S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
                assert(f_refused_busy);
                assert(!f_load_we_r);
                assert(f_sealed == $past(f_sealed));
                assert(f_load_count == $past(f_load_count));
                assert(f_crc_state == $past(f_crc_state));
            end
            if ($past(f_wr_aligned && f_loader_range_err)) begin
                assert(S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
                assert(f_refused_range);
                assert(!f_load_we_r);
                assert(!f_sealed);
                assert(f_load_count == $past(f_load_count));
                assert(f_crc_state == $past(f_crc_state));
            end
            if ($past(f_wr_aligned && f_commit_err)) begin
                assert(S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
                assert(f_commit_refused);
                assert(!f_frame_valid_r);
                if (!$past(f_frame_valid_r))
                    assert(f_frame_buf == $past(f_frame_buf));
            end
        end
    end

    // 8. An accepted start begins with an empty frame store: words written before it belong
    //    to no frame of the new run.
    always @(posedge clk) begin
        if (rst_n && f_start_r)
            assert(f_frame_buf == 560'd0);
    end

    // 9. A write with no active byte lane changes nothing and starts nothing, whatever the
    //    core does. Offsets that take writes answer OKAY, all others SLVERR.
    wire       f_no_lanes = f_wr_en && (S_AXI_WSTRB == 4'd0);
    wire [6:0] f_wr_word  = f_axi_awaddr[8:2];
    wire       f_writable = f_wr_aligned &&
                            ((f_wr_word <= 7'h01) ||
                             ((f_wr_word >= 7'h05) && (f_wr_word <= 7'h0A)) ||
                             ((f_wr_word >= 7'h24) && (f_wr_word <= 7'h27)) ||
                             (f_wr_word == 7'h2A) ||
                             ((f_wr_word >= 7'h2E) && (f_wr_word <= 7'h3F)));
    always @(posedge clk) begin
        if (past_valid && $past(rst_n) && rst_n && $past(f_no_lanes)) begin
            assert(S_AXI_BVALID);
            assert(S_AXI_BRESP == ($past(f_writable) ? 2'b00 : 2'b10));
            assert(!f_start_r);
            assert(!f_frame_valid_r);
            assert(!f_load_we_r);
            assert(f_core_t_orig == $past(f_core_t_orig));
            assert(f_frame_buf == $past(f_frame_buf));
            assert(f_sealed == $past(f_sealed));
            assert(f_load_count == $past(f_load_count));
            assert(f_crc_state == $past(f_crc_state));
            assert(f_expected_crc32 == $past(f_expected_crc32));
            assert(f_crc_mismatch == $past(f_crc_mismatch));
            assert(f_count_short == $past(f_count_short));
            assert(f_commit_refused == $past(f_commit_refused));
            assert(f_refused_busy == $past(f_refused_busy));
            assert(f_refused_range == $past(f_refused_range));
        end
    end

    // 10. Cover witnesses:
    //    - full integrity-checked load -> seal -> start -> frame_ready -> commit;
    //    - CRC mismatch refusal on seal;
    //    - refused loader write while busy;
    //    - refused out-of-range LOAD_WDATA_HI commit;
    //    - refused SPIKE_COMMIT while !frame_ready;
    //    - an accepted start with frame words written before it;
    //    - a write without byte lanes to SPIKE_COMMIT while a frame could be committed.
    always @(posedge clk) begin
        if (past_valid && rst_n) begin
            cover(f_start_r && ($past(f_frame_buf) != 560'd0));
            cover(f_no_lanes && (f_wr_word == 7'h0A) && f_core_frame_ready && !f_frame_valid_r && !f_start_r);
            cover(f_sealed && f_frame_valid_r && f_core_frame_ready);
            cover(f_crc_mismatch && !f_sealed);
            cover(f_count_short && !f_sealed && (f_load_crc32 == f_expected_crc32));
            cover(f_refused_busy && S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
            cover(f_refused_range && S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
            cover(f_commit_refused && S_AXI_BVALID && (S_AXI_BRESP == 2'b10));
        end
    end
`endif
`endif
endmodule
`default_nettype wire

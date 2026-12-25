// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Properties of the asynchronous FIFO for any two clocks

// The solver moves both clocks as it likes: any ratio, any phase, edges that meet. It proves
// each property for runs of every length. A register that samples a pointer while the
// pointer changes takes the old or the new value. The Gray code makes this complete for
// settled signals, because only one bit changes. Metastability is not part of the model.
module async_fifo_formal #(
    parameter DEPTH_LOG2 = 2,  // 1 to 3
    parameter DATA_WIDTH = 2
) (
    input wire                  wr_clk,
    input wire                  rd_clk,
    input wire                  rst,
    input wire                  wr_en,
    input wire                  rd_en,
    input wire [DATA_WIDTH-1:0] wr_data
);
    localparam WIDTH = DEPTH_LOG2 + 1;
    localparam DEPTH = 1 << DEPTH_LOG2;

    // The chiplet bridge asserts both resets together. Each die releases its own.
`ifdef SYNC_RELEASE
    wire wr_live, rd_live;
    sc_sync_2ff ws(.clk_dst(wr_clk), .rst_dst(rst), .data_in(1'b1), .data_out(wr_live));
    sc_sync_2ff rs(.clk_dst(rd_clk), .rst_dst(rst), .data_in(1'b1), .data_out(rd_live));
    wire wr_reset = !wr_live;
    wire rd_reset = !rd_live;
    (* hierconn *) wire [1:0] \ws.sync_ff , \rs.sync_ff ;
`else
    wire wr_reset = rst, rd_reset = rst;
`endif
    wire full, empty;
    wire [DATA_WIDTH-1:0] rd_data;
    sc_async_fifo #(.DATA_WIDTH(DATA_WIDTH), .DEPTH_LOG2(DEPTH_LOG2)) dut (
        .wr_clk(wr_clk), .wr_rst(wr_reset), .wr_data(wr_data), .wr_en(wr_en), .wr_full(full),
        .rd_clk(rd_clk), .rd_rst(rd_reset), .rd_data(rd_data), .rd_en(rd_en), .rd_empty(empty)
    );

    // Registers inside the FIFO: Yosys joins a wire with this attribute to the net of its name.
    (* hierconn *) wire [WIDTH-1:0] \dut.wr_ptr_bin , \dut.rd_ptr_bin ;
    (* hierconn *) wire [WIDTH-1:0] \dut.wr_ptr_gray , \dut.rd_ptr_gray ;
    (* hierconn *) wire [WIDTH-1:0] \dut.wr_ptr_gray_rd[0] , \dut.wr_ptr_gray_rd[1] ;
    (* hierconn *) wire [WIDTH-1:0] \dut.rd_ptr_gray_wr[0] , \dut.rd_ptr_gray_wr[1] ;
    (* hierconn *) wire [DATA_WIDTH-1:0] \dut.mem[0] , \dut.mem[1] , \dut.mem[2] , \dut.mem[3] ;
    (* hierconn *) wire [DATA_WIDTH-1:0] \dut.mem[4] , \dut.mem[5] , \dut.mem[6] , \dut.mem[7] ;

    function [WIDTH-1:0] number(input [WIDTH-1:0] code);
        integer k;
        for (k = 0; k < WIDTH; k = k + 1) number[k] = ^(code >> k);
    endfunction

    // The pointers as numbers: at their source, and in both stages of the other clock
    wire [WIDTH-1:0] written   = \dut.wr_ptr_bin ;
    wire [WIDTH-1:0] written_1 = number(\dut.wr_ptr_gray_rd[0] );
    wire [WIDTH-1:0] written_2 = number(\dut.wr_ptr_gray_rd[1] );
    wire [WIDTH-1:0] read      = \dut.rd_ptr_bin ;
    wire [WIDTH-1:0] read_1    = number(\dut.rd_ptr_gray_wr[0] );
    wire [WIDTH-1:0] read_2    = number(\dut.rd_ptr_gray_wr[1] );
    wire [WIDTH-1:0] stored    = written - read;

    // The way from the oldest view of the read pointer up to the write pointer, in five steps
    wire [WIDTH-1:0] step_1 = read_1 - read_2, step_2 = read - read_1;
    wire [WIDTH-1:0] step_3 = written_2 - read, step_4 = written_1 - written_2;
    wire [WIDTH-1:0] step_5 = written - written_1;
    wire [WIDTH+2:0] way = step_1 + step_2 + step_3 + step_4 + step_5;

    // One word with any value at any place, followed from its write to its read
    (* anyconst *) reg [WIDTH-1:0] place;
    (* anyconst *) reg [DATA_WIDTH-1:0] value;
    wire [WIDTH-1:0] ahead = place - read;
    reg followed = 0;
    always @(posedge wr_clk or posedge wr_reset)
        if (wr_reset) followed <= 0;
        else if (wr_en && !full && written == place) followed <= wr_data == value;
    reg [DATA_WIDTH-1:0] kept;
    always @*
        case (place % DEPTH)
            0: kept = \dut.mem[0] ;
            1: kept = \dut.mem[1] ;
            2: kept = \dut.mem[2] ;
            3: kept = \dut.mem[3] ;
            4: kept = \dut.mem[4] ;
            5: kept = \dut.mem[5] ;
            6: kept = \dut.mem[6] ;
            default: kept = \dut.mem[7] ;
        endcase

    // The solver sees an asynchronous reset one step late, so it lasts for two steps.
    reg [1:0] age = 0;
    always @($global_clock) begin
        if (age != 2) age <= age + 1;
        if (age < 2) assume(rst);
        else begin
`ifdef SYNC_RELEASE
            // A constant one shifts in from bit zero. Prove the stage order for induction.
            write_release_order: assert(\ws.sync_ff != 2'b10);
            read_release_order: assert(\rs.sync_ff != 2'b10);
`endif
            codes_follow_counts: assert(number(\dut.wr_ptr_gray ) == written
                                        && number(\dut.rd_ptr_gray ) == read);
            views_stay_in_order: assert(way <= DEPTH);
            never_too_many: assert(stored <= DEPTH);
            room_unless_full: assert(full || stored < DEPTH);
            word_unless_empty: assert(empty || stored != 0);
            if (followed && ahead < stored) word_is_kept: assert(kept == value);
            if (followed && ahead == 0 && !empty) word_arrives: assert(rd_data == value);
        end
    end

`ifdef COVER
`ifdef SYNC_RELEASE
    reg had_word = 0, flushed = 0;
    always @($global_clock) begin
        had_word <= age == 2 && !rst && wr_live && rd_live && stored != 0;
        if (had_word && rst) flushed <= 1;
        writer_first: cover(age == 2 && !rst && wr_live && !rd_live && stored != 0);
        reader_first: cover(age == 2 && !rst && !wr_live && rd_live && empty);
        restart: cover(flushed && !rst && wr_live && rd_live && !empty && followed && ahead == 0);
    end
`endif
    // The properties must not hold only because nothing happens.
    reg wrapped = 0, wr_before = 1, rd_before = 1, met = 0;
    always @(posedge rd_clk) if (!rst && rd_en && !empty && &read) wrapped <= 1;
    always @($global_clock) begin
        wr_before <= wr_clk;
        rd_before <= rd_clk;
        if (wr_clk && !wr_before && rd_clk && !rd_before && stored != 0) met <= 1;
        fills: cover(age == 2 && full && stored == DEPTH);
        word_arrives_late: cover(age == 2 && wrapped && followed && ahead == 0 && !empty && value != 0);
        edges_meet: cover(age == 2 && !rst && met);
    end
`endif
endmodule

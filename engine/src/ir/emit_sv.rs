// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — SystemVerilog emitter for SC IR graphs

//! SystemVerilog emitter for SC IR graphs.
//!
//! Produces synthesizable RTL that instantiates modules from `hdl/`.
//!
//! Generated module interface:
//! - Clock: `clk`
//! - Reset: `rst_n` (active-low)
//! - One port per `sc.input` / `sc.output` operation
//! - Internal wiring for all intermediate values

mod arithmetic;
mod constants;
mod count;
mod dense;
mod divide;
mod probability;
mod runtime_check;
mod simulation;
mod state;
mod word;

use crate::ir::fpga_calibration_domain::{
    calibration_device, CalibrationDevice, ECP5_DEVICE_PART, ECP5_TARGET_NAME,
};
pub use crate::ir::fpga_calibration_model::FpgaResourceBounds;
use crate::ir::fpga_calibration_report::calibrated_report_for_graph;
pub use crate::ir::fpga_calibration_report::CalibratedFpgaReport;
use crate::ir::graph::*;
use crate::ir::ice40_estimate::Ice40Report;
use crate::ir::kernel_contract::{
    attention_shape as softmax_attention_shape, const_f64_vec, q_fixed,
};
use crate::ir::sv_target::{ResourceReport, SvTarget};

/// Device capacities and optional empirical estimate for the ECP5 target.
#[derive(Debug, PartialEq)]
pub struct Ecp5ResourceReport {
    /// Clock requested for this emission.
    pub clock_mhz: u32,
    /// Bounds for a graph covered by the embedded calibration.
    pub calibrated_estimate: Option<CalibratedFpgaReport<'static>>,
}

impl Ecp5ResourceReport {
    /// Complete compiler target name.
    pub const TARGET_NAME: &'static str = ECP5_TARGET_NAME;
    /// Physical part, including package and speed grade.
    pub const DEVICE_PART: &'static str = ECP5_DEVICE_PART;
    /// Part capacity in packed TRELLIS_COMB elements.
    pub const LOGIC_CELL_BUDGET: u32 = 24_288;
    /// Part capacity in flip-flops.
    pub const REGISTER_BUDGET: u32 = 24_288;
    /// Part capacity in DP16KD blocks.
    pub const RAM_BLOCK_BUDGET: u32 = 56;
    /// Part capacity in MULT18X18D blocks.
    pub const DSP_BUDGET: u32 = 28;
}

/// Existing planning estimate with optional validated device bounds.
#[derive(Debug, PartialEq)]
pub struct TargetResourceReport {
    /// Heuristic estimate and dense fold plan.
    pub planning: ResourceReport,
    /// Independently validated estimate for a measured part and graph.
    pub calibrated_estimate: Option<CalibratedFpgaReport<'static>>,
}

/// Emit a synthesizable SystemVerilog module from an SC graph.
///
/// The graph should pass `verify::verify()` before emission.
pub fn emit(graph: &ScGraph) -> Result<String, String> {
    emit_systemverilog_with_target(graph, SvTarget::Generic).map(|(systemverilog, _)| systemverilog)
}

/// Emit a synthesizable SystemVerilog module and a resource estimate for a target.
pub fn emit_systemverilog_with_target(
    graph: &ScGraph,
    target: SvTarget,
) -> Result<(String, ResourceReport), String> {
    let header = target.header_comment();
    let sv = emit_systemverilog_body(graph, &target, &header, Mode::Hardware)?;
    Ok((sv, target.estimate_graph(graph)))
}

/// Emit target RTL with the planning report and any validated device bounds.
pub fn emit_systemverilog_with_calibration(
    graph: &ScGraph,
    target: SvTarget,
) -> Result<(String, TargetResourceReport), String> {
    let device = calibration_device(&target);
    let (sv, planning) = emit_systemverilog_with_target(graph, target)?;
    let calibrated_estimate =
        device.and_then(|device| calibrated_report_for_graph(graph, device, planning.clock_mhz));
    Ok((
        sv,
        TargetResourceReport {
            planning,
            calibrated_estimate,
        },
    ))
}

/// Emit SystemVerilog for the iCE40 UltraPlus UP5K with its calibrated report.
///
/// Dense designs outside the structural calibration may use a bounded
/// constant-current lookup. The report carries a static estimate only for a
/// calibrated block inside its measured domain.
pub fn emit_systemverilog_for_ice40_up5k(
    graph: &ScGraph,
    clock_mhz: u32,
) -> Result<(String, Ice40Report), String> {
    let report = crate::ir::ice40_estimate::report(graph, clock_mhz)?;
    let sv = emit_systemverilog_body(
        graph,
        &SvTarget::Generic,
        &report.header_comment(),
        Mode::Ice40,
    )?;
    Ok((sv, report))
}

/// Emit RTL and the empirical resource report for the measured ECP5 part.
pub fn emit_systemverilog_for_ecp5(
    graph: &ScGraph,
    clock_mhz: u32,
) -> Result<(String, Ecp5ResourceReport), String> {
    let sv = emit_ecp5_rtl(graph, clock_mhz)?;
    let calibrated_estimate =
        calibrated_report_for_graph(graph, CalibrationDevice::Ecp5, clock_mhz);
    Ok((
        sv,
        Ecp5ResourceReport {
            clock_mhz,
            calibrated_estimate,
        },
    ))
}

/// Emit the reference ECP5 RTL for a positive requested clock.
///
/// The part header records the target without changing the generic logic
/// synthesized by the ECP5 calibration study.
pub(super) fn emit_ecp5_rtl(graph: &ScGraph, clock_mhz: u32) -> Result<String, String> {
    if clock_mhz == 0 {
        return Err("clock_mhz must be positive".to_string());
    }
    let device = CalibrationDevice::Ecp5.device_part();
    let header = format!("// Target: Lattice ECP5, part={device}, clock={clock_mhz} MHz\n\n");
    emit_systemverilog_body(graph, &SvTarget::Generic, &header, Mode::Hardware)
}

/// Select the scheduling and lookup rules without mixing simulation and device options.
#[derive(Clone, Copy)]
enum Mode {
    Hardware,
    Ice40,
    Simulation,
}

pub use simulation::emit_simulation;

/// Lower a verified graph with the requested device or simulation semantics.
fn emit_systemverilog_body(
    graph: &ScGraph,
    target: &SvTarget,
    header: &str,
    mode: Mode,
) -> Result<String, String> {
    crate::ir::verify::verify(graph).map_err(|errors| {
        errors
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
    })?;
    let mut sv = String::new();
    let mut ordered = matches!(mode, Mode::Simulation).then(String::new);
    let slots = ordered
        .as_ref()
        .map(|_| simulation::allocate(graph))
        .unwrap_or_default();

    // Header
    sv.push_str(&format!(
        "// Auto-generated by SC-NeuroCore IR Compiler v3.0\n\
         // Source graph: {}\n\
         // Do not edit — regenerate from IR source.\n\n",
        graph.name
    ));
    sv.push_str(header);
    super::source::append_equation_format(graph, &mut sv);
    sv.push_str("`timescale 1ns / 1ps\n\n");

    // Module declaration
    sv.push_str(&format!("module {} (\n", graph.name));
    sv.push_str("    input wire clk,\n");
    sv.push_str("    input wire rst_n");

    // Collect inputs and outputs for port list
    for op in &graph.ops {
        match op {
            ScOp::Input { name, ty, .. } => {
                let port_width = type_to_width(ty);
                if port_width == 1 {
                    sv.push_str(&format!(",\n    input wire {}", name));
                } else {
                    sv.push_str(&format!(
                        ",\n    input wire [{}:0] {}",
                        port_width - 1,
                        name
                    ));
                }
            }
            ScOp::Output { name, source, .. } => {
                let width = find_port_width(graph, *source);
                if width == 1 {
                    sv.push_str(&format!(",\n    output wire {}", name));
                } else {
                    sv.push_str(&format!(",\n    output wire [{}:0] {}", width - 1, name));
                }
            }
            _ => {}
        }
    }
    sv.push_str("\n);\n\n");

    // Wire declarations for intermediate values
    for op in &graph.ops {
        match op {
            ScOp::State { id, ty, .. } => {
                sv.push_str(&format!("    reg [{}:0] v{};\n", ty.bit_width() - 1, id.0))
            }
            ScOp::Store { .. } | ScOp::Check { .. } => {}
            ScOp::Word { id, op } => {
                if slots.get(id).is_some_and(|slot| slot != id) {
                    continue;
                }
                let declaration =
                    if ordered.is_some() || matches!(op, crate::ir::word::WordOp::Delay { .. }) {
                        "reg"
                    } else {
                        "wire"
                    };
                sv.push_str(&format!(
                    "    {declaration} [{}:0] v{};\n",
                    op.result_type().bit_width() - 1,
                    id.0
                ));
            }
            ScOp::Input { .. } | ScOp::Output { .. } => {}
            ScOp::Constant { id, value, ty } => constants::emit(&mut sv, *id, value, ty, target)?,
            ScOp::Encode { id, .. } => {
                sv.push_str(&format!("    wire v{};\n", id.0));
            }
            ScOp::BitwiseAnd { id, .. } | ScOp::BitwiseXor { id, .. } => {
                let width = find_value_width(graph, *id);
                if width == 1 {
                    sv.push_str(&format!("    wire v{};\n", id.0));
                } else {
                    sv.push_str(&format!("    wire [{}:0] v{};\n", width - 1, id.0));
                }
            }
            ScOp::Popcount { id, .. } => {
                sv.push_str(&format!("    logic [63:0] v{};\n", id.0));
            }
            ScOp::LifStep { id, params, .. } => {
                sv.push_str(&format!(
                    "    wire v{}_spike;\n    wire signed [{}:0] v{}_v_out;\n",
                    id.0,
                    params.data_width - 1,
                    id.0
                ));
            }
            ScOp::DenseForward { id, params, .. } => {
                sv.push_str(&format!(
                    "    wire [{}:0] v{}_spikes;\n    wire v{}_running;\n    wire v{}_done;\n",
                    params.n_neurons - 1,
                    id.0,
                    id.0,
                    id.0
                ));
            }
            ScOp::DclsLayer { id, params, .. } => {
                sv.push_str(&format!(
                    "    wire signed [{}:0] v{};\n\
                     \x20   wire signed [31:0] v{}_accumulator_q16_16;\n\
                     \x20   wire v{}_valid;\n\
                     \x20   wire v{}_overflow;\n\
                     \x20   wire v{}_invalid_sigma;\n",
                    params.data_width - 1,
                    id.0,
                    id.0,
                    id.0,
                    id.0,
                    id.0
                ));
            }
            ScOp::Decode { id, .. } => {
                sv.push_str(&format!("    wire [15:0] v{};\n", id.0));
            }
            ScOp::Reduce { id, .. } => {
                sv.push_str(&format!("    wire [63:0] v{};\n", id.0));
            }
            ScOp::GraphForward {
                id,
                n_nodes,
                n_features,
                ..
            } => {
                let width = n_nodes * n_features * GRAPH_DATA_WIDTH;
                sv.push_str(&format!(
                    "    wire signed [{}:0] v{};\n",
                    width.saturating_sub(1),
                    id.0
                ));
            }
            ScOp::SoftmaxAttention { id, q, k, v, dim_k } => {
                let width = softmax_attention_shape(graph, *q, *k, *v, *dim_k)
                    .map(|(qr, _, vc)| qr * vc * ATTN_DATA_WIDTH)
                    .unwrap_or(64);
                sv.push_str(&format!("    wire signed [{}:0] v{};\n", width - 1, id.0));
            }
            ScOp::KuramotoStep { id, phases, .. } => {
                let width = kuramoto_osc_count(graph, *phases)
                    .map(|n| n * KURAMOTO_DATA_WIDTH)
                    .unwrap_or(64);
                sv.push_str(&format!("    wire signed [{}:0] v{};\n", width - 1, id.0));
            }
            ScOp::Scale { id, .. } | ScOp::Offset { id, .. } | ScOp::DivConst { id, .. } => {
                sv.push_str(&format!("    wire [63:0] v{};\n", id.0));
            }
        }
    }
    sv.push('\n');

    let mut inst_idx = 0_u32;

    // Module instantiations
    for op in &graph.ops {
        if arithmetic::emit(&mut sv, graph, op)? {
            continue;
        }
        match op {
            ScOp::Store {
                state,
                next,
                enable,
                ..
            } => state::emit(&mut sv, graph, *state, *next, *enable)?,
            ScOp::Check {
                condition,
                enable,
                kind,
                ..
            } => runtime_check::emit(&mut sv, graph, *condition, *enable, *kind),
            ScOp::Word { id, op } => word::emit(&mut sv, ordered.as_mut(), &slots, graph, *id, op)?,
            ScOp::Encode { id, prob, seed, .. } => {
                let prob_wire = format!("encode_{inst_idx}_probability");
                probability::emit(&mut sv, graph, *prob, 1, &prob_wire)?;
                sv.push_str(&format!(
                    "    sc_bitstream_encoder #(\n\
                     \x20       .DATA_WIDTH(16),\n\
                     \x20       .SEED_INIT(16'h{:04X})\n\
                     \x20   ) u_enc_{} (\n\
                     \x20       .clk(clk),\n\
                     \x20       .rst_n(rst_n),\n\
                     \x20       .x_value({}),\n\
                     \x20       .t_index(32'd0),\n\
                     \x20       .bit_out(v{})\n\
                     \x20   );\n\n",
                    seed, inst_idx, prob_wire, id.0
                ));
                inst_idx += 1;
            }
            ScOp::BitwiseAnd { id, lhs, rhs } => {
                let lhs_wire = value_to_wire(graph, *lhs);
                let rhs_wire = value_to_wire(graph, *rhs);
                if find_value_width(graph, *id) != 1 {
                    sv.push_str(&format!(
                        "    assign v{} = {} & {};\n",
                        id.0, lhs_wire, rhs_wire
                    ));
                    continue;
                }
                sv.push_str(&format!(
                    "    sc_bitstream_synapse u_syn_{} (\n\
                     \x20       .pre_bit({}),\n\
                     \x20       .w_bit({}),\n\
                     \x20       .post_bit(v{})\n\
                     \x20   );\n\n",
                    inst_idx, lhs_wire, rhs_wire, id.0
                ));
                inst_idx += 1;
            }
            ScOp::LifStep {
                id,
                current,
                leak,
                gain,
                noise,
                params,
            } => {
                let current_wire = value_to_wire(graph, *current);
                let leak_wire = value_to_wire(graph, *leak);
                let gain_wire = value_to_wire(graph, *gain);
                let noise_wire = value_to_wire(graph, *noise);
                emit_target_dsp_attribute(&mut sv, target);
                sv.push_str(&format!(
                    "    sc_lif_neuron #(\n\
                     \x20       .DATA_WIDTH({}),\n\
                     \x20       .FRACTION({}),\n\
                     \x20       .V_REST({}),\n\
                     \x20       .V_RESET({}),\n\
                     \x20       .V_THRESHOLD({}),\n\
                     \x20       .REFRACTORY_PERIOD({})\n\
                     \x20   ) u_lif_{} (\n\
                     \x20       .clk(clk),\n\
                     \x20       .rst_n(rst_n),\n\
                     \x20       .leak_k({}),\n\
                     \x20       .gain_k({}),\n\
                     \x20       .I_t({}),\n\
                     \x20       .noise_in({}),\n\
                     \x20       .spike_out(v{}_spike),\n\
                     \x20       .v_out(v{}_v_out)\n\
                     \x20   );\n\n",
                    params.data_width,
                    params.fraction,
                    params.v_rest,
                    params.v_reset,
                    params.v_threshold,
                    params.refractory_period,
                    inst_idx,
                    leak_wire,
                    gain_wire,
                    current_wire,
                    noise_wire,
                    id.0,
                    id.0
                ));
                inst_idx += 1;
            }
            ScOp::DenseForward {
                id,
                inputs,
                weights,
                leak,
                gain,
                params,
            } => {
                dense::emit(
                    &mut sv,
                    graph,
                    inst_idx,
                    *id,
                    [*inputs, *weights, *leak, *gain],
                    params,
                    dense::Lowering {
                        target,
                        ice40_current_lookup: matches!(mode, Mode::Ice40),
                    },
                )?;
                inst_idx += 1;
            }
            ScOp::DclsLayer {
                id,
                spike,
                weights,
                centre,
                sigma,
                params,
            } => {
                if params.tap_offsets.len() != params.n_taps {
                    return Err(format!(
                        "DclsLayer (v{}) expected {} tap offsets, got {}",
                        id.0,
                        params.n_taps,
                        params.tap_offsets.len()
                    ));
                }
                let spike_wire = value_to_wire(graph, *spike);
                let weights_wire = value_to_wire(graph, *weights);
                let centre_wire = value_to_wire(graph, *centre);
                let sigma_wire = value_to_wire(graph, *sigma);
                let tap_offsets = emit_concat_u32(&params.tap_offsets, params.ptr_width)?;
                emit_target_dsp_attribute(&mut sv, target);
                sv.push_str(&format!(
                    "    sc_dcls_layer_core #(\n\
                     \x20       .N_TAPS({}),\n\
                     \x20       .DATA_WIDTH({}),\n\
                     \x20       .FRACTION({}),\n\
                     \x20       .DELAY_DEPTH({}),\n\
                     \x20       .PTR_WIDTH({})\n\
                     \x20   ) u_dcls_{} (\n\
                     \x20       .clk(clk),\n\
                     \x20       .rst_n(rst_n),\n\
                     \x20       .in_valid(1'b1),\n\
                     \x20       .spike_in({}),\n\
                     \x20       .tap_offsets({}),\n\
                     \x20       .tap_weights_q88({}),\n\
                     \x20       .centre_q88({}),\n\
                     \x20       .sigma_q88({}),\n\
                     \x20       .out_valid(v{}_valid),\n\
                     \x20       .weighted_sum_q88(v{}),\n\
                     \x20       .accumulator_q16_16(v{}_accumulator_q16_16),\n\
                     \x20       .overflow(v{}_overflow),\n\
                     \x20       .invalid_sigma(v{}_invalid_sigma)\n\
                     \x20   );\n\n",
                    params.n_taps,
                    params.data_width,
                    params.fraction,
                    params.delay_depth,
                    params.ptr_width,
                    inst_idx,
                    spike_wire,
                    tap_offsets,
                    weights_wire,
                    centre_wire,
                    sigma_wire,
                    id.0,
                    id.0,
                    id.0,
                    id.0,
                    id.0
                ));
                inst_idx += 1;
            }
            ScOp::BitwiseXor { id, lhs, rhs } => {
                let lhs_wire = value_to_wire(graph, *lhs);
                let rhs_wire = value_to_wire(graph, *rhs);
                sv.push_str(&format!(
                    "    assign v{} = {} ^ {};\n",
                    id.0, lhs_wire, rhs_wire
                ));
            }
            ScOp::Reduce { .. } => {}
            ScOp::GraphForward {
                id,
                features,
                adjacency,
                n_nodes,
                n_features,
            } => {
                emit_graph_forward(
                    &mut sv,
                    graph,
                    inst_idx,
                    *id,
                    *features,
                    *adjacency,
                    *n_nodes,
                    *n_features,
                )?;
                inst_idx += 1;
            }
            ScOp::SoftmaxAttention { id, q, k, v, dim_k } => {
                emit_softmax_attention(&mut sv, graph, inst_idx, *id, *q, *k, *v, *dim_k)?;
                inst_idx += 1;
            }
            ScOp::KuramotoStep {
                id,
                phases,
                omega,
                coupling,
                dt,
            } => {
                emit_kuramoto_step(
                    &mut sv, graph, inst_idx, *id, *phases, *omega, *coupling, *dt,
                )?;
                inst_idx += 1;
            }
            ScOp::Output { name, source, .. } => {
                let src_wire = value_to_wire(graph, *source);
                let padding = find_port_width(graph, *source) - find_value_width(graph, *source);
                let value = if padding > 0 {
                    format!("{{{{{padding}{{1'b0}}}}, {src_wire}}}")
                } else {
                    src_wire
                };
                sv.push_str(&format!("    assign {name} = {value};\n"));
            }
            ScOp::Scale { .. } | ScOp::Offset { .. } => {}
            ScOp::DivConst { id, input, divisor } => {
                let in_wire = value_to_wire(graph, *input);
                divide::emit(
                    &mut sv,
                    &format!("v{}", id.0),
                    &in_wire,
                    find_value_width(graph, *input),
                    *divisor,
                    64,
                );
            }
            ScOp::Popcount { id, input } => count::emit(&mut sv, graph, *id, *input, false)?,
            ScOp::Decode { id, input } => count::emit(&mut sv, graph, *id, *input, true)?,
            _ => {}
        }
    }

    if let Some(body) = ordered.filter(|body| !body.is_empty()) {
        // Unlike always @*, always_comb evaluates constant-only graphs at time zero.
        sv.push_str("    always_comb begin\n");
        sv.push_str(&body);
        sv.push_str("    end\n");
    }
    sv.push_str("\nendmodule\n");
    Ok(sv)
}

fn type_to_width(ty: &ScType) -> usize {
    ty.bit_width()
}

pub(crate) fn find_value_width(graph: &ScGraph, id: ValueId) -> usize {
    let Some(op) = graph.operation(id) else {
        return 16;
    };
    match op {
        ScOp::Word { op, .. } => op.result_type().bit_width(),
        ScOp::Input { ty, .. } => type_to_width(ty),
        ScOp::Constant { ty, .. } => type_to_width(ty),
        ScOp::Encode { .. } => 1,
        ScOp::BitwiseAnd { .. } | ScOp::BitwiseXor { .. } => {
            crate::ir::stream_contract::shape(graph, id)
                .map(|s| s.width)
                .unwrap_or(1)
        }
        ScOp::Decode { .. } => 16,
        ScOp::Popcount { .. } | ScOp::Reduce { .. } => 64,
        ScOp::LifStep { .. } => 1,
        ScOp::DenseForward { params, .. } => params.n_neurons,
        ScOp::DclsLayer { params, .. } => params.data_width as usize,
        ScOp::GraphForward {
            n_nodes,
            n_features,
            ..
        } => n_nodes * n_features * GRAPH_DATA_WIDTH,
        ScOp::KuramotoStep { phases, .. } => kuramoto_osc_count(graph, *phases)
            .map(|n| n * KURAMOTO_DATA_WIDTH)
            .unwrap_or(64),
        ScOp::SoftmaxAttention { q, k, v, dim_k, .. } => {
            softmax_attention_shape(graph, *q, *k, *v, *dim_k)
                .map(|(qr, _, vc)| qr * vc * ATTN_DATA_WIDTH)
                .unwrap_or(64)
        }
        ScOp::Scale { .. } | ScOp::Offset { .. } | ScOp::DivConst { .. } => 64,
        ScOp::State { ty, .. } => ty.bit_width(),
        ScOp::Store { .. } | ScOp::Check { .. } => 0,
        ScOp::Output { source, .. } => find_value_width(graph, *source),
    }
}

/// Preserve the historical widened LIF spike output port while keeping its internal value Boolean.
pub(crate) fn find_port_width(graph: &ScGraph, id: ValueId) -> usize {
    match graph.operation(id) {
        Some(ScOp::LifStep { params, .. }) => params.data_width as usize,
        _ => find_value_width(graph, id),
    }
}

fn value_to_wire(graph: &ScGraph, id: ValueId) -> String {
    match graph.operation(id) {
        Some(ScOp::Input { name, .. }) => name.clone(),
        Some(ScOp::Constant { id, .. }) => format!("c{}", id.0),
        Some(ScOp::LifStep { id, .. }) => format!("v{}_spike", id.0),
        Some(ScOp::DenseForward { id, .. }) => format!("v{}_spikes", id.0),
        _ => format!("v{}", id.0),
    }
}

fn emit_concat_u32(values: &[u32], width: u32) -> Result<String, String> {
    if width == 0 {
        return Err("packed unsigned concatenation width must be positive".to_string());
    }
    let max_value = if width >= 32 {
        u32::MAX
    } else {
        (1_u32 << width) - 1
    };
    let mut fields = Vec::with_capacity(values.len());
    for value in values.iter().rev() {
        if *value > max_value {
            return Err(format!(
                "packed unsigned value {} exceeds {}-bit field",
                value, width
            ));
        }
        fields.push(format!("{}'d{}", width, value));
    }
    Ok(format!("{{{}}}", fields.join(", ")))
}

// Fixed-point contract of the `sc_kuramoto_step` phase core (see hdl/sc_kuramoto_step.v).
// Q8.16 signed, 24-bit, 64-entry sine LUT — fixed by the baked hardware LUT.
const KURAMOTO_DATA_WIDTH: usize = 24;
const KURAMOTO_FRACTION: usize = 16;
const KURAMOTO_LUT_SIZE: usize = 64;

// Fixed-point contract of the `sc_graph_forward` aggregation core
// (see hdl/sc_graph_forward.v). Signed Q8.16, 24-bit, matching the phase core.
const GRAPH_DATA_WIDTH: usize = 24;
const GRAPH_FRACTION: usize = 16;

// Fixed-point contract of the `sc_softmax_attention` core
// (see hdl/sc_softmax_attention.v). Signed Q8.16, 24-bit, 256-entry exp LUT over
// the symmetric [-16, 16) grid at 0.125 spacing.
const ATTN_DATA_WIDTH: usize = 24;
const ATTN_FRACTION: usize = 16;

/// Q(FRACTION) representation of the `2*pi` phase modulus.
fn kuramoto_phase_modulus() -> i64 {
    (std::f64::consts::TAU * (1i64 << KURAMOTO_FRACTION) as f64).round() as i64
}

/// Q(FRACTION) representation of the `pi` half-phase modulus.
fn kuramoto_half_phase_modulus() -> i64 {
    (std::f64::consts::PI * (1i64 << KURAMOTO_FRACTION) as f64).round() as i64
}

/// Quantise a real value into the signed Q8.16 Kuramoto datapath, rejecting out-of-range constants.
fn kuramoto_fixed(value: f64, name: &str, id: ValueId) -> Result<i64, String> {
    q_fixed(value, KURAMOTO_FRACTION, KURAMOTO_DATA_WIDTH).ok_or_else(|| {
        format!(
            "KuramotoStep (v{}) {} value {} is not representable in signed Q8.16 (24-bit)",
            id.0, name, value
        )
    })
}

/// Quantise a real value into the signed Q8.16 graph datapath, rejecting out-of-range constants.
fn graph_fixed(value: f64, name: &str, id: ValueId) -> Result<i64, String> {
    q_fixed(value, GRAPH_FRACTION, GRAPH_DATA_WIDTH).ok_or_else(|| {
        format!(
            "GraphForward (v{}) {} value {} is not representable in signed Q8.16 (24-bit)",
            id.0, name, value
        )
    })
}

/// Quantise a real value into the signed Q8.16 attention datapath, rejecting out-of-range constants.
fn attn_fixed(value: f64, name: &str, id: ValueId) -> Result<i64, String> {
    q_fixed(value, ATTN_FRACTION, ATTN_DATA_WIDTH).ok_or_else(|| {
        format!(
            "SoftmaxAttention (v{}) {} value {} is not representable in signed Q8.16 (24-bit)",
            id.0, name, value
        )
    })
}

/// Pack signed Q(FRACTION) words of `width` bits into a Verilog concatenation with
/// element 0 at the LSB.
fn pack_q_bus(values: &[i64], width: usize) -> String {
    let mask = (1i64 << width) - 1;
    let fields: Vec<String> = values
        .iter()
        .rev()
        .map(|v| format!("{}'d{}", width, v & mask))
        .collect();
    format!("{{{}}}", fields.join(", "))
}

/// Infer the oscillator count from the phase operand's vector length.
fn kuramoto_osc_count(graph: &ScGraph, phases: ValueId) -> Option<usize> {
    for op in &graph.ops {
        if op.result_id() == phases {
            return match op {
                ScOp::Constant {
                    value: ScConst::F64Vec(v),
                    ..
                } => Some(v.len()),
                ScOp::Constant {
                    value: ScConst::I64Vec(v),
                    ..
                } => Some(v.len()),
                ScOp::Input {
                    ty: ScType::Vec { count, .. },
                    ..
                }
                | ScOp::Constant {
                    ty: ScType::Vec { count, .. },
                    ..
                } => Some(*count),
                _ => None,
            };
        }
    }
    None
}

/// Instantiate the fixed-point `sc_kuramoto_step` core for a single Kuramoto IR step.
///
/// The `phases`, `omega` and `coupling` operands must be constants: `phases` and
/// `omega` are length-`N` vectors and `coupling` is the row-major `N×N` matrix
/// `K_nm`. Values are baked into the signed Q8.16 datapath contract of the core;
/// initial phases are wrapped into `[0, 2*pi)` before quantisation.
#[allow(clippy::too_many_arguments)]
fn emit_kuramoto_step(
    sv: &mut String,
    graph: &ScGraph,
    inst_idx: u32,
    id: ValueId,
    phases: ValueId,
    omega: ValueId,
    coupling: ValueId,
    dt: f64,
) -> Result<(), String> {
    let phase_vals = const_f64_vec(graph, phases)
        .ok_or_else(|| format!("KuramotoStep (v{}) requires constant phase values", id.0))?;
    let n = phase_vals.len();
    if n == 0 {
        return Err(format!(
            "KuramotoStep (v{}) needs at least one oscillator",
            id.0
        ));
    }
    let omega_vals = const_f64_vec(graph, omega)
        .ok_or_else(|| format!("KuramotoStep (v{}) requires constant omega values", id.0))?;
    if omega_vals.len() != n {
        return Err(format!(
            "KuramotoStep (v{}) omega length {} does not match {} oscillators",
            id.0,
            omega_vals.len(),
            n
        ));
    }
    let coupling_vals = const_f64_vec(graph, coupling).ok_or_else(|| {
        format!(
            "KuramotoStep (v{}) requires a constant coupling matrix",
            id.0
        )
    })?;
    if coupling_vals.len() != n * n {
        return Err(format!(
            "KuramotoStep (v{}) coupling length {} is not {n}×{n}",
            id.0,
            coupling_vals.len()
        ));
    }

    let two_pi = std::f64::consts::TAU;
    let phase_fixed = phase_vals
        .iter()
        .map(|theta| kuramoto_fixed(theta.rem_euclid(two_pi), "phase", id))
        .collect::<Result<Vec<_>, _>>()?;
    let omega_fixed = omega_vals
        .iter()
        .map(|w| kuramoto_fixed(*w, "omega", id))
        .collect::<Result<Vec<_>, _>>()?;
    let coupling_fixed = coupling_vals
        .iter()
        .map(|k| kuramoto_fixed(*k, "coupling", id))
        .collect::<Result<Vec<_>, _>>()?;
    let dt_fixed = kuramoto_fixed(dt, "dt", id)?;

    let dw = KURAMOTO_DATA_WIDTH;
    sv.push_str(&format!(
        "    sc_kuramoto_step #(\n\
         \x20       .N_OSC({n}),\n\
         \x20       .DATA_WIDTH({dw}),\n\
         \x20       .FRACTION({frac}),\n\
         \x20       .LUT_SIZE({lut}),\n\
         \x20       .DT_FIXED({dt_literal}),\n\
         \x20       .PHASE_MODULUS({dw}'sd{modulus}),\n\
         \x20       .HALF_PHASE_MODULUS({dw}'sd{half})\n\
         \x20   ) u_kuramoto_{inst_idx} (\n\
         \x20       .phases_in({phases_bus}),\n\
         \x20       .omega({omega_bus}),\n\
         \x20       .coupling({coupling_bus}),\n\
         \x20       .phases_out(v{result})\n\
         \x20   );\n\n",
        frac = KURAMOTO_FRACTION,
        dt_literal = signed_q_literal(dt_fixed, KURAMOTO_DATA_WIDTH),
        lut = KURAMOTO_LUT_SIZE,
        modulus = kuramoto_phase_modulus(),
        half = kuramoto_half_phase_modulus(),
        phases_bus = pack_q_bus(&phase_fixed, KURAMOTO_DATA_WIDTH),
        omega_bus = pack_q_bus(&omega_fixed, KURAMOTO_DATA_WIDTH),
        coupling_bus = pack_q_bus(&coupling_fixed, KURAMOTO_DATA_WIDTH),
        result = id.0,
    ));
    Ok(())
}

/// Instantiate the fixed-point `sc_graph_forward` core for a single graph aggregation.
///
/// The `features` (`n_nodes × n_features`, node-major) and `adjacency`
/// (`n_nodes × n_nodes`, row-major) operands must be constants. Values are baked
/// into the signed Q8.16 datapath and the core emits the degree-normalised
/// neighbourhood aggregate `agg[i][f] = (Σ_j adj[i][j]·feat[j][f]) / degree[i]`.
fn emit_graph_forward(
    sv: &mut String,
    graph: &ScGraph,
    inst_idx: u32,
    id: ValueId,
    features: ValueId,
    adjacency: ValueId,
    n_nodes: usize,
    n_features: usize,
) -> Result<(), String> {
    if n_nodes == 0 || n_features == 0 {
        return Err(format!(
            "GraphForward (v{}) needs at least one node and one feature",
            id.0
        ));
    }
    let feat_vals = const_f64_vec(graph, features)
        .ok_or_else(|| format!("GraphForward (v{}) requires constant feature values", id.0))?;
    if feat_vals.len() != n_nodes * n_features {
        return Err(format!(
            "GraphForward (v{}) feature length {} is not {n_nodes}×{n_features}",
            id.0,
            feat_vals.len()
        ));
    }
    let adj_vals = const_f64_vec(graph, adjacency).ok_or_else(|| {
        format!(
            "GraphForward (v{}) requires a constant adjacency matrix",
            id.0
        )
    })?;
    if adj_vals.len() != n_nodes * n_nodes {
        return Err(format!(
            "GraphForward (v{}) adjacency length {} is not {n_nodes}×{n_nodes}",
            id.0,
            adj_vals.len()
        ));
    }

    let feat_fixed = feat_vals
        .iter()
        .map(|x| graph_fixed(*x, "feature", id))
        .collect::<Result<Vec<_>, _>>()?;
    let adj_fixed = adj_vals
        .iter()
        .map(|x| graph_fixed(*x, "adjacency", id))
        .collect::<Result<Vec<_>, _>>()?;

    sv.push_str(&format!(
        "    sc_graph_forward #(\n\
         \x20       .N_NODES({n_nodes}),\n\
         \x20       .N_FEATURES({n_features}),\n\
         \x20       .DATA_WIDTH({dw}),\n\
         \x20       .FRACTION({frac})\n\
         \x20   ) u_graph_{inst_idx} (\n\
         \x20       .features({feat_bus}),\n\
         \x20       .adjacency({adj_bus}),\n\
         \x20       .agg(v{result})\n\
         \x20   );\n\n",
        dw = GRAPH_DATA_WIDTH,
        frac = GRAPH_FRACTION,
        feat_bus = pack_q_bus(&feat_fixed, GRAPH_DATA_WIDTH),
        adj_bus = pack_q_bus(&adj_fixed, GRAPH_DATA_WIDTH),
        result = id.0,
    ));
    Ok(())
}

/// Instantiate the fixed-point `sc_softmax_attention` core for a single attention op.
///
/// The `q` (`q_rows × dim_k`), `k` (`k_rows × dim_k`) and `v` (`k_rows × v_cols`)
/// operands must be constants; shapes are inferred from their lengths and `dim_k`.
/// Values are baked into the signed Q8.16 datapath and the softmax scaling
/// `1/sqrt(dim_k)` and exp-LUT geometry are baked as instance parameters.
fn emit_softmax_attention(
    sv: &mut String,
    graph: &ScGraph,
    inst_idx: u32,
    id: ValueId,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    dim_k: usize,
) -> Result<(), String> {
    if dim_k == 0 {
        return Err(format!(
            "SoftmaxAttention (v{}) needs a positive dim_k",
            id.0
        ));
    }
    let q_vals = const_f64_vec(graph, q).ok_or_else(|| {
        format!(
            "SoftmaxAttention (v{}) requires constant query values",
            id.0
        )
    })?;
    let k_vals = const_f64_vec(graph, k)
        .ok_or_else(|| format!("SoftmaxAttention (v{}) requires constant key values", id.0))?;
    let v_vals = const_f64_vec(graph, v).ok_or_else(|| {
        format!(
            "SoftmaxAttention (v{}) requires constant value values",
            id.0
        )
    })?;
    if q_vals.len() % dim_k != 0 {
        return Err(format!(
            "SoftmaxAttention (v{}) query length {} is not a multiple of dim_k {dim_k}",
            id.0,
            q_vals.len()
        ));
    }
    if k_vals.len() % dim_k != 0 {
        return Err(format!(
            "SoftmaxAttention (v{}) key length {} is not a multiple of dim_k {dim_k}",
            id.0,
            k_vals.len()
        ));
    }
    let q_rows = q_vals.len() / dim_k;
    let k_rows = k_vals.len() / dim_k;
    if k_rows == 0 {
        return Err(format!(
            "SoftmaxAttention (v{}) needs at least one key row",
            id.0
        ));
    }
    if v_vals.len() % k_rows != 0 {
        return Err(format!(
            "SoftmaxAttention (v{}) value length {} is not {k_rows} rows",
            id.0,
            v_vals.len()
        ));
    }
    let v_cols = v_vals.len() / k_rows;
    if q_rows == 0 || v_cols == 0 {
        return Err(format!(
            "SoftmaxAttention (v{}) needs at least one query row and value column",
            id.0
        ));
    }

    let inv_temp = 1.0 / (dim_k as f64).sqrt();
    let q_fixed = q_vals
        .iter()
        .map(|x| attn_fixed(*x, "query", id))
        .collect::<Result<Vec<_>, _>>()?;
    let k_fixed = k_vals
        .iter()
        .map(|x| attn_fixed(*x, "key", id))
        .collect::<Result<Vec<_>, _>>()?;
    let v_fixed = v_vals
        .iter()
        .map(|x| attn_fixed(*x, "value", id))
        .collect::<Result<Vec<_>, _>>()?;
    let inv_temp_fixed = attn_fixed(inv_temp, "inv_temp", id)?;

    // exp LUT geometry (mirrors hdl/sc_softmax_attention.v): 0.125 grid over [-16, 16).
    let exp_shift = ATTN_FRACTION - 3;
    let exp_min_abs = (16.0 * (1i64 << ATTN_FRACTION) as f64).round() as i64;

    sv.push_str(&format!(
        "    sc_softmax_attention #(\n\
         \x20       .Q_ROWS({q_rows}),\n\
         \x20       .K_ROWS({k_rows}),\n\
         \x20       .DIM_K({dim_k}),\n\
         \x20       .V_COLS({v_cols}),\n\
         \x20       .DATA_WIDTH({dw}),\n\
         \x20       .FRACTION({frac}),\n\
         \x20       .INV_TEMP({inv_temp_lit}),\n\
         \x20       .EXP_SHIFT({exp_shift}),\n\
         \x20       .EXP_MIN_ABS({exp_min_abs})\n\
         \x20   ) u_softmax_{inst_idx} (\n\
         \x20       .q_in({q_bus}),\n\
         \x20       .k_in({k_bus}),\n\
         \x20       .v_in({v_bus}),\n\
         \x20       .attn_out(v{result})\n\
         \x20   );\n\n",
        dw = ATTN_DATA_WIDTH,
        frac = ATTN_FRACTION,
        inv_temp_lit = signed_q_literal(inv_temp_fixed, ATTN_DATA_WIDTH),
        q_bus = pack_q_bus(&q_fixed, ATTN_DATA_WIDTH),
        k_bus = pack_q_bus(&k_fixed, ATTN_DATA_WIDTH),
        v_bus = pack_q_bus(&v_fixed, ATTN_DATA_WIDTH),
        result = id.0,
    ));
    Ok(())
}

fn emit_target_dsp_attribute(sv: &mut String, target: &SvTarget) {
    if let Some(attribute) = target.dsp_attribute() {
        sv.push_str("    ");
        sv.push_str(attribute);
        sv.push('\n');
    }
}

fn emit_dense_fold_plan_comment(sv: &mut String, target: &SvTarget, params: &DenseParams) {
    let Some(plan) = target.dense_fold_plan(params.n_inputs, params.n_neurons) else {
        return;
    };
    if !plan.fold_required {
        return;
    }
    sv.push_str(&format!(
        "    // Dense fold plan: unfurled_macs={}, dsp_budget={}, dsp_per_cycle={}, output_parallelism={}, input_parallelism={}, compute_cycles={}\n",
        plan.mac_count,
        plan.dsp_budget,
        plan.dsp_per_cycle,
        plan.output_parallelism,
        plan.input_parallelism,
        plan.compute_cycles
    ));
}

fn emit_ram_style_attribute(sv: &mut String, target: &SvTarget, bits: u64) {
    if let Some(style) = target.ram_style_for_bits(bits) {
        sv.push_str(&format!("    (* ram_style = \"{}\" *)\n", style));
    }
}

/// Format a signed fixed-point value as a Verilog literal (sign outside the sized base).
///
/// Verilog rejects `16'sd-51`; the negative sign must precede the sized literal as
/// `-16'sd51`.
fn signed_q_literal(value: i64, width: usize) -> String {
    if value < 0 {
        format!("-{}'sd{}", width, value.unsigned_abs())
    } else {
        format!("{}'sd{}", width, value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::ScGraphBuilder;
    use crate::ir::sv_target::{SkuKind, SvTarget};

    #[test]
    fn dcls_layer_emits_core_with_q88_contract_ports() {
        let mut builder = ScGraphBuilder::new("dcls_contract");
        let spike = builder.input("spike_in", ScType::Bool);
        let weights = builder.constant(
            ScConst::I64Vec(vec![256, 128, -64]),
            ScType::Vec {
                element: Box::new(ScType::FixedPoint { width: 16, frac: 8 }),
                count: 3,
            },
        );
        let centre = builder.constant(ScConst::I64(256), ScType::FixedPoint { width: 16, frac: 8 });
        let sigma = builder.constant(ScConst::I64(512), ScType::FixedPoint { width: 16, frac: 8 });
        let result = builder.dcls_layer(
            spike,
            weights,
            centre,
            sigma,
            DclsParams {
                n_taps: 3,
                data_width: 16,
                fraction: 8,
                delay_depth: 31,
                ptr_width: 5,
                tap_offsets: vec![0, 1, 2],
            },
        );
        builder.output("weighted_sum", result);

        let sv = emit(&builder.build()).expect("DCLS layer should emit synthesizable RTL");
        assert!(sv.contains("sc_dcls_layer_core"));
        assert!(sv.contains(".tap_offsets({5'd2, 5'd1, 5'd0})"));
        assert!(sv.contains(".accumulator_q16_16(v4_accumulator_q16_16)"));
        assert!(sv.contains(".overflow(v4_overflow)"));
        assert!(sv.contains(".invalid_sigma(v4_invalid_sigma)"));
        assert!(sv.contains("assign weighted_sum = v4;"));
    }

    #[test]
    fn ultrascale_plus_target_emits_dsp48e2_metadata_and_resource_report() {
        let mut builder = ScGraphBuilder::new("ultrascale_dense");
        let inputs = builder.input(
            "inputs",
            ScType::Vec {
                element: Box::new(ScType::FixedPoint { width: 16, frac: 8 }),
                count: 4,
            },
        );
        let weights = builder.constant(
            ScConst::I64Vec(vec![128; 12]),
            ScType::Vec {
                element: Box::new(ScType::FixedPoint { width: 16, frac: 8 }),
                count: 12,
            },
        );
        let leak = builder.constant(ScConst::I64(16), ScType::FixedPoint { width: 16, frac: 8 });
        let gain = builder.constant(ScConst::I64(1), ScType::FixedPoint { width: 16, frac: 8 });
        let result = builder.dense_forward(
            inputs,
            weights,
            leak,
            gain,
            DenseParams {
                n_inputs: 4,
                n_neurons: 3,
                ..DenseParams::default()
            },
        );
        builder.output("spikes", result);

        let (sv, report) = emit_systemverilog_with_target(
            &builder.build(),
            SvTarget::zynq_ultrascale_plus(SkuKind::Zu3eg, 250),
        )
        .expect("UltraScale+ target emission should succeed");

        assert!(sv.contains("Target: Zynq UltraScale+ MPSoC ZU3EG"));
        assert!(sv.contains("sc_target_dsp = \"DSP48E2\""));
        assert!(sv.contains("(* ram_style = \"distributed\" *)"));
        assert_eq!(report.device_part, "xczu3eg-sbva484-1-e");
        assert!(report.dsp_estimated >= 12);
        assert!(report.fits_dsp_budget);
    }

    #[test]
    fn ultrascale_plus_over_budget_dense_emits_fold_plan_comment() {
        let mut builder = ScGraphBuilder::new("ultrascale_fold_dense");
        let inputs = builder.input(
            "inputs",
            ScType::Vec {
                element: Box::new(ScType::FixedPoint { width: 16, frac: 8 }),
                count: 64,
            },
        );
        let weights = builder.constant(
            ScConst::I64Vec(vec![128; 64 * 32]),
            ScType::Vec {
                element: Box::new(ScType::FixedPoint { width: 16, frac: 8 }),
                count: 64 * 32,
            },
        );
        let leak = builder.constant(ScConst::I64(16), ScType::FixedPoint { width: 16, frac: 8 });
        let gain = builder.constant(ScConst::I64(1), ScType::FixedPoint { width: 16, frac: 8 });
        let result = builder.dense_forward(
            inputs,
            weights,
            leak,
            gain,
            DenseParams {
                n_inputs: 64,
                n_neurons: 32,
                ..DenseParams::default()
            },
        );
        builder.output("spikes", result);

        let (sv, report) = emit_systemverilog_with_target(
            &builder.build(),
            SvTarget::zynq_ultrascale_plus(SkuKind::Zu3eg, 250),
        )
        .expect("UltraScale+ target emission should produce fold-plan metadata");

        assert!(sv.contains("Dense fold plan: unfurled_macs=2048"));
        assert!(sv.contains("dsp_per_cycle=320"));
        assert!(sv.contains("compute_cycles=7"));
        assert!(report.dense_fold_plan.is_some());
    }
}

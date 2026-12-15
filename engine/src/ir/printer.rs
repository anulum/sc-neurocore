// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Text-format printer for SC IR graphs

//! Text-format printer for SC IR graphs.
//!
//! # Format
//!
//! ```text
//! sc.graph @module_name {
//!   %0 = sc.input "x_in" : rate
//!   %1 = sc.constant 0.5 : rate
//!   %2 = sc.encode %0, length=1024, seed=0xACE1 : bitstream<1024>
//!   %3 = sc.encode %1, length=1024, seed=0xBEEF : bitstream<1024>
//!   %4 = sc.and %2, %3 : bitstream<1024>
//!   %5 = sc.popcount %4 : u64
//!   sc.output "result" %5
//! }
//! ```

use std::fmt::{self, Write};

use crate::ir::graph::*;

/// Format an `f64` constant so the parser reads it back as a float, not an integer.
///
/// The scalar/vector constant parser decides the `ScConst` variant from a `.` in the text
/// (or a `rate` type). A whole-number `f64` such as `5.0` formats as `"5"` via `{}`, which
/// would re-parse to an integer variant (`U64`/`I64`), and an all-digit vector like
/// `[5.0, 6.0]` prints `"[5, 6]"` and re-parses to `I64Vec` — either breaks the round trip.
/// Appending `.0` when the shortest form carries no fractional/exponent marker keeps the
/// value a float across `parse . print`. (`{}` never emits an exponent for `f64`, so a plain
/// digit run — optionally signed — is exactly the whole-number case.)
fn write_float(out: &mut String, value: &f64) -> fmt::Result {
    let start = out.len();
    write!(out, "{value}")?;
    if out.as_bytes()[start..]
        .iter()
        .all(|b| b.is_ascii_digit() || *b == b'-')
    {
        out.push_str(".0");
    }
    Ok(())
}

/// Write a constant vector or tap list without allocating a string per element.
fn write_list<T>(
    out: &mut String,
    values: &[T],
    separator: &str,
    write_item: impl Fn(&mut String, &T) -> fmt::Result,
) -> fmt::Result {
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            out.push_str(separator);
        }
        write_item(out, value)?;
    }
    Ok(())
}

/// Preserve the constant variant even where the declared type would imply another one.
fn write_constant(out: &mut String, value: &ScConst, ty: &ScType) -> fmt::Result {
    match value {
        ScConst::F64(v) => write_float(out, v),
        ScConst::I64(v) if !matches!(ty, ScType::SInt { .. } | ScType::FixedPoint { .. }) => {
            write!(out, "i64({v})")
        }
        ScConst::U64(v)
            if matches!(
                ty,
                ScType::Rate | ScType::SInt { .. } | ScType::FixedPoint { .. }
            ) =>
        {
            write!(out, "u64({v})")
        }
        ScConst::I64(v) => write!(out, "{v}"),
        ScConst::U64(v) => write!(out, "{v}"),
        ScConst::F64Vec(v) => {
            out.push('[');
            write_list(out, v, ", ", write_float)?;
            out.write_char(']')
        }
        ScConst::I64Vec(v) => {
            out.push('[');
            write_list(out, v, ", ", |out, x| write!(out, "{x}"))?;
            out.write_char(']')
        }
    }
}

/// Finish a store or runtime check with its explicit enable operand.
fn write_enable(out: &mut String, enable: Option<ValueId>) -> fmt::Result {
    match enable {
        Some(id) => writeln!(out, "{id}"),
        None => out.write_str("none\n"),
    }
}

/// Print a graph to its text representation.
pub fn print(graph: &ScGraph) -> String {
    print_inner(graph, true)
}

pub(crate) fn print_without_source(graph: &ScGraph) -> String {
    print_inner(graph, false)
}

fn print_inner(graph: &ScGraph, include_source: bool) -> String {
    let mut out = String::new();
    write_graph(&mut out, graph, include_source).expect("writing to a String cannot fail");
    out
}

/// Append complete lines directly to the buffer used for printing or hashing.
fn write_graph(out: &mut String, graph: &ScGraph, include_source: bool) -> fmt::Result {
    writeln!(out, "sc.graph @{} {{", graph.name)?;
    if include_source {
        if let Some(source) = &graph.source {
            out.push_str("  ");
            source.append_line(out);
            out.push('\n');
        }
    }

    for op in &graph.ops {
        out.push_str("  ");
        write_operation(out, op)?;
    }
    out.write_str("}\n")
}

/// Render one operation, preserving every operand and type annotation.
fn write_operation(out: &mut String, op: &ScOp) -> fmt::Result {
    match op {
        ScOp::State { id, initial, ty } => writeln!(out, "{id} = sc.state {initial} : {ty}"),
        ScOp::Store {
            id,
            state,
            next,
            enable,
        } => {
            write!(out, "{id} = sc.store {state}, {next}, enable=")?;
            write_enable(out, *enable)
        }
        ScOp::Check {
            id,
            condition,
            enable,
            kind,
        } => {
            write!(out, "{id} = sc.check {kind}, {condition}, enable=")?;
            write_enable(out, *enable)
        }
        ScOp::Word { id, op } => writeln!(out, "{id} = sc.word {op}"),
        ScOp::Input { id, name, ty } => writeln!(out, "{} = sc.input \"{}\" : {}", id, name, ty),
        ScOp::Output { name, source, .. } => writeln!(out, "sc.output \"{}\" {}", name, source),
        ScOp::Constant { id, value, ty } => {
            write!(out, "{id} = sc.constant ")?;
            write_constant(out, value, ty)?;
            writeln!(out, " : {ty}")
        }
        ScOp::Encode {
            id,
            prob,
            length,
            seed,
        } => writeln!(out, "{id} = sc.encode {prob}, length={length}, seed=0x{seed:04X} : bitstream<{length}>"),
        ScOp::BitwiseAnd { id, lhs, rhs } => {
            writeln!(out, "{id} = sc.and {lhs}, {rhs} : bitstream")
        }
        ScOp::BitwiseXor { id, lhs, rhs } => {
            writeln!(out, "{id} = sc.xor {lhs}, {rhs} : bitstream")
        }
        ScOp::Popcount { id, input } => writeln!(out, "{id} = sc.popcount {input} : u64"),
        ScOp::Decode { id, input } => writeln!(out, "{id} = sc.decode {input} : rate"),
        ScOp::Reduce { id, input, mode } => {
            writeln!(out, "{id} = sc.reduce {input}, mode={mode} : rate")
        }
        ScOp::LifStep {
            id,
            current,
            leak,
            gain,
            noise,
            params,
        } => writeln!(
            out,
            "{} = sc.lif_step {}, leak={}, gain={}, noise={}, \
                     dw={}, frac={}, vr={}, reset={}, vt={}, rp={} : (bool, fixed<{},{}>)",
            id,
            current,
            leak,
            gain,
            noise,
            params.data_width,
            params.fraction,
            params.v_rest,
            params.v_reset,
            params.v_threshold,
            params.refractory_period,
            params.data_width,
            params.fraction
        ),
        ScOp::DenseForward {
            id,
            inputs,
            weights,
            leak,
            gain,
            params,
        } => writeln!(
            out,
            "{} = sc.dense_forward {}, weights={}, leak={}, gain={}, \
                     ni={}, nn={}, len={}, dw={}, input_seed={}, weight_seed={}, \
                     y_min={}, y_max={} : vec<bool,{}>",
            id,
            inputs,
            weights,
            leak,
            gain,
            params.n_inputs,
            params.n_neurons,
            params.stream_length,
            params.data_width,
            params.input_seed_base,
            params.weight_seed_base,
            params.y_min,
            params.y_max,
            params.n_neurons
        ),
        ScOp::DclsLayer {
            id,
            spike,
            weights,
            centre,
            sigma,
            params,
        } => {
            write!(
                out,
                "{id} = sc.dcls_layer {spike}, weights={weights}, centre={centre}, sigma={sigma}, \
                     taps={}, depth={}, dw={}, frac={}, ptr={}, offsets=[",
                params.n_taps,
                params.delay_depth,
                params.data_width,
                params.fraction,
                params.ptr_width
            )?;
            write_list(out, &params.tap_offsets, ";", |out, x| write!(out, "{x}"))?;
            writeln!(out, "] : fixed<{},{}>", params.data_width, params.fraction)
        }
        ScOp::GraphForward {
            id,
            features,
            adjacency,
            n_nodes,
            n_features,
        } => writeln!(out, "{id} = sc.graph_forward {features}, adj={adjacency}, nodes={n_nodes}, features={n_features} : rate"),
        ScOp::SoftmaxAttention { id, q, k, v, dim_k } => writeln!(out, "{id} = sc.softmax_attention {q}, {k}, {v}, dim_k={dim_k} : rate"),
        ScOp::KuramotoStep {
            id,
            phases,
            omega,
            coupling,
            dt,
        } => writeln!(out, "{id} = sc.kuramoto_step {phases}, omega={omega}, K={coupling}, dt={dt} : rate"),
        ScOp::Scale { id, input, factor } => {
            writeln!(out, "{id} = sc.scale {input}, factor={factor} : rate")
        }
        ScOp::Offset { id, input, offset } => writeln!(out, "{id} = sc.offset {input}, offset={offset} : rate"),
        ScOp::DivConst { id, input, divisor } => writeln!(out, "{id} = sc.div_const {input}, divisor={divisor} : u64"),
    }
}

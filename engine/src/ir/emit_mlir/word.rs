// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Scalar word CIRCT lowering

use super::value_wire;
use crate::ir::{graph::*, stream_contract, word::*, word_contract::is_signed};
use std::fmt::Write;

/// Append the typed CIRCT operations for one verified scalar instruction.
pub(super) fn emit(
    m: &mut String,
    graph: &ScGraph,
    id: ValueId,
    op: &WordOp,
) -> Result<(), String> {
    let p = format!("v{}", id.0);
    let ty = op.result_type();
    let w = ty.bit_width();
    let wire = |v| value_wire(graph, v);
    match op {
        WordOp::Delay { input, .. } => {
            writeln!(m,
                "  %{p}_reset = hw.constant 0 : i{w}\n\
                 \x20 %{p} = seq.firreg {} clock %sc_clock reset async %sc_reset, %{p}_reset : i{w}",
                wire(*input)
            ).expect("writing to a String cannot fail");
        }
        WordOp::Binary {
            kind: kind @ (WordBinaryOp::Div | WordBinaryOp::Rem),
            lhs,
            rhs,
            ..
        } => {
            divide(
                m,
                &p,
                &wire(*lhs),
                &wire(*rhs),
                w,
                is_signed(ty),
                *kind == WordBinaryOp::Rem,
            );
        }
        WordOp::Binary {
            kind: WordBinaryOp::AShr,
            lhs,
            rhs,
            ..
        } if w > 64 => {
            // A logical shift of all ones marks the bits that survive.
            // Fill the vacated bits with the input sign after the logical shift.
            let input = wire(*lhs);
            let amount = wire(*rhs);
            writeln!(
                m,
                "  %{p}_sign = comb.extract {input} from {sign} : (i{w}) -> i1\n\
                 \x20 %{p}_mask = comb.replicate %{p}_sign : (i1) -> i{w}\n\
                 \x20 %{p}_ones = hw.constant -1 : i{w}\n\
                 \x20 %{p}_surviving = comb.shru %{p}_ones, {amount} : i{w}\n\
                 \x20 %{p}_vacated = comb.xor %{p}_surviving, %{p}_ones : i{w}\n\
                 \x20 %{p}_fill = comb.and %{p}_mask, %{p}_vacated : i{w}\n\
                 \x20 %{p}_shifted = comb.shru {input}, {amount} : i{w}\n\
                 \x20 %{p} = comb.or %{p}_shifted, %{p}_fill : i{w}",
                sign = w - 1
            )
            .expect("writing to a String cannot fail");
        }
        WordOp::Binary { kind, lhs, rhs, .. } => {
            let name = match kind {
                WordBinaryOp::Add => "add",
                WordBinaryOp::Sub => "sub",
                WordBinaryOp::Mul => "mul",
                WordBinaryOp::And => "and",
                WordBinaryOp::Or => "or",
                WordBinaryOp::Xor => "xor",
                WordBinaryOp::Shl => "shl",
                WordBinaryOp::LShr => "shru",
                WordBinaryOp::AShr => "shrs",
                WordBinaryOp::Div | WordBinaryOp::Rem => unreachable!(),
            };
            writeln!(
                m,
                "  %{p} = comb.{name} {}, {} : i{w}",
                wire(*lhs),
                wire(*rhs)
            )
            .expect("writing to a String cannot fail");
        }
        WordOp::Unary { kind, input, .. } => {
            let (constant, name) = if *kind == WordUnaryOp::Neg {
                (0, "sub")
            } else {
                (-1, "xor")
            };
            writeln!(m, "  %{p}_constant = hw.constant {constant} : i{w}\n  %{p} = comb.{name} %{p}_constant, {} : i{w}", wire(*input)).expect("writing to a String cannot fail");
        }
        WordOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let lhs_type = stream_contract::emitted_value_type(graph, *lhs)?;
            let signed = is_signed(&lhs_type);
            let prefix = match predicate {
                WordCompareOp::Eq | WordCompareOp::Ne => "",
                _ if signed => "s",
                _ => "u",
            };
            let width = lhs_type.bit_width();
            writeln!(
                m,
                "  %{p} = comb.icmp {prefix}{predicate} {}, {} : i{width}",
                wire(*lhs),
                wire(*rhs)
            )
            .expect("writing to a String cannot fail");
        }
        WordOp::Resize { input, .. } => {
            let input_ty = stream_contract::emitted_value_type(graph, *input)?;
            let iw = input_ty.bit_width();
            resize(m, &p, &wire(*input), iw, w, is_signed(&input_ty));
        }
        WordOp::Bitcast { input, .. }
        | WordOp::Round {
            input, shift: 0, ..
        } => alias(m, &p, &wire(*input), w),
        WordOp::Select {
            condition,
            when_true,
            when_false,
            ..
        } => {
            writeln!(
                m,
                "  %{p} = comb.mux {}, {}, {} : i{w}",
                wire(*condition),
                wire(*when_true),
                wire(*when_false)
            )
            .expect("writing to a String cannot fail");
        }
        WordOp::Round {
            input, shift, mode, ..
        } => round(m, &p, &wire(*input), w, *shift, *mode, is_signed(ty)),
        WordOp::Clamp {
            input, min, max, ..
        } => {
            let x = wire(*input);
            let prefix = if is_signed(ty) { "s" } else { "u" };
            writeln!(m, "  %{p}_min = hw.constant {min} : i{w}\n  %{p}_max = hw.constant {max} : i{w}\n  %{p}_below = comb.icmp {prefix}lt {x}, %{p}_min : i{w}\n  %{p}_above = comb.icmp {prefix}gt {x}, %{p}_max : i{w}\n  %{p}_upper = comb.mux %{p}_above, %{p}_max, {x} : i{w}\n  %{p} = comb.mux %{p}_below, %{p}_min, %{p}_upper : i{w}").expect("writing to a String cannot fail");
        }
    }
    Ok(())
}

/// Copy a value without changing its bit representation.
fn alias(m: &mut String, p: &str, value: &str, w: usize) {
    writeln!(m, "  %{p} = comb.or {value}, {value} : i{w}")
        .expect("writing to a String cannot fail");
}

/// Adjust word width while preserving the source signedness.
fn resize(m: &mut String, p: &str, value: &str, iw: usize, w: usize, signed: bool) {
    match w.cmp(&iw) {
        std::cmp::Ordering::Equal => alias(m, p, value, w),
        std::cmp::Ordering::Less => {
            writeln!(m, "  %{p} = comb.extract {value} from 0 : (i{iw}) -> i{w}")
                .expect("writing to a String cannot fail")
        }
        std::cmp::Ordering::Greater => {
            let pad = w - iw;
            if signed {
                writeln!(m, "  %{p}_sign = comb.extract {value} from {} : (i{iw}) -> i1\n  %{p}_padding = comb.replicate %{p}_sign : (i1) -> i{pad}", iw-1).expect("writing to a String cannot fail");
            } else {
                writeln!(m, "  %{p}_padding = hw.constant 0 : i{pad}")
                    .expect("writing to a String cannot fail");
            }
            writeln!(
                m,
                "  %{p} = comb.concat %{p}_padding, {value} : i{pad}, i{iw}"
            )
            .expect("writing to a String cannot fail");
        }
    }
}

/// Emit restoring division, retaining only the current remainder name.
fn divide(m: &mut String, p: &str, lhs: &str, rhs: &str, w: usize, signed: bool, modulo: bool) {
    writeln!(m, "  %{p}_zero = hw.constant 0 : i{w}\n  %{p}_wide_zero = hw.constant 0 : i{}\n  %{p}_zero_bit = hw.constant 0 : i1", w+1).expect("writing to a String cannot fail");
    for (name, value) in [("a", lhs), ("b", rhs)] {
        if signed {
            writeln!(m, "  %{p}_{name}_sign = comb.extract {value} from {} : (i{w}) -> i1\n  %{p}_{name}_negated = comb.sub %{p}_zero, {value} : i{w}\n  %{p}_{name}_magnitude = comb.mux %{p}_{name}_sign, %{p}_{name}_negated, {value} : i{w}",w-1).expect("writing to a String cannot fail");
        } else {
            alias(m, &format!("{p}_{name}_sign"), &format!("%{p}_zero_bit"), 1);
            alias(m, &format!("{p}_{name}_magnitude"), value, w);
        }
    }
    let wide = w + 1;
    writeln!(
        m,
        "  %{p}_divisor = comb.concat %{p}_zero_bit, %{p}_b_magnitude : i1, i{w}"
    )
    .expect("writing to a String cannot fail");
    let mut remainder = format!("%{p}_wide_zero");
    for i in (0..w).rev() {
        writeln!(m, "  %{p}_bit{i} = comb.extract %{p}_a_magnitude from {i} : (i{w}) -> i1\n  %{p}_low{i} = comb.extract {remainder} from 0 : (i{wide}) -> i{w}\n  %{p}_shift{i} = comb.concat %{p}_low{i}, %{p}_bit{i} : i{w}, i1\n  %{p}_take{i} = comb.icmp uge %{p}_shift{i}, %{p}_divisor : i{wide}\n  %{p}_subtract{i} = comb.sub %{p}_shift{i}, %{p}_divisor : i{wide}\n  %{p}_rem{i} = comb.mux %{p}_take{i}, %{p}_subtract{i}, %{p}_shift{i} : i{wide}").expect("writing to a String cannot fail");
        remainder.clear();
        write!(remainder, "%{p}_rem{i}").expect("writing to a String cannot fail");
    }
    if modulo {
        writeln!(
            m,
            "  %{p}_magnitude = comb.extract {remainder} from 0 : (i{wide}) -> i{w}"
        )
        .expect("writing to a String cannot fail");
    } else if w == 1 {
        alias(m, &format!("{p}_magnitude"), &format!("%{p}_take0"), w);
    } else {
        // The most significant quotient bit is consumed first by comb.concat.
        write!(m, "  %{p}_magnitude = comb.concat %{p}_take{}", w - 1)
            .expect("writing to a String cannot fail");
        for i in (0..w - 1).rev() {
            write!(m, ", %{p}_take{i}").expect("writing to a String cannot fail");
        }
        m.push_str(" : i1");
        for _ in 1..w {
            m.push_str(", i1");
        }
        m.push('\n');
    }
    let sign = if modulo {
        format!("%{p}_a_sign")
    } else {
        writeln!(
            m,
            "  %{p}_quotient_sign = comb.xor %{p}_a_sign, %{p}_b_sign : i1"
        )
        .expect("writing to a String cannot fail");
        format!("%{p}_quotient_sign")
    };
    writeln!(m, "  %{p}_negative = comb.sub %{p}_zero, %{p}_magnitude : i{w}\n  %{p}_signed = comb.mux {sign}, %{p}_negative, %{p}_magnitude : i{w}\n  %{p}_divisor_zero = comb.icmp eq {rhs}, %{p}_zero : i{w}\n  %{p} = comb.mux %{p}_divisor_zero, %{p}_zero, %{p}_signed : i{w}").expect("writing to a String cannot fail");
}

/// Emit explicit residue and tie handling for a nonzero shift.
fn round(
    m: &mut String,
    p: &str,
    input: &str,
    w: usize,
    shift: u32,
    mode: WordRounding,
    signed: bool,
) {
    let shrop = if signed { "shrs" } else { "shru" };
    writeln!(m, "  %{p}_shift = hw.constant {shift} : i{w}\n  %{p}_floor = comb.{shrop} {input}, %{p}_shift : i{w}\n  %{p}_residue = comb.extract {input} from 0 : (i{w}) -> i{shift}\n  %{p}_residue_zero = hw.constant 0 : i{shift}\n  %{p}_one = hw.constant 1 : i{shift}\n  %{p}_half_shift = hw.constant {} : i{shift}\n  %{p}_half = comb.shl %{p}_one, %{p}_half_shift : i{shift}\n  %{p}_gt = comb.icmp ugt %{p}_residue, %{p}_half : i{shift}\n  %{p}_eq = comb.icmp eq %{p}_residue, %{p}_half : i{shift}\n  %{p}_nonzero = comb.icmp ne %{p}_residue, %{p}_residue_zero : i{shift}\n  %{p}_odd = comb.extract %{p}_floor from 0 : (i{w}) -> i1\n  %{p}_true = hw.constant 1 : i1\n  %{p}_false = hw.constant 0 : i1",shift-1).expect("writing to a String cannot fail");
    if signed {
        writeln!(
            m,
            "  %{p}_sign = comb.extract {input} from {} : (i{w}) -> i1",
            w - 1
        )
        .expect("writing to a String cannot fail");
    } else {
        alias(m, &format!("{p}_sign"), &format!("%{p}_false"), 1);
    }
    let increment = match mode {
        WordRounding::Floor => format!("%{p}_false"),
        WordRounding::TowardZero => {
            writeln!(
                m,
                "  %{p}_toward_zero = comb.and %{p}_sign, %{p}_nonzero : i1"
            )
            .expect("writing to a String cannot fail");
            format!("%{p}_toward_zero")
        }
        WordRounding::HalfUp => {
            writeln!(m, "  %{p}_half_up = comb.or %{p}_gt, %{p}_eq : i1")
                .expect("writing to a String cannot fail");
            format!("%{p}_half_up")
        }
        WordRounding::HalfEven | WordRounding::HalfAway => {
            let tie = if mode == WordRounding::HalfEven {
                format!("%{p}_odd")
            } else {
                writeln!(m, "  %{p}_positive = comb.xor %{p}_sign, %{p}_true : i1")
                    .expect("writing to a String cannot fail");
                format!("%{p}_positive")
            };
            writeln!(m, "  %{p}_tie = comb.and %{p}_eq, {tie} : i1\n  %{p}_nearest = comb.or %{p}_gt, %{p}_tie : i1").expect("writing to a String cannot fail");
            format!("%{p}_nearest")
        }
    };
    resize(m, &format!("{p}_increment"), &increment, 1, w, false);
    writeln!(m, "  %{p} = comb.add %{p}_floor, %{p}_increment : i{w}")
        .expect("writing to a String cannot fail");
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Scalar word SystemVerilog lowering

use super::value_to_wire;
use crate::ir::{graph::*, stream_contract, word::*, word_contract::is_signed};
use std::fmt::Write;

/// Emit declarations and clocked logic at module scope, collecting ordered assignments when requested.
pub(super) fn emit(
    s: &mut String,
    mut ordered: Option<&mut String>,
    slots: &std::collections::HashMap<ValueId, ValueId>,
    graph: &ScGraph,
    id: ValueId,
    op: &WordOp,
) -> Result<(), String> {
    let out = format!("v{}", id.0);
    let wire = |v| value_to_wire(graph, slots.get(&v).copied().unwrap_or(v));
    let ty = op.result_type();
    let w = ty.bit_width();
    let cast = if is_signed(ty) {
        "$signed"
    } else {
        "$unsigned"
    };
    let expression = match op {
        WordOp::Delay { input, .. } => {
            writeln!(
                s,
                "    always @(posedge clk or negedge rst_n) begin\n\
                 \x20       if (!rst_n) {out} <= {w}'d0;\n\
                 \x20       else {out} <= {};\n\
                 \x20   end",
                wire(*input)
            )
            .expect("writing to a String cannot fail");
            return Ok(());
        }
        WordOp::Binary {
            kind: kind @ (WordBinaryOp::Div | WordBinaryOp::Rem),
            lhs,
            rhs,
            ..
        } => {
            divide(s, &out, w, is_signed(ty), *kind == WordBinaryOp::Rem);
            format!("{out}_divide({}, {})", wire(*lhs), wire(*rhs))
        }
        WordOp::Binary { kind, lhs, rhs, .. } => {
            let token = match kind {
                WordBinaryOp::Add => "+",
                WordBinaryOp::Sub => "-",
                WordBinaryOp::Mul => "*",
                WordBinaryOp::And => "&",
                WordBinaryOp::Or => "|",
                WordBinaryOp::Xor => "^",
                WordBinaryOp::Shl => "<<",
                WordBinaryOp::LShr => ">>",
                WordBinaryOp::AShr => ">>>",
                WordBinaryOp::Div | WordBinaryOp::Rem => unreachable!(),
            };
            // Shift counts are physical unsigned words even for signed arithmetic.
            if matches!(
                kind,
                WordBinaryOp::Shl | WordBinaryOp::LShr | WordBinaryOp::AShr
            ) {
                let amount = format!("$unsigned({})", wire(*rhs));
                let rhs = if w >= 64 {
                    // Verilator 5.020 can miscompile shifts with a wide count.
                    // Keep out-of-range counts distinct from their truncated values.
                    let bits = (w - 1).ilog2() + 1;
                    format!("{{({amount} >= {w}'d{w}), {bits}'({amount})}}")
                } else {
                    amount
                };
                format!("{cast}({}) {token} {rhs}", wire(*lhs))
            } else {
                format!("{cast}({}) {token} {cast}({})", wire(*lhs), wire(*rhs))
            }
        }
        WordOp::Unary { kind, input, .. } => format!(
            "{}{cast}({})",
            if *kind == WordUnaryOp::Neg { "-" } else { "~" },
            wire(*input)
        ),
        WordOp::Compare {
            predicate,
            lhs,
            rhs,
        } => {
            let signed = is_signed(&stream_contract::emitted_value_type(graph, *lhs)?);
            let cast = if signed { "$signed" } else { "$unsigned" };
            let token = match predicate {
                WordCompareOp::Eq => "==",
                WordCompareOp::Ne => "!=",
                WordCompareOp::Lt => "<",
                WordCompareOp::Le => "<=",
                WordCompareOp::Gt => ">",
                WordCompareOp::Ge => ">=",
            };
            format!("{cast}({}) {token} {cast}({})", wire(*lhs), wire(*rhs))
        }
        WordOp::Resize { input, .. } => {
            let signed = is_signed(&stream_contract::emitted_value_type(graph, *input)?);
            format!(
                "{}({})",
                if signed { "$signed" } else { "$unsigned" },
                wire(*input)
            )
        }
        WordOp::Bitcast { input, .. } => wire(*input),
        WordOp::Select {
            condition,
            when_true,
            when_false,
            ..
        } => format!(
            "{} ? {} : {}",
            wire(*condition),
            wire(*when_true),
            wire(*when_false)
        ),
        WordOp::Round {
            input, shift: 0, ..
        } => wire(*input),
        WordOp::Round {
            input, shift, mode, ..
        } => {
            let input = wire(*input);
            let floor = format!("{cast}({input}) >>> {shift}");
            let residue = format!("{input}[{}:0]", shift - 1);
            for (suffix, high, value) in [
                ("floor", w - 1, floor),
                ("residue", *shift as usize - 1, residue),
            ] {
                if let Some(body) = ordered.as_deref_mut() {
                    writeln!(s, "    reg [{high}:0] {out}_{suffix};")
                        .expect("writing to a String cannot fail");
                    writeln!(body, "        {out}_{suffix} = {value};")
                        .expect("writing to a String cannot fail");
                } else {
                    writeln!(s, "    wire [{high}:0] {out}_{suffix} = {value};")
                        .expect("writing to a String cannot fail");
                }
            }
            round(&out, &input, w, *shift, *mode, is_signed(ty))
        }
        WordOp::Clamp {
            input, min, max, ..
        } => {
            let x = format!("{cast}({})", wire(*input));
            let literal = |v: i64| {
                if v < 0 {
                    format!("{cast}(-{w}'d{})", v.unsigned_abs())
                } else {
                    format!("{cast}({w}'d{v})")
                }
            };
            let lo = literal(*min);
            let hi = literal(*max);
            format!("({x} < {lo}) ? {lo} : (({x} > {hi}) ? {hi} : {x})")
        }
    };
    if let Some(body) = ordered {
        writeln!(body, "        {} = {expression};", wire(id))
            .expect("writing to a String cannot fail");
    } else {
        writeln!(s, "    assign {out} = {expression};").expect("writing to a String cannot fail");
    }
    Ok(())
}

/// Define the exact divider at module scope for either assignment schedule.
fn divide(s: &mut String, p: &str, w: usize, signed: bool, modulo: bool) {
    let sign_a = if signed {
        format!("a[{}]", w - 1)
    } else {
        "1'b0".into()
    };
    let sign_b = if signed {
        format!("b[{}]", w - 1)
    } else {
        "1'b0".into()
    };
    let result = if modulo { "rem_word" } else { "quotient" };
    let negative = if modulo {
        sign_a.clone()
    } else {
        format!("({sign_a} ^ {sign_b})")
    };
    write!(
        s,
        r#"    function automatic [{high}:0] {p}_divide(input [{high}:0] a, b);
        reg [{high}:0] numerator, denominator, quotient, rem_word;
        reg [{w}:0] remainder;
        integer bit_index;
        begin
            numerator = {sign_a} ? -a : a;
            denominator = {sign_b} ? -b : b;
            quotient = 0;
            remainder = 0;
            for (bit_index = {high}; bit_index >= 0; bit_index = bit_index - 1) begin
                remainder = (remainder << 1) | numerator[bit_index];
                if (remainder >= {{1'b0, denominator}}) begin
                    remainder = remainder - {{1'b0, denominator}};
                    quotient[bit_index] = 1'b1;
                end
            end
            rem_word = remainder[{high}:0];
            {p}_divide = (b == 0) ? {w}'d0 : ({negative} ? -{result} : {result});
        end
    endfunction
"#,
        high = w - 1
    )
    .expect("writing to a String cannot fail");
}

/// Form the rounded value using the floor and residue at the original word width.
fn round(p: &str, input: &str, w: usize, shift: u32, mode: WordRounding, signed: bool) -> String {
    let negative = if signed {
        format!("{input}[{}]", w - 1)
    } else {
        "1'b0".into()
    };
    let residue = format!("{p}_residue");
    let half = format!("({shift}'d1 << {})", shift - 1);
    let increment = match mode {
        WordRounding::Floor => "1'b0".into(),
        WordRounding::TowardZero => format!("({negative} && ({residue} != 0))"),
        WordRounding::HalfUp => format!("({residue} >= {half})"),
        WordRounding::HalfEven => {
            format!("(({residue} > {half}) || (({residue} == {half}) && {p}_floor[0]))")
        }
        WordRounding::HalfAway => {
            format!("(({residue} > {half}) || (({residue} == {half}) && !{negative}))")
        }
    };
    format!("{p}_floor + {increment}")
}

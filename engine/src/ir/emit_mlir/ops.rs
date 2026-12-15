// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Width-explicit compound CIRCT operations

//! Build compound datapaths from typed HW, Comb and Seq instructions.

use std::fmt::{Arguments, Write};

/// An SSA word with its physical width and arithmetic interpretation.
#[derive(Clone)]
pub(super) struct Value {
    /// Complete MLIR SSA reference, including its leading percent sign.
    pub name: String,
    /// Physical number of bits carried by this SSA value.
    pub width: usize,
    /// Interpretation used for subsequent extension and arithmetic operations.
    pub signed: bool,
}

/// Allocate unique local SSA names while retaining every intermediate width.
pub(super) struct Net<'a> {
    text: &'a mut String,
    prefix: String,
    next: usize,
}

impl<'a> Net<'a> {
    /// Start one operation's private SSA namespace.
    pub fn new(text: &'a mut String, id: u32) -> Self {
        Self {
            text,
            prefix: format!("v{id}_compound"),
            next: 0,
        }
    }

    /// Allocate from the same sequence for ordinary words and unnamed table nodes.
    fn next_id(&mut self) -> usize {
        let id = self.next;
        self.next += 1;
        id
    }

    /// Materialise a name only when the caller needs a standalone word.
    fn word(&self, id: usize, width: usize, signed: bool) -> Value {
        Value {
            name: format!("%{}_{id}", self.prefix),
            width,
            signed,
        }
    }

    /// Emit one typed instruction and return its result word.
    fn instruction(&mut self, rhs: Arguments<'_>, width: usize, signed: bool) -> Value {
        let id = self.next_id();
        writeln!(self.text, "  %{}_{id} = {rhs}", self.prefix)
            .expect("writing to a String cannot fail");
        self.word(id, width, signed)
    }

    /// Materialise an encoded integer, without implicit scaling.
    pub fn constant(&mut self, number: i64, width: usize, signed: bool) -> Value {
        self.instruction(
            format_args!("hw.constant {number} : i{width}"),
            width,
            signed,
        )
    }

    /// Preserve low bits when narrowing and extend using the source signedness.
    pub fn resize(&mut self, input: &Value, width: usize, signed: bool) -> Value {
        let result = if width < input.width {
            self.extract(input, 0, width)
        } else if width > input.width {
            let pad = width - input.width;
            let extension = if input.signed {
                let sign = self.extract(input, input.width - 1, 1);
                self.instruction(
                    format_args!("comb.replicate {} : (i1) -> i{pad}", sign.name),
                    pad,
                    false,
                )
            } else {
                self.constant(0, pad, false)
            };
            self.concat(&[extension, input.clone()])
        } else {
            input.clone()
        };
        Value { signed, ..result }
    }

    /// Extract a packed lane or selected product bits.
    pub fn extract(&mut self, input: &Value, low: usize, width: usize) -> Value {
        assert!(width > 0 && low + width <= input.width);
        self.instruction(
            format_args!(
                "comb.extract {} from {low} : (i{}) -> i{width}",
                input.name, input.width
            ),
            width,
            false,
        )
    }

    /// Concatenate physical words from the most significant lane to the least.
    pub fn concat(&mut self, inputs: &[Value]) -> Value {
        let names = inputs
            .iter()
            .map(|v| v.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let types = inputs
            .iter()
            .map(|v| format!("i{}", v.width))
            .collect::<Vec<_>>()
            .join(", ");
        self.instruction(
            format_args!("comb.concat {names} : {types}"),
            inputs.iter().map(|v| v.width).sum(),
            false,
        )
    }

    /// Apply a same-width binary hardware instruction with wrapping arithmetic.
    pub fn binary(&mut self, op: &str, a: &Value, b: &Value) -> Value {
        assert_eq!(a.width, b.width);
        self.instruction(
            format_args!("comb.{op} {}, {} : i{}", a.name, b.name, a.width),
            a.width,
            a.signed,
        )
    }

    /// Compare raw words using an explicit signed or unsigned CIRCT predicate.
    pub fn compare(&mut self, predicate: &str, a: &Value, b: &Value) -> Value {
        assert_eq!(a.width, b.width);
        self.instruction(
            format_args!(
                "comb.icmp {predicate} {}, {} : i{}",
                a.name, b.name, a.width
            ),
            1,
            false,
        )
    }

    /// Select identically sized physical words with a Boolean control.
    pub fn select(&mut self, condition: &Value, a: &Value, b: &Value) -> Value {
        assert_eq!(a.width, b.width);
        assert_eq!(condition.width, 1);
        self.instruction(
            format_args!(
                "comb.mux {}, {}, {} : i{}",
                condition.name, a.name, b.name, a.width
            ),
            a.width,
            a.signed,
        )
    }

    /// Emit each level in ascending address order, selecting the low bit first.
    ///
    /// Leaves and muxes within one level have consecutive SSA numbers. Record
    /// the next base after extracting the selector so its ID never enters a pair.
    pub fn lookup(&mut self, index: &Value, entries: &[i64], width: usize) -> Value {
        assert!(entries.len().is_power_of_two());
        let levels = entries.len().ilog2() as usize;
        assert!(levels <= index.width);
        // Format complete lines in the hot loops to avoid nested formatting of SSA operands.
        let mut base = self.next;
        for &entry in entries {
            let id = self.next_id();
            writeln!(
                self.text,
                "  %{}_{id} = hw.constant {entry} : i{width}",
                self.prefix
            )
            .expect("writing to a String cannot fail");
        }
        for bit in 0..levels {
            let selector = self.extract(index, bit, 1);
            let next_base = self.next;
            for pair in 0..(entries.len() >> (bit + 1)) {
                let low = base + 2 * pair;
                let high = low + 1;
                let id = self.next_id();
                writeln!(
                    self.text,
                    "  %{prefix}_{id} = comb.mux {}, %{prefix}_{high}, %{prefix}_{low} : i{width}",
                    selector.name,
                    prefix = self.prefix
                )
                .expect("writing to a String cannot fail");
            }
            base = next_base;
        }
        self.word(base, width, true)
    }

    /// Declare an asynchronously reset register whose next word is defined later.
    pub fn register(&mut self, reset: &Value) -> (Value, String) {
        let next = format!("%{}_next_{}", self.prefix, self.next);
        let state = self.instruction(
            format_args!(
                "seq.firreg {next} clock %sc_clock reset async %sc_reset, {} : i{}",
                reset.name, reset.width
            ),
            reset.width,
            reset.signed,
        );
        (state, next)
    }

    /// Bind a deferred register input or the enclosing operation's result name.
    pub fn bind(&mut self, name: &str, value: &Value) {
        let zero = self.constant(0, value.width, value.signed);
        writeln!(
            self.text,
            "  {name} = comb.or {}, {} : i{}",
            value.name, zero.name, value.width
        )
        .expect("writing to a String cannot fail");
    }
}

#[cfg(test)]
mod tests {
    use super::Net;

    /// Compare whole tables with ordinary named operations, including their next consumer.
    #[test]
    fn lookup_matches_named_mux_tree_at_nonzero_offsets() {
        for bits in 0..=8 {
            let emit = |table: bool| {
                let mut text = String::new();
                let mut net = Net::new(&mut text, 17);
                let index = net.constant(3, 8, false);
                for width in [12, 24] {
                    let entries: Vec<_> = (0..1 << bits).map(|i| i64::from(i) - 127).collect();
                    let result = if table {
                        net.lookup(&index, &entries, width)
                    } else {
                        let mut words: Vec<_> = entries
                            .iter()
                            .map(|&x| net.constant(x, width, true))
                            .collect();
                        for bit in 0..bits {
                            let selector = net.extract(&index, bit, 1);
                            words = words
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|[low, high]| net.select(&selector, high, low))
                                .collect();
                        }
                        words.pop().unwrap()
                    };
                    let extended = net.resize(&result, width + 1, true);
                    net.bind(&format!("out{width}"), &extended);
                }
                text
            };
            assert_eq!(emit(true), emit(false));
        }
    }
}

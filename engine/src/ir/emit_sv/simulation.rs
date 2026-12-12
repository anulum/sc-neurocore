// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Ordered scalar simulation and temporary storage

use super::{emit_systemverilog_body, Mode, ScGraph, ScOp, ScType, SvTarget, ValueId};
use crate::ir::word::WordOp;
use std::collections::HashMap;

/// Emit a scalar graph for event simulation, evaluating word expressions in IR order.
///
/// State and delay elements remain edge-triggered. The graph verifier checks
/// definition order before any procedural assignments are emitted.
pub fn emit_simulation(graph: &ScGraph) -> Result<String, String> {
    if !graph.ops.iter().all(|op| match op {
        ScOp::Input { ty, .. } | ScOp::Constant { ty, .. } => {
            !matches!(ty, ScType::Bitstream { .. } | ScType::Vec { .. })
        }
        ScOp::Output { .. }
        | ScOp::Word { .. }
        | ScOp::State { .. }
        | ScOp::Store { .. }
        | ScOp::Check { .. } => true,
        _ => false,
    }) {
        return Err("ordered simulation requires a scalar word graph".into());
    }
    emit_systemverilog_body(
        graph,
        &SvTarget::Generic,
        "// Ordered scalar simulation\n",
        Mode::Simulation,
    )
}

/// Assign storage to combinational words in verified definition order.
///
/// All operands read outside the block must retain their final values until
/// the next evaluation. For internal uses, release a slot only after the
/// consuming assignment, including when the same operand occurs twice.
/// Every slot is an unsigned bit vector. The emitter derives each signed
/// cast from the original operand type, independently of the storage slot.
pub(super) fn allocate(graph: &ScGraph) -> HashMap<ValueId, ValueId> {
    let mut last = HashMap::new();
    for (index, op) in graph.ops.iter().enumerate() {
        let at = match op {
            ScOp::Word { op, .. } if !matches!(op, WordOp::Delay { .. }) => index,
            _ => graph.len(),
        };
        for operand in op.operands() {
            let end = last.entry(operand).or_insert(at);
            *end = (*end).max(at);
        }
    }

    let mut slots = HashMap::new();
    let mut free: HashMap<usize, Vec<ValueId>> = HashMap::new();
    for (index, operation) in graph.ops.iter().enumerate() {
        let ScOp::Word { id, op } = operation else {
            continue;
        };
        if matches!(op, WordOp::Delay { .. }) {
            continue;
        }
        let width = op.result_type().bit_width();
        let slot = if last.get(id) == Some(&graph.len()) {
            *id
        } else {
            free.entry(width).or_default().pop().unwrap_or(*id)
        };
        slots.insert(*id, slot);
        for operand in op.operands() {
            if last.get(&operand) == Some(&index) {
                last.remove(&operand);
                if let Some(&released) = slots.get(&operand) {
                    free.entry(super::find_value_width(graph, operand))
                        .or_default()
                        .push(released);
                }
            }
        }
        if !last.contains_key(id) {
            free.entry(width).or_default().push(slot);
        }
    }
    slots
}

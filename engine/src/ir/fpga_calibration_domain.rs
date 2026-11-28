// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Measured FPGA graph forms

//! Identify the complete single-block graphs that the FPGA runs measure.

use sha2::{Digest, Sha256};

use super::constant_words::constant_words;
use super::graph::{ScConst, ScGraph, ScOp, ScType, ValueId};
use super::ice40_estimate::{self, CALIBRATED_SYNAPSE_SEEDS};
use super::sv_target::{SkuKind, SvTarget};
use super::word::{WordBinaryOp, WordOp};

pub(super) const ECP5_TARGET_NAME: &str = "ecp5:LFE5U-25F-CABGA381-6";
pub(super) const ECP5_DEVICE_PART: &str = "LFE5U-25F-CABGA381-6";

/// Exact part and emission profile used by a calibration study.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CalibrationDevice {
    Ecp5,
    Zynq7000,
    ZynqUltraScalePlus,
}

impl CalibrationDevice {
    /// Canonical package and speed grade used by the physical tools.
    pub(super) fn device_part(self) -> &'static str {
        match self {
            Self::Ecp5 => ECP5_DEVICE_PART,
            Self::Zynq7000 => "xc7z020clg400-1",
            Self::ZynqUltraScalePlus => SkuKind::Zu3eg.device_part(),
        }
    }
}

/// Resolve the exact Zynq part and emitter configuration used in Vivado.
pub(super) fn calibration_device(target: &SvTarget) -> Option<CalibrationDevice> {
    match target {
        SvTarget::Zynq7 { device, .. }
            if device.eq_ignore_ascii_case(CalibrationDevice::Zynq7000.device_part()) =>
        {
            Some(CalibrationDevice::Zynq7000)
        }
        SvTarget::ZynqUltraScalePlus { clock_mhz, .. }
            if target == &SvTarget::zynq_ultrascale_plus(SkuKind::Zu3eg, *clock_mhz) =>
        {
            Some(CalibrationDevice::ZynqUltraScalePlus)
        }
        _ => None,
    }
}

/// Geometry of a graph in the calibration corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MeasuredBlock {
    Dense {
        inputs: usize,
        neurons: usize,
        width: u32,
        weight_digest: [u8; 32],
    },
    Lif {
        width: u32,
    },
    Synapse {
        length: usize,
    },
    Word {
        operator: WordBinaryOp,
        width: u32,
        signed: bool,
        operands: WordOperands,
    },
}

/// Operand topology and raw constant word in a measured add or subtract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WordOperands {
    DistinctPorts,
    SamePort,
    ConstantLeft(u64),
    ConstantRight(u64),
}

impl MeasuredBlock {
    /// Describe the normalized dot-product arithmetic and neuron word width.
    pub(super) fn dense_vivado_path_features(self) -> Option<Vec<f64>> {
        let Self::Dense {
            inputs,
            neurons,
            width,
            ..
        } = self
        else {
            return None;
        };
        let count_width = usize::BITS - inputs.leading_zeros();
        let product_width = f64::from(width) + f64::from(count_width) + 2.0;
        let neurons = neurons as f64;
        let width = f64::from(width);
        let mut features = self.calibration_features();
        let divides = f64::from(u8::from(!inputs.is_power_of_two()));
        features.extend([
            neurons * product_width * product_width * divides,
            neurons * width * width,
        ]);
        Some(features)
    }

    /// Return the inputs to the fit defined in the measurement tool.
    pub(super) fn calibration_features(self) -> Vec<f64> {
        match self {
            Self::Dense {
                inputs,
                neurons,
                width,
                ..
            } => {
                let (i, n, w) = (inputs as f64, neurons as f64, f64::from(width));
                vec![1.0, i, n, i * n, n * w]
            }
            Self::Lif { width } => {
                let w = f64::from(width);
                vec![1.0, w, w * w]
            }
            Self::Synapse { length } => {
                let counter_width = usize::BITS - length.leading_zeros();
                let odd_factor_bits = counter_width.saturating_sub(length.trailing_zeros());
                // Synthesis turns division by a power of two into a shift.
                // Other lengths retain logic for the odd factor of the divisor.
                let division = f64::from(u8::from(odd_factor_bits > 1));
                vec![
                    1.0,
                    f64::from(counter_width),
                    division,
                    division * f64::from(odd_factor_bits),
                ]
            }
            Self::Word { width, .. } => vec![1.0, f64::from(width)],
        }
    }
}

/// Find a measured block after exact graph verification.
///
/// Reuse the measured operand and parameter forms. Each target's evidence
/// determines which geometries can receive an estimate after classification.
/// Unused operations, aliased ports and detached outputs can change mapping.
pub(super) fn measured_block(graph: &ScGraph) -> Option<MeasuredBlock> {
    let [operations @ .., ScOp::Output { source, .. }] = graph.ops.as_slice() else {
        return None;
    };
    let (block, operands) = operations.split_last()?;
    if block.result_id() != *source {
        return None;
    }
    match block {
        ScOp::DenseForward {
            inputs,
            weights,
            leak,
            gain,
            params,
            ..
        } if uses_exact_operands(operands, &[*inputs, *weights, *leak, *gain])
            && ice40_estimate::dense_in_calibrated_form(
                graph,
                [*inputs, *weights, *leak, *gain],
                params,
            ) =>
        {
            Some(MeasuredBlock::Dense {
                inputs: params.n_inputs,
                neurons: params.n_neurons,
                width: params.data_width,
                weight_digest: dense_weight_digest(operands, *weights)?,
            })
        }
        ScOp::LifStep {
            current,
            leak,
            gain,
            noise,
            params,
            ..
        } if uses_exact_operands(operands, &[*current, *leak, *gain, *noise])
            && ice40_estimate::lif_in_calibrated_form(
                graph,
                [*current, *leak, *gain, *noise],
                params,
            ) =>
        {
            Some(MeasuredBlock::Lif {
                width: params.data_width,
            })
        }
        ScOp::Decode { input, .. } => synapse(graph, operands, *input),
        ScOp::Word {
            op: WordOp::Binary { kind, lhs, rhs, ty },
            ..
        } => integer_word(operands, *kind, *lhs, *rhs, ty),
        _ => None,
    }
}

fn uses_exact_operands(operations: &[ScOp], ids: &[ValueId]) -> bool {
    operations.len() == ids.len()
        && operations
            .iter()
            .all(|operation| ids.contains(&operation.result_id()))
}

fn dense_weight_digest(operands: &[ScOp], id: ValueId) -> Option<[u8; 32]> {
    let ScOp::Constant { value, ty, .. } = operands.iter().find(|op| op.result_id() == id)? else {
        return None;
    };
    let (_, words) = constant_words(value, ty).ok()?;
    let mut digest = Sha256::new();
    for word in words {
        digest.update(u16::try_from(word).ok()?.to_le_bytes());
    }
    Some(digest.finalize().into())
}

fn synapse(graph: &ScGraph, operands: &[ScOp], decoded: ValueId) -> Option<MeasuredBlock> {
    let [inputs @ .., ScOp::Encode {
        id: first,
        prob: x,
        length,
        seed: x_seed,
        ..
    }, ScOp::Encode {
        id: second,
        prob: w,
        length: w_length,
        seed: w_seed,
        ..
    }, ScOp::BitwiseAnd { id, lhs, rhs }] = operands
    else {
        return None;
    };
    let seeds = (*x_seed, *w_seed);
    let same_seeds =
        seeds == CALIBRATED_SYNAPSE_SEEDS || (seeds.1, seeds.0) == CALIBRATED_SYNAPSE_SEEDS;
    let both_encoders = (*lhs, *rhs) == (*first, *second) || (*lhs, *rhs) == (*second, *first);
    (*id == decoded
        && both_encoders
        && length == w_length
        && same_seeds
        && uses_exact_operands(inputs, &[*x, *w])
        && ice40_estimate::is_input(graph, *x, &ScType::Rate)
        && ice40_estimate::is_input(graph, *w, &ScType::Rate))
    .then_some(MeasuredBlock::Synapse { length: *length })
}

fn integer_word(
    definitions: &[ScOp],
    operator: WordBinaryOp,
    lhs: ValueId,
    rhs: ValueId,
    ty: &ScType,
) -> Option<MeasuredBlock> {
    if !matches!(operator, WordBinaryOp::Add | WordBinaryOp::Sub)
        || definitions.len() != if lhs == rhs { 1 } else { 2 }
    {
        return None;
    }
    let (width, signed) = match *ty {
        ScType::SInt { width } => (width, true),
        ScType::UInt { width } => (width, false),
        _ => return None,
    };
    let left = definitions.iter().find(|op| op.result_id() == lhs)?;
    let right = definitions.iter().find(|op| op.result_id() == rhs)?;
    let operands = match (left, right) {
        (ScOp::Input { .. }, ScOp::Input { .. }) if lhs == rhs => WordOperands::SamePort,
        (ScOp::Input { .. }, ScOp::Input { .. }) => WordOperands::DistinctPorts,
        (ScOp::Constant { value, .. }, ScOp::Input { .. }) => {
            WordOperands::ConstantLeft(raw_integer_word(value, ty)?)
        }
        (ScOp::Input { .. }, ScOp::Constant { value, .. }) => {
            WordOperands::ConstantRight(raw_integer_word(value, ty)?)
        }
        _ => return None,
    };
    Some(MeasuredBlock::Word {
        operator,
        width,
        signed,
        operands,
    })
}

fn raw_integer_word(value: &ScConst, ty: &ScType) -> Option<u64> {
    if !matches!(value, ScConst::I64(_) | ScConst::U64(_)) {
        return None;
    }
    let (_, words) = super::constant_words::constant_words(value, ty).ok()?;
    words.first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::builder::ScGraphBuilder;
    use crate::ir::emit_sv::{emit, emit_ecp5_rtl, emit_systemverilog_for_ecp5};
    use crate::ir::graph::{DenseParams, LifParams};
    use crate::ir::verify::verify;

    #[test]
    fn ecp5_uses_the_generic_logic_measured_by_its_toolchain() {
        let mut builder = ScGraphBuilder::new("word");
        let ty = ScType::UInt { width: 8 };
        let lhs = builder.input("lhs", ty.clone());
        let rhs = builder.input("rhs", ty.clone());
        let sum = builder.word(WordOp::Binary {
            kind: WordBinaryOp::Add,
            lhs,
            rhs,
            ty,
        });
        builder.output("sum", sum);
        let graph = builder.build();
        let rtl = emit_ecp5_rtl(&graph, 100).expect("valid ECP5 graph");
        let (reported_rtl, report) =
            emit_systemverilog_for_ecp5(&graph, 100).expect("valid reported ECP5 graph");
        assert_eq!(reported_rtl, rtl);
        assert_eq!(report.clock_mhz, 100);
        let part = ECP5_TARGET_NAME.strip_prefix("ecp5:").expect("ECP5 target");
        let header = format!("// Target: Lattice ECP5, part={part}, clock=100 MHz\n\n");
        assert!(rtl.contains(&header));
        assert_eq!(
            rtl.replacen(&header, "", 1),
            emit(&graph).expect("valid generic graph")
        );
        assert_eq!(
            emit_ecp5_rtl(&graph, 0).expect_err("clock should be rejected"),
            "clock_mhz must be positive"
        );
    }

    #[test]
    fn only_the_measured_parts_and_emitter_settings_match() {
        for (target, expected) in [
            ("zynq7:XC7Z020CLG400-1", Some(CalibrationDevice::Zynq7000)),
            ("zynq7:xc7z020clg400-2", None),
            ("zynq7:xc7z020clg484-1", None),
            (
                "zynq-ultrascale-plus:ZU3EG",
                Some(CalibrationDevice::ZynqUltraScalePlus),
            ),
            ("zynq-ultrascale-plus:ZU9EG", None),
        ] {
            let target = SvTarget::from_spec(target, 100).expect("valid Zynq target");
            assert_eq!(calibration_device(&target), expected);
        }
        let mut customized = SvTarget::zynq_ultrascale_plus(SkuKind::Zu3eg, 100);
        if let SvTarget::ZynqUltraScalePlus { dsp_budget, .. } = &mut customized {
            *dsp_budget = 1;
        }
        assert_eq!(calibration_device(&customized), None);
        assert_eq!(calibration_device(&SvTarget::Generic), None);
    }

    #[test]
    fn four_port_lif_matches_the_corpus_but_an_aliased_input_does_not() {
        for (width, aliased) in [(10, false), (16, false), (16, true)] {
            let mut builder = ScGraphBuilder::new("lif");
            let word = ScType::FixedPoint { width, frac: 8 };
            let current = builder.input("current", word.clone());
            let leak = builder.input("leak", word.clone());
            let gain = builder.input("gain", word.clone());
            let noise = builder.input("noise", word);
            let spike = builder.lif_step(
                current,
                leak,
                gain,
                if aliased { current } else { noise },
                LifParams {
                    data_width: width,
                    fraction: 8,
                    v_rest: 0,
                    v_reset: 0,
                    v_threshold: 256,
                    refractory_period: 7,
                },
            );
            builder.output("spike", spike);
            let graph = builder.build();
            assert!(verify(&graph).is_ok());
            let expected = (!aliased).then_some(MeasuredBlock::Lif { width });
            assert_eq!(measured_block(&graph), expected);
            if width == 10 {
                assert!(matches!(
                    ice40_estimate::estimate(&graph),
                    ice40_estimate::Ice40Estimate::Unavailable { .. }
                ));
            }
        }
    }

    #[test]
    fn the_decoder_must_consume_the_two_encoder_product() {
        for (length, alias, bypass, extra_output) in [
            (100, false, false, false),
            (256, false, false, false),
            (256, true, false, false),
            (256, false, true, false),
            (256, false, false, true),
        ] {
            let mut builder = ScGraphBuilder::new("synapse");
            let x = builder.input("x_prob", ScType::Rate);
            let w = builder.input("w_prob", ScType::Rate);
            let first = builder.encode(x, length, 0xACE1);
            let second = builder.encode(w, length, 0xBEEF);
            let product = builder.bitwise_and(first, if alias { first } else { second });
            if extra_output {
                builder.output("unused", product);
            }
            let rate = builder.decode(if bypass { first } else { product });
            builder.output("rate", rate);
            let graph = builder.build();
            assert!(verify(&graph).is_ok());
            let expected =
                (!alias && !bypass && !extra_output).then_some(MeasuredBlock::Synapse { length });
            assert_eq!(measured_block(&graph), expected);
        }
    }

    #[test]
    fn dense_coverage_distinguishes_encoded_weight_matrices() {
        let graph = |first_weight: f64| {
            let mut builder = ScGraphBuilder::new("dense");
            let rate_vector = |count| ScType::Vec {
                element: Box::new(ScType::Rate),
                count,
            };
            let inputs = builder.input("inputs", rate_vector(2));
            let weights = builder.constant(
                ScConst::F64Vec(vec![first_weight, 0.68, 0.32, 0.95]),
                rate_vector(4),
            );
            let word = ScType::FixedPoint { width: 16, frac: 8 };
            let leak = builder.constant(ScConst::I64(16), word.clone());
            let gain = builder.constant(ScConst::I64(256), word);
            let result = builder.dense_forward(
                inputs,
                weights,
                leak,
                gain,
                DenseParams {
                    n_inputs: 2,
                    n_neurons: 2,
                    data_width: 16,
                    stream_length: 7,
                    input_seed_base: 0x1234,
                    weight_seed_base: 0x1235,
                    y_min: 0,
                    y_max: 300,
                },
            );
            builder.output("spikes", result);
            let graph = builder.build();
            assert!(verify(&graph).is_ok());
            graph
        };
        let expected = Some(MeasuredBlock::Dense {
            inputs: 2,
            neurons: 2,
            width: 16,
            weight_digest: [
                86, 8, 190, 244, 228, 127, 147, 225, 137, 234, 189, 1, 152, 64, 157, 96, 193, 186,
                51, 24, 153, 190, 121, 145, 132, 109, 78, 72, 128, 161, 245, 153,
            ],
        });
        assert_eq!(measured_block(&graph(0.05)), expected);
        assert_eq!(measured_block(&graph(0.0501)), expected);
        assert_ne!(measured_block(&graph(0.06)), expected);
    }

    #[test]
    fn model_inputs_follow_the_published_graph_geometry() {
        for (block, expected) in [
            (
                MeasuredBlock::Dense {
                    inputs: 4,
                    neurons: 3,
                    width: 16,
                    weight_digest: [0; 32],
                },
                vec![1.0, 4.0, 3.0, 12.0, 48.0],
            ),
            (MeasuredBlock::Lif { width: 10 }, vec![1.0, 10.0, 100.0]),
            (
                MeasuredBlock::Synapse { length: 100 },
                vec![1.0, 7.0, 1.0, 5.0],
            ),
            (
                MeasuredBlock::Synapse { length: 128 },
                vec![1.0, 8.0, 0.0, 0.0],
            ),
            (
                MeasuredBlock::Word {
                    operator: WordBinaryOp::Sub,
                    width: 16,
                    signed: true,
                    operands: WordOperands::ConstantRight(255),
                },
                vec![1.0, 16.0],
            ),
        ] {
            assert_eq!(block.calibration_features(), expected);
        }
    }

    #[test]
    fn a_word_keeps_operand_identity_and_uses_encoded_constant_bits() {
        for operands in [
            WordOperands::DistinctPorts,
            WordOperands::SamePort,
            WordOperands::ConstantLeft(240),
            WordOperands::ConstantRight(240),
        ] {
            let mut builder = ScGraphBuilder::new("word");
            let ty = ScType::SInt { width: 8 };
            let a = builder.input("a", ty.clone());
            let (lhs, rhs) = match operands {
                WordOperands::DistinctPorts => (a, builder.input("b", ty.clone())),
                WordOperands::SamePort => (a, a),
                WordOperands::ConstantLeft(_) => {
                    (builder.constant(ScConst::I64(-16), ty.clone()), a)
                }
                WordOperands::ConstantRight(_) => {
                    (a, builder.constant(ScConst::I64(-16), ty.clone()))
                }
            };
            let result = builder.word(WordOp::Binary {
                kind: WordBinaryOp::Sub,
                lhs,
                rhs,
                ty,
            });
            builder.output("y", result);
            let graph = builder.build();
            assert!(verify(&graph).is_ok());
            assert_eq!(
                measured_block(&graph),
                Some(MeasuredBlock::Word {
                    operator: WordBinaryOp::Sub,
                    width: 8,
                    signed: true,
                    operands,
                })
            );
        }
    }
}

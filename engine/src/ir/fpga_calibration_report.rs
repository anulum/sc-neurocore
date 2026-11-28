// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Calibrated FPGA report selection

//! Select a validated estimate for an exact device and measured graph shape.

use super::fpga_calibration_data::CALIBRATIONS;
use super::fpga_calibration_domain::{
    measured_block, CalibrationDevice, MeasuredBlock, WordOperands,
};
use super::fpga_calibration_model::{FpgaCalibrationModel, FpgaResourceBounds, MemoryUnit};
use super::graph::ScGraph;
use super::word::WordBinaryOp;

/// Runtime graph shape admitted by the verified measurements.
pub(super) struct CalibratedShape {
    pub block: MeasuredBlock,
    pub has_internal_path: bool,
}

/// Record a Dense shape, including the exact quantized weight digest.
pub(super) const fn dense_shape(
    inputs: usize,
    neurons: usize,
    width: u32,
    weight_digest: [u8; 32],
    has_internal_path: bool,
) -> CalibratedShape {
    CalibratedShape {
        block: MeasuredBlock::Dense {
            inputs,
            neurons,
            width,
            weight_digest,
        },
        has_internal_path,
    }
}

/// Record a measured LIF datapath width and its timing availability.
pub(super) const fn lif_shape(width: u32, has_internal_path: bool) -> CalibratedShape {
    CalibratedShape {
        block: MeasuredBlock::Lif { width },
        has_internal_path,
    }
}

/// Record a measured synapse stream length and its timing availability.
pub(super) const fn synapse_shape(length: usize, has_internal_path: bool) -> CalibratedShape {
    CalibratedShape {
        block: MeasuredBlock::Synapse { length },
        has_internal_path,
    }
}

/// Record a measured arithmetic datapath and its exact operand topology.
pub(super) const fn word_shape(
    operator: WordBinaryOp,
    width: u32,
    signed: bool,
    operands: WordOperands,
    has_internal_path: bool,
) -> CalibratedShape {
    CalibratedShape {
        block: MeasuredBlock::Word {
            operator,
            width,
            signed,
            operands,
        },
        has_internal_path,
    }
}

/// A device's fit, provenance and admitted graph shapes.
pub(super) struct TargetCalibration<'a> {
    pub device: CalibrationDevice,
    pub toolchain: &'a str,
    pub dense_vivado_paths: bool,
    pub division_timing_floor_ns: Option<f64>,
    pub shapes: &'a [CalibratedShape],
    pub model: FpgaCalibrationModel<'a>,
}

/// Model output with the units and constraint of its measured device.
#[derive(Debug, PartialEq)]
pub struct CalibratedFpgaReport<'a> {
    /// Toolchain used for the native calibration run.
    pub toolchain: &'a str,
    /// Clock constraint used for out-of-context routing.
    pub reference_clock_mhz: u32,
    /// Measured graph family.
    pub block: &'static str,
    /// Device-specific unit for mapped logic.
    pub logic_unit: &'static str,
    /// Device-specific unit for embedded memory.
    pub memory_unit: &'static str,
    /// Upper bounds for the exact matched geometry.
    pub bounds: FpgaResourceBounds,
}

/// Consult the embedded measurements after the emitter verifies the graph.
pub(super) fn calibrated_report_for_graph(
    graph: &ScGraph,
    device: CalibrationDevice,
    clock_mhz: u32,
) -> Option<CalibratedFpgaReport<'static>> {
    calibrated_report(device, measured_block(graph)?, clock_mhz, CALIBRATIONS)
}

/// Look up a graph shape in the validated fits for its exact device.
pub(super) fn calibrated_report<'a>(
    device: CalibrationDevice,
    block: MeasuredBlock,
    requested_clock_mhz: u32,
    calibrations: &[TargetCalibration<'a>],
) -> Option<CalibratedFpgaReport<'a>> {
    let mut matches = calibrations
        .iter()
        .filter(|entry| entry.device == device)
        .flat_map(|entry| {
            entry
                .shapes
                .iter()
                .filter(move |shape| shape.block == block)
                .map(move |shape| (entry, shape))
        });
    let (entry, shape) = matches.next()?;
    if matches.next().is_some() {
        return None;
    }
    let mut model = entry.model;
    if !shape.has_internal_path {
        model.internal_period_ns = None;
    }
    let (logic_unit, memory_unit, granularity) = match device {
        CalibrationDevice::Ecp5 => ("TRELLIS_COMB", "DP16KD", MemoryUnit::Block),
        CalibrationDevice::Zynq7000 => ("Slice LUT", "BRAM36 tile", MemoryUnit::HalfBlock),
        CalibrationDevice::ZynqUltraScalePlus => ("CLB LUT", "BRAM36 tile", MemoryUnit::HalfBlock),
    };
    if model.memory_unit != granularity {
        return None;
    }
    let path_features = if entry.dense_vivado_paths {
        Some(block.dense_vivado_path_features()?)
    } else {
        None
    };
    let mut bounds = model.evaluate(
        &block.calibration_features(),
        path_features.as_deref(),
        requested_clock_mhz,
    )?;
    if matches!(block, MeasuredBlock::Synapse { length } if !length.is_power_of_two()) {
        if let (Some(period), Some(floor)) = (
            bounds.internal_period_ns.as_mut(),
            entry.division_timing_floor_ns,
        ) {
            *period = period.max(floor);
        }
    }
    Some(CalibratedFpgaReport {
        toolchain: entry.toolchain,
        reference_clock_mhz: model.reference_clock_mhz,
        block: block_name(block)?,
        logic_unit,
        memory_unit,
        bounds,
    })
}

fn block_name(block: MeasuredBlock) -> Option<&'static str> {
    match block {
        MeasuredBlock::Dense { .. } => Some("dense"),
        MeasuredBlock::Lif { .. } => Some("lif"),
        MeasuredBlock::Synapse { .. } => Some("synapse"),
        MeasuredBlock::Word {
            operator: WordBinaryOp::Add,
            ..
        } => Some("word_add"),
        MeasuredBlock::Word {
            operator: WordBinaryOp::Sub,
            ..
        } => Some("word_sub"),
        MeasuredBlock::Word { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::fpga_calibration_domain::WordOperands;

    const PORTS: MeasuredBlock = MeasuredBlock::Word {
        operator: WordBinaryOp::Add,
        width: 8,
        signed: false,
        operands: WordOperands::DistinctPorts,
    };
    const ALIAS: MeasuredBlock = MeasuredBlock::Word {
        operator: WordBinaryOp::Add,
        width: 8,
        signed: false,
        operands: WordOperands::SamePort,
    };
    const SHAPES: &[CalibratedShape] = &[
        CalibratedShape {
            block: PORTS,
            has_internal_path: true,
        },
        CalibratedShape {
            block: ALIAS,
            has_internal_path: false,
        },
    ];

    fn calibration() -> TargetCalibration<'static> {
        TargetCalibration {
            device: CalibrationDevice::Zynq7000,
            toolchain: "unit control",
            dense_vivado_paths: false,
            division_timing_floor_ns: None,
            shapes: SHAPES,
            model: FpgaCalibrationModel {
                memory_unit: MemoryUnit::HalfBlock,
                reference_clock_mhz: 100,
                logic: &[1.0, 1.0],
                registers: &[0.0, 0.0],
                memory_units: &[0.0, 0.0],
                dsps: &[0.0, 0.0],
                internal_period_ns: Some(&[1.0, 0.5]),
            },
        }
    }

    #[test]
    fn division_floor_respects_measured_shapes_and_clock() {
        let device = CalibrationDevice::ZynqUltraScalePlus;
        let shift = MeasuredBlock::Synapse { length: 64 };
        let divide = MeasuredBlock::Synapse { length: 700 };
        let untimed = MeasuredBlock::Synapse { length: 735 };
        let shapes = [
            CalibratedShape {
                block: shift,
                has_internal_path: true,
            },
            CalibratedShape {
                block: divide,
                has_internal_path: true,
            },
            CalibratedShape {
                block: untimed,
                has_internal_path: false,
            },
        ];
        let data = [TargetCalibration {
            device,
            division_timing_floor_ns: Some(6.9),
            shapes: &shapes,
            model: FpgaCalibrationModel {
                logic: &[1.0, 0.0, 0.0, 0.0],
                registers: &[0.0; 4],
                memory_units: &[0.0; 4],
                dsps: &[0.0; 4],
                internal_period_ns: Some(&[4.0, 0.0, 0.0, 0.0]),
                ..calibration().model
            },
            ..calibration()
        }];
        for (block, mhz, expected) in [
            (shift, 100, Some(4.0)),
            (divide, 100, Some(6.9)),
            (divide, 125, None),
            (untimed, 100, None),
        ] {
            let report = calibrated_report(device, block, mhz, &data).expect("measured synapse");
            assert_eq!(report.bounds.logic, 1);
            assert_eq!(report.bounds.internal_period_ns, expected);
        }
    }

    #[test]
    fn vivado_dense_uses_normalization_features_for_logic_and_timing() {
        let normalize = MeasuredBlock::Dense {
            inputs: 5,
            neurons: 8,
            width: 22,
            weight_digest: [0; 32],
        };
        let shift = MeasuredBlock::Dense {
            inputs: 4,
            neurons: 8,
            width: 22,
            weight_digest: [1; 32],
        };
        let shapes = [normalize, shift].map(|block| CalibratedShape {
            block,
            has_internal_path: true,
        });
        let data = [TargetCalibration {
            dense_vivado_paths: true,
            shapes: &shapes,
            model: FpgaCalibrationModel {
                logic: &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                registers: &[0.0, 0.0, 1.0, 0.0, 0.0],
                memory_units: &[0.0; 5],
                dsps: &[0.0, 1.0, 0.0, 0.0, 0.0],
                internal_period_ns: Some(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.125]),
                ..calibration().model
            },
            ..calibration()
        }];
        let device = CalibrationDevice::Zynq7000;
        let normalized = calibrated_report(device, normalize, 100, &data).expect("measured Dense");
        let shifted = calibrated_report(device, shift, 100, &data).expect("measured Dense");
        assert_eq!(normalized.bounds.logic, 5833);
        assert_eq!(shifted.bounds.logic, 1);
        assert_eq!(normalized.bounds.registers, 8);
        assert_eq!(normalized.bounds.dsps, 5);
        assert_eq!(shifted.bounds.dsps, 4);
        assert_eq!(normalized.bounds.internal_period_ns, Some(484.0));
        assert_eq!(shifted.bounds.internal_period_ns, Some(484.0));
    }

    #[test]
    fn estimates_keep_the_device_and_measured_operand_form() {
        let data = [calibration()];
        let zynq = CalibrationDevice::Zynq7000;
        let port_result = calibrated_report(zynq, PORTS, 100, &data).expect("measured form");
        assert_eq!(port_result.logic_unit, "Slice LUT");
        assert_eq!(port_result.memory_unit, "BRAM36 tile");
        assert_eq!(port_result.bounds.logic, 9);
        assert_eq!(port_result.bounds.internal_period_ns, Some(5.0));
        let alias_result = calibrated_report(zynq, ALIAS, 100, &data).expect("measured area");
        assert_eq!(alias_result.bounds.logic, 9);
        assert_eq!(alias_result.bounds.internal_period_ns, None);
        assert!(calibrated_report(CalibrationDevice::Ecp5, PORTS, 100, &data).is_none());
        let unmeasured = MeasuredBlock::Word {
            operator: WordBinaryOp::Add,
            width: 9,
            signed: false,
            operands: WordOperands::DistinctPorts,
        };
        assert!(calibrated_report(zynq, unmeasured, 100, &data).is_none());
        assert!(calibrated_report(zynq, PORTS, 100, &[calibration(), calibration()]).is_none());
        let mut wrong_memory_unit = calibration();
        wrong_memory_unit.model.memory_unit = MemoryUnit::Block;
        assert!(calibrated_report(zynq, PORTS, 100, &[wrong_memory_unit]).is_none());
    }
}

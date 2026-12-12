// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Compute-graph IR PyO3 bindings

//! Python bindings for constructing, verifying, serialising, and emitting SC IR graphs.

use crate::ir;
use crate::ir::emit_sv::{CalibratedFpgaReport, Ecp5ResourceReport, TargetResourceReport};
use crate::ir::ice40_estimate::{self, Ice40Estimate, Ice40Report};
use crate::ir::sv_target::SvTarget;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Register the compute-graph IR classes and functions on the Python extension module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyScGraph>()?;
    m.add_class::<PyScGraphBuilder>()?;
    m.add_function(wrap_pyfunction!(ir_verify, m)?)?;
    m.add_function(wrap_pyfunction!(ir_print, m)?)?;
    m.add_function(wrap_pyfunction!(ir_parse, m)?)?;
    m.add_function(wrap_pyfunction!(ir_emit_sv, m)?)?;
    m.add_function(wrap_pyfunction!(ir_emit_simulation_sv, m)?)?;
    m.add_function(wrap_pyfunction!(ir_emit_sv_with_target, m)?)?;
    m.add_function(wrap_pyfunction!(ir_emit_mlir, m)?)?;
    Ok(())
}

// IR bridge

#[pyclass(name = "ScGraph", module = "sc_neurocore_engine.sc_neurocore_engine")]
pub struct PyScGraph {
    inner: ir::graph::ScGraph,
}

#[pymethods]
impl PyScGraph {
    /// Number of operations in the graph.
    fn len(&self) -> usize {
        self.inner.len()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Whether the graph is empty.
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Graph name.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Exact UTF-8 provenance, or None for graphs without a source binding.
    #[getter]
    fn source_payload(&self) -> Option<&str> {
        self.inner
            .source
            .as_ref()
            .map(|source| source.payload.as_str())
    }

    /// SHA-256 of the exact provenance bytes, without an authentication claim.
    #[getter]
    fn source_sha256(&self) -> Option<&str> {
        self.inner
            .source
            .as_ref()
            .map(|source| source.source_sha256.as_str())
    }

    /// SHA-256 of canonical graph text excluding provenance.
    #[getter]
    fn source_graph_sha256(&self) -> Option<&str> {
        self.inner
            .source
            .as_ref()
            .map(|source| source.graph_sha256.as_str())
    }

    /// Number of input ports.
    fn num_inputs(&self) -> usize {
        self.inner.inputs().len()
    }

    /// Number of output ports.
    fn num_outputs(&self) -> usize {
        self.inner.outputs().len()
    }

    fn __repr__(&self) -> String {
        format!("ScGraph('{}', ops={})", self.inner.name, self.inner.len())
    }
}

#[pyclass(
    name = "ScGraphBuilder",
    module = "sc_neurocore_engine.sc_neurocore_engine"
)]
pub struct PyScGraphBuilder {
    inner: Option<ir::builder::ScGraphBuilder>,
}

impl PyScGraphBuilder {
    fn builder_mut(&mut self) -> PyResult<&mut ir::builder::ScGraphBuilder> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("Builder already consumed by build()."))
    }
}

#[pymethods]
impl PyScGraphBuilder {
    #[new]
    fn new(name: String) -> Self {
        Self {
            inner: Some(ir::builder::ScGraphBuilder::new(name)),
        }
    }

    /// Bind exact source provenance after appending all graph operations.
    fn bind_source(&mut self, payload: String) -> PyResult<()> {
        self.builder_mut()?
            .bind_source(payload)
            .map_err(PyValueError::new_err)
    }

    /// Declare current register storage reset to an earlier exact-type constant.
    fn state(&mut self, initial: u32, ty: &str) -> PyResult<u32> {
        let ty = parse_sc_type(ty)?;
        Ok(self.builder_mut()?.state(ir::graph::ValueId(initial), ty).0)
    }

    /// Bind an atomic next-state update; false enable holds and reset always wins.
    #[pyo3(signature = (state, next, enable=None))]
    fn store(&mut self, state: u32, next: u32, enable: Option<u32>) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .store(
                ir::graph::ValueId(state),
                ir::graph::ValueId(next),
                enable.map(ir::graph::ValueId),
            )
            .0)
    }

    /// Append an effectful Boolean simulation check, excluded from synthesis.
    #[pyo3(signature = (condition, kind="overflow", enable=None))]
    fn runtime_check(&mut self, condition: u32, kind: &str, enable: Option<u32>) -> PyResult<u32> {
        let kind = kind.parse().map_err(PyValueError::new_err)?;
        self.builder_mut()?
            .runtime_check(
                ir::graph::ValueId(condition),
                kind,
                enable.map(ir::graph::ValueId),
            )
            .map(|id| id.0)
            .map_err(|error| PyOverflowError::new_err(error.to_string()))
    }

    /// Capture a full integer word for one clock with asynchronous active-low zero reset.
    fn word_delay(&mut self, input: u32, ty: &str) -> PyResult<u32> {
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word_delay(ir::graph::ValueId(input), ty)
            .0)
    }

    /// Append raw arithmetic with explicit, identical operand and result types.
    fn word_binary(&mut self, kind: &str, lhs: u32, rhs: u32, ty: &str) -> PyResult<u32> {
        let kind = kind.parse().map_err(PyValueError::new_err)?;
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Binary {
                kind,
                lhs: ir::graph::ValueId(lhs),
                rhs: ir::graph::ValueId(rhs),
                ty,
            })
            .0)
    }

    /// Append two's-complement negation or bitwise complement.
    fn word_unary(&mut self, kind: &str, input: u32, ty: &str) -> PyResult<u32> {
        let kind = kind.parse().map_err(PyValueError::new_err)?;
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Unary {
                kind,
                input: ir::graph::ValueId(input),
                ty,
            })
            .0)
    }

    /// Compare integer words using their declared signedness.
    fn word_compare(&mut self, predicate: &str, lhs: u32, rhs: u32) -> PyResult<u32> {
        let predicate = predicate.parse().map_err(PyValueError::new_err)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Compare {
                predicate,
                lhs: ir::graph::ValueId(lhs),
                rhs: ir::graph::ValueId(rhs),
            })
            .0)
    }

    /// Change integer width, extending according to the input signedness.
    fn word_resize(&mut self, input: u32, ty: &str) -> PyResult<u32> {
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Resize {
                input: ir::graph::ValueId(input),
                ty,
            })
            .0)
    }

    /// Change scalar interpretation without changing physical bits.
    fn word_bitcast(&mut self, input: u32, ty: &str) -> PyResult<u32> {
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Bitcast {
                input: ir::graph::ValueId(input),
                ty,
            })
            .0)
    }

    /// Select identically typed scalar words with a Boolean condition.
    fn word_select(
        &mut self,
        condition: u32,
        when_true: u32,
        when_false: u32,
        ty: &str,
    ) -> PyResult<u32> {
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Select {
                condition: ir::graph::ValueId(condition),
                when_true: ir::graph::ValueId(when_true),
                when_false: ir::graph::ValueId(when_false),
                ty,
            })
            .0)
    }

    /// Divide by a power of two using a named rounding rule.
    fn word_round(&mut self, input: u32, shift: u32, mode: &str, ty: &str) -> PyResult<u32> {
        let mode = mode.parse().map_err(PyValueError::new_err)?;
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Round {
                input: ir::graph::ValueId(input),
                shift,
                mode,
                ty,
            })
            .0)
    }

    /// Saturate integer words to ordered, inclusive literal bounds.
    fn word_clamp(&mut self, input: u32, min: i64, max: i64, ty: &str) -> PyResult<u32> {
        let ty = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .word(ir::word::WordOp::Clamp {
                input: ir::graph::ValueId(input),
                min,
                max,
                ty,
            })
            .0)
    }

    /// Add a typed input port. Returns value ID.
    fn input(&mut self, name: &str, ty: &str) -> PyResult<u32> {
        let sc_type = parse_sc_type(ty)?;
        Ok(self.builder_mut()?.input(name, sc_type).0)
    }

    /// Add an output port forwarding a value.
    fn output(&mut self, name: &str, source_id: u32) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .output(name, ir::graph::ValueId(source_id))
            .0)
    }

    /// Add a float constant.
    fn constant_f64(&mut self, value: f64, ty: &str) -> PyResult<u32> {
        let sc_type = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .constant(ir::graph::ScConst::F64(value), sc_type)
            .0)
    }

    /// Add an integer constant.
    fn constant_i64(&mut self, value: i64, ty: &str) -> PyResult<u32> {
        let sc_type = parse_sc_type(ty)?;
        Ok(self
            .builder_mut()?
            .constant(ir::graph::ScConst::I64(value), sc_type)
            .0)
    }

    /// Add a float-vector constant.
    fn constant_f64_vec(&mut self, values: Vec<f64>, ty: &str) -> PyResult<u32> {
        let sc_type = match parse_sc_type(ty)? {
            vector @ ir::graph::ScType::Vec { .. } => vector,
            element => ir::graph::ScType::Vec {
                element: Box::new(element),
                count: values.len(),
            },
        };
        Ok(self
            .builder_mut()?
            .constant(ir::graph::ScConst::F64Vec(values), sc_type)
            .0)
    }

    /// Add a single Kuramoto integration step over an explicit coupling matrix.
    ///
    /// `phases_id` and `omega_id` are length-`N` vector constants; `coupling_id`
    /// is the row-major `N×N` matrix `K_nm`. `dt` is the Euler step.
    fn kuramoto_step(
        &mut self,
        phases_id: u32,
        omega_id: u32,
        coupling_id: u32,
        dt: f64,
    ) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .kuramoto_step(
                ir::graph::ValueId(phases_id),
                ir::graph::ValueId(omega_id),
                ir::graph::ValueId(coupling_id),
                dt,
            )
            .0)
    }

    /// Add a degree-normalised graph aggregation over an explicit adjacency matrix.
    ///
    /// `features_id` is the `n_nodes × n_features` (node-major) constant vector and
    /// `adjacency_id` the row-major `n_nodes × n_nodes` matrix.
    fn graph_forward(
        &mut self,
        features_id: u32,
        adjacency_id: u32,
        n_nodes: usize,
        n_features: usize,
    ) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .graph_forward(
                ir::graph::ValueId(features_id),
                ir::graph::ValueId(adjacency_id),
                n_nodes,
                n_features,
            )
            .0)
    }

    /// Add a single-head scaled-dot-product softmax attention op.
    ///
    /// `q_id` is `q_rows × dim_k`, `k_id` is `k_rows × dim_k` and `v_id` is
    /// `k_rows × v_cols` (row-major constant vectors); shapes are inferred from
    /// their lengths and `dim_k` at emit time.
    fn softmax_attention(
        &mut self,
        q_id: u32,
        k_id: u32,
        v_id: u32,
        dim_k: usize,
    ) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .softmax_attention(
                ir::graph::ValueId(q_id),
                ir::graph::ValueId(k_id),
                ir::graph::ValueId(v_id),
                dim_k,
            )
            .0)
    }

    /// Add a Bernoulli encode operation.
    fn encode(&mut self, prob_id: u32, length: usize, seed: u64) -> PyResult<u32> {
        let seed = u16::try_from(seed)
            .map_err(|_| PyValueError::new_err(format!("Seed out of range for u16: {seed}")))?;
        Ok(self
            .builder_mut()?
            .encode(ir::graph::ValueId(prob_id), length, seed)
            .0)
    }

    /// Add a bitwise AND (SC multiply).
    fn bitwise_and(&mut self, lhs_id: u32, rhs_id: u32) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .bitwise_and(ir::graph::ValueId(lhs_id), ir::graph::ValueId(rhs_id))
            .0)
    }

    /// Add a popcount operation.
    fn popcount(&mut self, input_id: u32) -> PyResult<u32> {
        Ok(self.builder_mut()?.popcount(ir::graph::ValueId(input_id)).0)
    }

    /// Decode binary observations to a Q8.8 probability.
    fn decode(&mut self, input_id: u32) -> PyResult<u32> {
        Ok(self.builder_mut()?.decode(ir::graph::ValueId(input_id)).0)
    }

    /// Add a LIF neuron step.
    #[pyo3(signature = (
        current_id,
        leak_id,
        gain_id,
        noise_id,
        data_width=16,
        fraction=8,
        v_rest=0,
        v_reset=0,
        v_threshold=256,
        refractory_period=2
    ))]
    #[allow(clippy::too_many_arguments)]
    fn lif_step(
        &mut self,
        current_id: u32,
        leak_id: u32,
        gain_id: u32,
        noise_id: u32,
        data_width: u32,
        fraction: u32,
        v_rest: i64,
        v_reset: i64,
        v_threshold: i64,
        refractory_period: u32,
    ) -> PyResult<u32> {
        let params = ir::graph::LifParams {
            data_width,
            fraction,
            v_rest,
            v_reset,
            v_threshold,
            refractory_period,
        };
        Ok(self
            .builder_mut()?
            .lif_step(
                ir::graph::ValueId(current_id),
                ir::graph::ValueId(leak_id),
                ir::graph::ValueId(gain_id),
                ir::graph::ValueId(noise_id),
                params,
            )
            .0)
    }

    /// Add a dense layer forward pass.
    #[pyo3(signature = (
        inputs_id,
        weights_id,
        leak_id,
        gain_id,
        n_inputs=3,
        n_neurons=7,
        data_width=16,
        stream_length=1024,
        seed_base=0xACE1u64,
        y_min=0,
        y_max=256
    ))]
    #[allow(clippy::too_many_arguments)]
    fn dense_forward(
        &mut self,
        inputs_id: u32,
        weights_id: u32,
        leak_id: u32,
        gain_id: u32,
        n_inputs: usize,
        n_neurons: usize,
        data_width: u32,
        stream_length: usize,
        seed_base: u64,
        y_min: i64,
        y_max: i64,
    ) -> PyResult<u32> {
        let input_seed_base = u16::try_from(seed_base).map_err(|_| {
            PyValueError::new_err(format!("seed_base out of range for u16: {seed_base}"))
        })?;
        let params = ir::graph::DenseParams {
            n_inputs,
            n_neurons,
            data_width,
            stream_length,
            input_seed_base,
            weight_seed_base: input_seed_base.wrapping_add(1),
            y_min,
            y_max,
        };
        Ok(self
            .builder_mut()?
            .dense_forward(
                ir::graph::ValueId(inputs_id),
                ir::graph::ValueId(weights_id),
                ir::graph::ValueId(leak_id),
                ir::graph::ValueId(gain_id),
                params,
            )
            .0)
    }

    /// Add a scale (multiply by constant factor) operation.
    fn scale(&mut self, input_id: u32, factor: f64) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .scale(ir::graph::ValueId(input_id), factor)
            .0)
    }

    /// Add an offset (add constant) operation.
    fn offset(&mut self, input_id: u32, offset_val: f64) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .offset(ir::graph::ValueId(input_id), offset_val)
            .0)
    }

    /// Divide a packed unsigned bit pattern by a positive constant; return u64 bits.
    fn div_const(&mut self, input_id: u32, divisor: u64) -> PyResult<u32> {
        Ok(self
            .builder_mut()?
            .div_const(ir::graph::ValueId(input_id), divisor)
            .0)
    }

    /// Consume the builder and return a graph.
    fn build(&mut self) -> PyResult<PyScGraph> {
        let builder = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("Builder already consumed by build()."))?;
        Ok(PyScGraph {
            inner: builder.build(),
        })
    }
}

/// Verify an IR graph. Returns None on success, or a list of error strings.
#[pyfunction]
fn ir_verify(graph: PyRef<'_, PyScGraph>) -> Option<Vec<String>> {
    match ir::verify::verify(&graph.inner) {
        Ok(()) => None,
        Err(errors) => Some(errors.iter().map(|e| e.to_string()).collect()),
    }
}

/// Print an IR graph to its stable text format.
#[pyfunction]
fn ir_print(graph: PyRef<'_, PyScGraph>) -> String {
    ir::printer::print(&graph.inner)
}

/// Parse an IR graph from text format.
#[pyfunction]
fn ir_parse(text: &str) -> PyResult<PyScGraph> {
    ir::parser::parse(text)
        .map(|graph| PyScGraph { inner: graph })
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Emit SystemVerilog from an IR graph.
#[pyfunction]
fn ir_emit_sv(graph: PyRef<'_, PyScGraph>) -> PyResult<String> {
    ir::emit_sv::emit(&graph.inner).map_err(PyValueError::new_err)
}

/// Emit ordered scalar logic for event simulation.
#[pyfunction]
fn ir_emit_simulation_sv(graph: PyRef<'_, PyScGraph>) -> PyResult<String> {
    ir::emit_sv::emit_simulation(&graph.inner).map_err(PyValueError::new_err)
}

/// Emit SystemVerilog for a device target with that target's report.
///
/// iCE40 and ECP5 use their device-specific reports. Zynq exposes its
/// planning fields and includes calibrated device bounds when available.
/// An unknown name or zero clock raises `ValueError`.
#[pyfunction]
fn ir_emit_sv_with_target<'py>(
    py: Python<'py>,
    graph: PyRef<'_, PyScGraph>,
    target: &str,
    clock_mhz: u32,
) -> PyResult<(String, Bound<'py, PyDict>)> {
    if target == ice40_estimate::TARGET_NAME {
        let (systemverilog, report) =
            ir::emit_sv::emit_systemverilog_for_ice40_up5k(&graph.inner, clock_mhz)
                .map_err(PyValueError::new_err)?;
        return Ok((systemverilog, ice40_report_dict(py, &report)?));
    }
    if target == Ecp5ResourceReport::TARGET_NAME {
        let (systemverilog, report) =
            ir::emit_sv::emit_systemverilog_for_ecp5(&graph.inner, clock_mhz)
                .map_err(PyValueError::new_err)?;
        return Ok((systemverilog, ecp5_report_dict(py, &report)?));
    }
    let target = SvTarget::from_spec(target, clock_mhz).map_err(PyValueError::new_err)?;
    let (systemverilog, report) =
        ir::emit_sv::emit_systemverilog_with_calibration(&graph.inner, target)
            .map_err(PyValueError::new_err)?;
    Ok((systemverilog, heuristic_report_dict(py, &report)?))
}

/// Convert ECP5 capacities and the optional measured estimate.
fn ecp5_report_dict<'py>(
    py: Python<'py>,
    report: &Ecp5ResourceReport,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("target_name", Ecp5ResourceReport::TARGET_NAME)?;
    dict.set_item("device_part", Ecp5ResourceReport::DEVICE_PART)?;
    dict.set_item("clock_mhz", report.clock_mhz)?;
    dict.set_item("logic_cell_budget", Ecp5ResourceReport::LOGIC_CELL_BUDGET)?;
    dict.set_item("register_budget", Ecp5ResourceReport::REGISTER_BUDGET)?;
    dict.set_item("ram_block_budget", Ecp5ResourceReport::RAM_BLOCK_BUDGET)?;
    dict.set_item("dsp_budget", Ecp5ResourceReport::DSP_BUDGET)?;
    match &report.calibrated_estimate {
        Some(estimate) => {
            dict.set_item("calibrated_estimate", calibrated_fpga_dict(py, estimate)?)?;
            dict.set_item("static_estimate_reason", py.None())?;
        }
        None => {
            dict.set_item("calibrated_estimate", py.None())?;
            dict.set_item(
                "static_estimate_reason",
                "no calibrated estimate for this graph",
            )?;
        }
    }
    Ok(dict)
}

/// Convert validated native bounds with their measurement units and clock.
fn calibrated_fpga_dict<'py>(
    py: Python<'py>,
    report: &CalibratedFpgaReport<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("toolchain", report.toolchain)?;
    dict.set_item("reference_clock_mhz", report.reference_clock_mhz)?;
    dict.set_item("block", report.block)?;
    dict.set_item("logic_unit", report.logic_unit)?;
    dict.set_item("logic_upper_bound", report.bounds.logic)?;
    dict.set_item("register_upper_bound", report.bounds.registers)?;
    dict.set_item("memory_unit", report.memory_unit)?;
    dict.set_item("memory_upper_bound", report.bounds.memory_blocks)?;
    dict.set_item("dsp_upper_bound", report.bounds.dsps)?;
    dict.set_item(
        "critical_path_upper_bound_ns",
        report.bounds.internal_period_ns,
    )?;
    Ok(dict)
}

/// Convert an iCE40 UP5K report into a Python dictionary.
///
/// Without a static estimate the dictionary carries the reason and no
/// logic-cell or timing number at all.
fn ice40_report_dict<'py>(py: Python<'py>, report: &Ice40Report) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("target_name", ice40_estimate::TARGET_NAME)?;
    dict.set_item("device_part", ice40_estimate::DEVICE_PART)?;
    dict.set_item("clock_mhz", report.clock_mhz)?;
    dict.set_item("clock_period_ns", report.clock_period_ns())?;
    dict.set_item("calibration", ir::ice40_calibration::TOOLCHAIN)?;
    dict.set_item("logic_cell_budget", ice40_estimate::LOGIC_CELL_BUDGET)?;
    dict.set_item("ram_block_budget", ice40_estimate::RAM_BLOCK_BUDGET)?;
    dict.set_item("dsp_budget", ice40_estimate::DSP_BUDGET)?;
    match &report.estimate {
        Ice40Estimate::Calibrated {
            block,
            logic_cells,
            critical_path_ns,
        } => {
            dict.set_item("static_estimate", true)?;
            dict.set_item("static_estimate_reason", py.None())?;
            dict.set_item("block", *block)?;
            dict.set_item("logic_cells_estimated", *logic_cells)?;
            dict.set_item("critical_path_estimate_ns", *critical_path_ns)?;
            dict.set_item("fits_logic_cells", report.fits_logic_cells())?;
            dict.set_item("meets_timing_estimate", report.meets_timing())?;
        }
        Ice40Estimate::Unavailable { reason } => {
            dict.set_item("static_estimate", false)?;
            dict.set_item("static_estimate_reason", reason)?;
        }
    }
    Ok(dict)
}

/// Preserve the existing planning fields and add validated bounds when available.
fn heuristic_report_dict<'py>(
    py: Python<'py>,
    target_report: &TargetResourceReport,
) -> PyResult<Bound<'py, PyDict>> {
    let report = &target_report.planning;
    let dict = PyDict::new(py);
    dict.set_item("target_name", &report.target_name)?;
    dict.set_item("device_part", &report.device_part)?;
    dict.set_item("clock_mhz", report.clock_mhz)?;
    dict.set_item("calibration", "uncalibrated heuristic")?;
    dict.set_item("lut_estimated", report.lut_estimated)?;
    dict.set_item("ff_estimated", report.ff_estimated)?;
    dict.set_item("dsp_estimated", report.dsp_estimated)?;
    dict.set_item("bram_36k_estimated", report.bram_36k_estimated)?;
    dict.set_item("uram_estimated", report.uram_estimated)?;
    dict.set_item(
        "critical_path_estimate_ns",
        report.critical_path_estimate_ns,
    )?;
    dict.set_item("dsp_budget", report.dsp_budget)?;
    dict.set_item("bram_36k_budget", report.bram_36k_budget)?;
    dict.set_item("uram_budget", report.uram_budget)?;
    dict.set_item("fits_dsp_budget", report.fits_dsp_budget)?;
    dict.set_item("fits_bram_budget", report.fits_bram_budget)?;
    dict.set_item("fits_uram_budget", report.fits_uram_budget)?;
    match &report.dense_fold_plan {
        Some(plan) => {
            let fold = PyDict::new(py);
            fold.set_item("n_inputs", plan.n_inputs)?;
            fold.set_item("n_outputs", plan.n_outputs)?;
            fold.set_item("mac_count", plan.mac_count)?;
            fold.set_item("dsp_budget", plan.dsp_budget)?;
            fold.set_item("output_parallelism", plan.output_parallelism)?;
            fold.set_item("input_parallelism", plan.input_parallelism)?;
            fold.set_item("dsp_per_cycle", plan.dsp_per_cycle)?;
            fold.set_item("input_fold_factor", plan.input_fold_factor)?;
            fold.set_item("output_fold_factor", plan.output_fold_factor)?;
            fold.set_item("compute_cycles", plan.compute_cycles)?;
            fold.set_item("fold_required", plan.fold_required)?;
            fold.set_item("fits_dsp_budget", plan.fits_dsp_budget)?;
            dict.set_item("dense_fold_plan", fold)?;
        }
        None => dict.set_item("dense_fold_plan", py.None())?,
    }
    if let Some(estimate) = &target_report.calibrated_estimate {
        dict.set_item("calibrated_estimate", calibrated_fpga_dict(py, estimate)?)?;
    }
    Ok(dict)
}

/// Emit typed CIRCT MLIR from an IR graph.
#[pyfunction]
fn ir_emit_mlir(graph: PyRef<'_, PyScGraph>) -> PyResult<String> {
    ir::emit_mlir::emit(&graph.inner).map_err(PyValueError::new_err)
}

/// Parse a Python type string into ScType.
///
/// Accepted formats: "bool", "rate", "u32", "u64", "i16", "i32",
/// "bitstream", "bitstream<1024>", "fixed<16,8>", "vec<bool,7>".
fn parse_sc_type(s: &str) -> PyResult<ir::graph::ScType> {
    ir::type_contract::check_text_depth(s).map_err(PyValueError::new_err)?;
    let s = s.trim();
    let lower = s.to_ascii_lowercase();
    match lower.as_str() {
        "bool" => Ok(ir::graph::ScType::Bool),
        "rate" => Ok(ir::graph::ScType::Rate),
        "u32" => Ok(ir::graph::ScType::UInt { width: 32 }),
        "u64" => Ok(ir::graph::ScType::UInt { width: 64 }),
        "i16" => Ok(ir::graph::ScType::SInt { width: 16 }),
        "i32" => Ok(ir::graph::ScType::SInt { width: 32 }),
        "bitstream" => Ok(ir::graph::ScType::Bitstream { length: 0 }),
        _ => {
            if let Some(width) = lower.strip_prefix('u') {
                if let Ok(width) = width.parse::<u32>() {
                    return Ok(ir::graph::ScType::UInt { width });
                }
            }
            if let Some(width) = lower.strip_prefix('i') {
                if let Ok(width) = width.parse::<u32>() {
                    return Ok(ir::graph::ScType::SInt { width });
                }
            }
            if let Some(inner) = lower
                .strip_prefix("bitstream<")
                .and_then(|r| r.strip_suffix('>'))
            {
                let length = inner.parse::<usize>().map_err(|_| {
                    PyValueError::new_err(format!("Invalid bitstream length: '{inner}'"))
                })?;
                return Ok(ir::graph::ScType::Bitstream { length });
            }
            if let Some(inner) = lower
                .strip_prefix("fixed<")
                .and_then(|r| r.strip_suffix('>'))
            {
                let parts: Vec<&str> = inner.split(',').collect();
                if parts.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "fixed type needs 2 params: '{s}'"
                    )));
                }
                let width = parts[0].trim().parse::<u32>().map_err(|_| {
                    PyValueError::new_err(format!("Invalid fixed width: '{}'", parts[0]))
                })?;
                let frac = parts[1].trim().parse::<u32>().map_err(|_| {
                    PyValueError::new_err(format!("Invalid fixed frac: '{}'", parts[1]))
                })?;
                return Ok(ir::graph::ScType::FixedPoint { width, frac });
            }
            if let Some(inner) = lower.strip_prefix("vec<").and_then(|r| r.strip_suffix('>')) {
                if let Some(comma_pos) = inner.rfind(',') {
                    let inner_ty_str = &inner[..comma_pos];
                    let count_str = inner[comma_pos + 1..].trim();
                    let inner_ty = parse_sc_type(inner_ty_str)?;
                    let count = count_str.parse::<usize>().map_err(|_| {
                        PyValueError::new_err(format!("Invalid vec count: '{count_str}'"))
                    })?;
                    return Ok(ir::graph::ScType::Vec {
                        element: Box::new(inner_ty),
                        count,
                    });
                }
            }
            Err(PyValueError::new_err(format!("Unknown IR type: '{s}'")))
        }
    }
}

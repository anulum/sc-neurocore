// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Network runner PyO3 binding

//! Python bindings for heterogeneous network execution and named-model batches.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::fixed_point_lif_binding::snapshot_slice;
use crate::{network_runner, runtime_control_binding::ensure_parallel_runtime};

/// Register network execution surfaces with the extension module.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNetworkRunner>()?;
    module.add_function(wrap_pyfunction!(py_batch_simulate, module)?)?;
    Ok(())
}

#[pyclass(
    name = "NetworkRunner",
    module = "sc_neurocore_engine.sc_neurocore_engine"
)]
pub struct PyNetworkRunner {
    inner: network_runner::NetworkRunner,
}

#[pymethods]
impl PyNetworkRunner {
    #[new]
    fn new() -> Self {
        Self {
            inner: network_runner::NetworkRunner::new(),
        }
    }

    fn add_population(&mut self, model: &str, n: usize) -> PyResult<usize> {
        let pop = network_runner::create_population(model, n).map_err(PyValueError::new_err)?;
        Ok(self.inner.add_population(pop))
    }

    /// Append a CSR projection after admission; malformed connectivity raises ValueError.
    ///
    /// The populations must exist, `row_offsets` must hold one more entry than
    /// the source population has neurons, start at 0 and never decrease, and
    /// every used column must index the target population. A refusal leaves the
    /// runner's topology and state unchanged.
    #[pyo3(signature = (src, tgt, row_offsets, col_indices, values, delay=0))]
    fn add_projection(
        &mut self,
        src: usize,
        tgt: usize,
        row_offsets: Vec<i64>,
        col_indices: Vec<i64>,
        values: Vec<f64>,
        delay: usize,
    ) -> PyResult<()> {
        self.inner
            .admit_projection(src, tgt, &row_offsets, &col_indices, values, delay)
            .map_err(PyValueError::new_err)
    }

    /// Step one population after input and worker admission, preserving refusals.
    fn step_population<'py>(
        &mut self,
        py: Python<'py>,
        pop_index: usize,
        currents: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Py<PyAny>> {
        let current_slice = currents.as_slice()?;
        self.inner
            .validate_population_currents(pop_index, current_slice)
            .map_err(PyValueError::new_err)?;
        let owned_currents = snapshot_slice(current_slice, "current snapshot cannot be allocated")?;
        drop(currents);
        if !owned_currents.is_empty() {
            ensure_parallel_runtime()?;
        }
        let (spikes, voltages) = py
            .detach(|| {
                self.inner
                    .step_population_with_currents(pop_index, &owned_currents)
            })
            .map_err(PyValueError::new_err)?;
        let dict = PyDict::new(py);
        dict.set_item("spikes", spikes.into_pyarray(py))?;
        dict.set_item("voltages", voltages.into_pyarray(py))?;
        Ok(dict.into_any().unbind())
    }

    /// Run the network after worker admission; empty work leaves the pool lazy.
    fn run<'py>(&mut self, py: Python<'py>, n_steps: usize) -> PyResult<Py<PyAny>> {
        if n_steps != 0 && self.inner.populations.iter().any(|pop| !pop.is_empty()) {
            ensure_parallel_runtime()?;
        }
        let results = py.detach(|| self.inner.run(n_steps));
        let dict = PyDict::new(py);
        let spike_counts: Vec<u64> = results.spike_counts.iter().map(|&c| c as u64).collect();
        dict.set_item("spike_counts", spike_counts.into_pyarray(py))?;
        let spike_data: Vec<Py<PyArray1<u64>>> = results
            .spike_data
            .into_iter()
            .map(|v: Vec<u64>| v.into_pyarray(py).unbind())
            .collect();
        dict.set_item("spike_data", spike_data)?;
        let voltages: Vec<Py<PyArray1<f64>>> = results
            .voltages
            .into_iter()
            .map(|v: Vec<f64>| v.into_pyarray(py).unbind())
            .collect();
        dict.set_item("voltages", voltages)?;
        Ok(dict.into_any().unbind())
    }

    #[staticmethod]
    fn supported_models() -> Vec<&'static str> {
        network_runner::supported_models()
    }
}

/// Run a named neuron model for n_steps with a current trace, returning
/// voltage trace + spike indices. Entire simulation in Rust.
#[pyfunction]
fn py_batch_simulate<'py>(
    py: Python<'py>,
    model_name: &str,
    n_steps: usize,
    current_trace: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyAny>> {
    let mut neuron = network_runner::create_neuron(model_name).map_err(PyValueError::new_err)?;
    let currents = current_trace.as_slice()?;
    let steps = n_steps.min(currents.len());

    let owned_currents =
        snapshot_slice(&currents[..steps], "current snapshot cannot be allocated")?;
    drop(current_trace);
    let mut voltages = Vec::new();
    voltages
        .try_reserve_exact(steps)
        .map_err(|_| PyMemoryError::new_err("voltage trace cannot be allocated"))?;
    voltages.resize(steps, 0.0f64);
    let mut spikes: Vec<u64> = Vec::new();
    py.detach(|| {
        for (t, &current) in owned_currents.iter().enumerate() {
            let fired = neuron.step(current);
            voltages[t] = neuron.soma_voltage();
            if fired != 0 {
                spikes.try_reserve(1)?;
                spikes.push(t as u64);
            }
        }
        Ok::<(), std::collections::TryReserveError>(())
    })
    .map_err(|_| PyMemoryError::new_err("spike trace cannot be allocated"))?;

    let d = PyDict::new(py);
    d.set_item("voltages", voltages.into_pyarray(py))?;
    d.set_item("spikes", spikes.into_pyarray(py))?;
    d.set_item("n_steps", steps)?;
    Ok(d.into_any().unbind())
}

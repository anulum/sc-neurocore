// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Hodgkin-Huxley sub-step count integration tests

//! Both engine Hodgkin-Huxley lanes advance one macro step in `round(1 / dt)` sub-steps, a
//! half rounded to even, as `models/hodgkin_huxley.py` does with Python's `round`.
//!
//! dt 0.4, 2/9 and 2/13 make 1/dt a half-integer in binary64 and give 2, 4 and 6 sub-steps;
//! dt 2 gives none, and dt 0.6 gives 2, where truncation would give 1. Each expected state is
//! the Python model's after one step at I = 10 from the defaults, with the matching integrator.

use sc_neurocore_engine::neurons::HodgkinHuxleyNeuron;
use sc_neurocore_engine::rk4_neurons::HodgkinHuxleyRk4;

type State = [f64; 4];

/// Python `HodgkinHuxleyNeuron(dt=dt, integrator="rk4").step(10.0)`.
const RK4_PYTHON: [(f64, State); 5] = [
    (
        0.4,
        [
            -58.13835118666666,
            0.09091140581583473,
            0.5871344546044016,
            0.32777885617867564,
        ],
    ),
    (
        2.0 / 9.0,
        [
            -57.30690702935569,
            0.09729188585824544,
            0.5840954395207147,
            0.32961578381217727,
        ],
    ),
    (
        2.0 / 13.0,
        [
            -56.979346588266054,
            0.10015015999538376,
            0.5828049401868943,
            0.33039089694620133,
        ],
    ),
    (2.0, [-65.0, 0.05, 0.6, 0.32]),
    (
        0.6,
        [
            -54.08999933434087,
            0.13926322002011757,
            0.5681113130923782,
            0.33891801699867935,
        ],
    ),
];

/// Python `HodgkinHuxleyNeuron(dt=dt, integrator="baseline_euler").step(10.0)`.
const EULER_PYTHON: [(f64, State); 5] = [
    (
        0.4,
        [
            -56.00630831519619,
            0.09547477716734626,
            0.5923767115876822,
            0.3244914919575375,
        ],
    ),
    (
        2.0 / 9.0,
        [
            -56.01081822375738,
            0.10112513277783045,
            0.5864793692830991,
            0.32816421566612297,
        ],
    ),
    (
        2.0 / 13.0,
        [
            -56.049500601211975,
            0.10331990553856767,
            0.5843154160461137,
            0.32948115970033937,
        ],
    ),
    (2.0, [-65.0, 0.05, 0.6, 0.32]),
    (
        0.6,
        [
            -41.329818868437904,
            0.15012926754295675,
            0.5817811315828518,
            0.33097774744791525,
        ],
    ),
];

fn assert_close(lane: &str, dt: f64, got: State, python: State) {
    for (value, expected) in got.iter().zip(python) {
        assert!(
            (value - expected).abs() < 1e-9,
            "{lane}, dt {dt}: state {got:?}, Python's {python:?}"
        );
    }
}

#[test]
fn rk4_lane_runs_as_many_substeps_as_python() {
    for (dt, python) in RK4_PYTHON {
        let mut neuron = HodgkinHuxleyRk4::new(dt);
        neuron.step(10.0);
        assert_close("RK4", dt, [neuron.v, neuron.m, neuron.h, neuron.n], python);
    }
}

#[test]
fn baseline_euler_lane_runs_as_many_substeps_as_python() {
    for (dt, python) in EULER_PYTHON {
        let mut neuron = HodgkinHuxleyNeuron {
            dt,
            ..HodgkinHuxleyNeuron::new()
        };
        neuron.step(10.0);
        assert_close(
            "baseline Euler",
            dt,
            [neuron.v, neuron.m, neuron.h, neuron.n],
            python,
        );
    }
}

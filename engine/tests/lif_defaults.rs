// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Shared Python and Rust LIF defaults

//! Test the engine constructors and state transitions against the Python ledger vectors.

use sc_neurocore_engine::ir::graph::LifParams;
use sc_neurocore_engine::neuron::FixedPointLif;
use sc_neurocore_engine::neurons::StochasticLIFNeuron;
use toml_edit::DocumentMut;

/// Load the same test data as tests/test_lif_defaults.py without a Python dependency.
fn cases() -> DocumentMut {
    include_str!("lif_defaults.toml").parse().unwrap()
}

/// Match the deterministic single-neuron defaults and the complete noiseless trajectory.
#[test]
fn stochastic_defaults() {
    let cases = cases();
    let p = &cases["stochastic"];
    let mut n = StochasticLIFNeuron::new(42);
    for (key, value) in [
        ("v_rest", n.v_rest),
        ("v_reset", n.v_reset),
        ("v_threshold", n.v_threshold),
        ("tau_mem", n.tau_mem),
        ("dt", n.dt),
        ("noise_std", n.noise_std),
        ("resistance", n.resistance),
    ] {
        assert_eq!(p[key].as_float(), Some(value), "{key}");
    }
    assert_eq!(
        p["refractory_period"].as_integer(),
        Some(n.refractory_period.into())
    );
    assert_eq!((n.v, n.refractory_counter), (0.0, 0));
    let trace = cases["trace"]["stochastic"].as_array().unwrap();
    assert!(!trace.is_empty());
    for row in trace {
        let x = row.as_array().unwrap();
        let spike = n.step(x.get(0).unwrap().as_float().unwrap());
        assert_eq!(x.get(1).unwrap().as_integer(), Some(spike.into()));
        assert_eq!(x.get(2).unwrap().as_float(), Some(n.v));
        assert_eq!(
            x.get(3).unwrap().as_integer(),
            Some(n.refractory_counter.into())
        );
    }
    n.reset();
    assert_eq!((n.v, n.refractory_counter), (0.0, 0));
}

/// Run the native fixed-point neuron with the compiler's default graph parameters.
#[test]
fn fixed_defaults() {
    let cases = cases();
    let p = LifParams::default();
    for (key, value) in [
        ("data_width", i64::from(p.data_width)),
        ("fraction", i64::from(p.fraction)),
        ("v_rest", p.v_rest),
        ("v_reset", p.v_reset),
        ("v_threshold", p.v_threshold),
        ("refractory_period", i64::from(p.refractory_period)),
    ] {
        assert_eq!(cases["fixed"][key].as_integer(), Some(value), "{key}");
    }
    let mut n = FixedPointLif::new(
        p.data_width,
        p.fraction,
        p.v_rest.try_into().unwrap(),
        p.v_reset.try_into().unwrap(),
        p.v_threshold.try_into().unwrap(),
        p.refractory_period.try_into().unwrap(),
    );
    assert_eq!((n.v, n.refractory_counter), (0, 0));
    let trace = cases["trace"]["fixed"].as_array().unwrap();
    assert!(!trace.is_empty());
    for row in trace {
        let x = row.as_array().unwrap();
        let current = x.get(0).unwrap().as_integer().unwrap().try_into().unwrap();
        let (spike, voltage) = n.step(64, 256, current, 0);
        assert_eq!(x.get(1).unwrap().as_integer(), Some(spike.into()));
        assert_eq!(x.get(2).unwrap().as_integer(), Some(voltage.into()));
        assert_eq!(n.v, voltage);
        assert_eq!(
            x.get(3).unwrap().as_integer(),
            Some(n.refractory_counter.into())
        );
    }
    n.reset();
    assert_eq!((n.v, n.refractory_counter), (0, 0));
}

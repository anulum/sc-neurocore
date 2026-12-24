// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Julia fusion solver trajectories and Rust neuron dynamics

//! Compare native steps with states from tests/test_accel/fusion_traces.jl.

use sc_neurocore_engine::neuron::{
    AdExNeuron, BitstreamAverager, FixedPointLif, HomeostaticLif, Izhikevich,
};
use sc_neurocore_engine::neurons::{
    ermentrout_kopell_pop::ErmentroutKopellPopulation, WilsonCowanUnit,
};
use sc_neurocore_engine::neurons::{
    FitzHughNagumoNeuron, FitzHughRinzelNeuron, HodgkinHuxleyNeuron, KLIFNeuron, MorrisLecarNeuron,
    PredictiveCodingNeuron, StochasticLIFNeuron, TraubMilesNeuron,
};
use sc_neurocore_engine::scpn::KuramotoSolver;
use sc_neurocore_engine::synapses::{StdpParams, StdpSynapse};
use std::f64::consts::TAU;

/// Select a unique observation, rejecting missing samples or unrecognised state sizes.
fn sample<const N: usize>(model: &str, time: f64) -> [f64; N] {
    let mut rows = include_str!("fusion_traces.txt")
        .lines()
        .filter_map(|line| {
            let mut row = line.split_whitespace();
            if row.next()? != model || row.next()?.parse::<f64>().unwrap() != time {
                return None;
            }
            let data: Vec<f64> = row.map(|s| s.parse().unwrap()).collect();
            assert!(data.iter().all(|v| v.is_finite()));
            Some(data.try_into().unwrap())
        });
    let result = rows
        .next()
        .unwrap_or_else(|| panic!("missing {model} at {time}"));
    assert!(rows.next().is_none());
    result
}

/// Check absolute error in each component's own units.
fn check<const N: usize>(model: &str, t: f64, actual: [f64; N], bounds: [f64; N]) {
    let reference = sample::<N>(model, t);
    for i in 0..N {
        assert!(
            (actual[i] - reference[i]).abs() <= bounds[i],
            "{model} at {t}, state {i}: Rust {}, Julia {}",
            actual[i],
            reference[i]
        );
    }
}

/// Sample the same four times in the first millisecond before threshold crossings.
fn trace<const N: usize>(name: &str, bounds: [f64; N], mut advance: impl FnMut() -> [f64; N]) {
    for tick in 1..=10 {
        let state = advance();
        if matches!(tick, 1 | 2 | 5 | 10) {
            check(name, f64::from(tick) / 10.0, state, bounds);
        }
    }
}

#[test]
fn subthreshold_lif() {
    // Rust uses voltage relative to rest, normalised by the 15 mV threshold gap.
    let gain = -(-0.1_f64 / 20.0).exp_m1();
    let mut k = KLIFNeuron::new(20.0, gain, 0.1);
    let mut fp = FixedPointLif::new(16, 8, 0, 0, 3840, 2);
    let q = (gain * 256.0).round() as i16;
    let mut euler = StochasticLIFNeuron::new(42);
    euler.dt = 0.1;
    trace("lif", [1e-7], || {
        assert_eq!(k.step(1.0), 0);
        assert_eq!(euler.step(1.0 / 20.0), 0);
        assert_eq!(fp.step(q, q, 3840, 0).0, 0);
        assert!((k.v - euler.v).abs() < 0.00013);
        // Use mV for Q8.8. Quantisation loses at most 15*(gain-q/256)+1/256 mV per step.
        assert!((15.0 * k.v - f64::from(fp.v) / 256.0).abs() < 0.202);
        [-65.0 + 15.0 * k.v]
    });
}

#[test]
fn all_four_izhikevich_regimes() {
    for (mode, a, c, d) in [
        ("RS", 0.02, -65., 8.),
        ("IB", 0.02, -55., 4.),
        ("CH", 0.02, -50., 2.),
        ("FS", 0.1, -65., 2.),
    ] {
        let mut n = Izhikevich::new(a, 0.2, c, d, 0.0001);
        trace(mode, [0.01, 0.0001], || {
            for _ in 0..1000 {
                assert_eq!(n.step(10.0), 0);
            }
            [n.v, n.u]
        });
    }
}

/// With a closed gate and one explicit 1 ms step, the updated gate is alpha itself.
#[test]
fn removable_rate_limits() {
    for (voltage, expected) in [(-40.0_f64, 1.0), (-55.0, 0.1)] {
        for v in [voltage.next_down(), voltage, voltage.next_up()] {
            let mut n = HodgkinHuxleyNeuron::new();
            n.v = v;
            n.m = 0.0;
            n.n = 0.0;
            n.dt = 1.0;
            n.step(0.0);
            let rate = if voltage == -40.0 { n.m } else { n.n };
            assert!((rate - expected).abs() < 1e-14);
        }
    }
}

#[test]
fn conductance_spike_and_gates() {
    let mut hh = HodgkinHuxleyNeuron::new();
    hh.dt = 0.0001;
    let mut traub = TraubMilesNeuron::new();
    for t in 1..=3 {
        hh.step(10.0);
        check(
            "hh",
            f64::from(t),
            [hh.v, hh.m, hh.h, hh.n],
            [0.1, 0.0001, 0.0001, 0.0001],
        );
        traub.step(10.0);
    }
    // Traub-Miles has different kinetics. The same drive is not a second HH oracle.
    assert!((traub.v - hh.v).abs() > 1.0);
}

#[test]
fn planar_neurons() {
    let mut fhn = FitzHughNagumoNeuron::new();
    let mut rinzel = FitzHughRinzelNeuron::new();
    rinzel.dt = 0.1;
    trace("fhn", [1e-5, 1e-5], || {
        assert_eq!(fhn.step(0.5), 0);
        rinzel.step(0.5);
        [fhn.v, fhn.w]
    });
    // The third state starts at zero and evolves on the slow mu=1e-4 scale.
    // Probe it directly: identical (v,w) and drive do not determine the next v.
    assert_ne!(rinzel.y, 0.0);
    let mut baseline = rinzel.clone();
    let mut displaced = rinzel.clone();
    displaced.y += 0.25;
    baseline.step(0.5);
    displaced.step(0.5);
    assert!((displaced.v - baseline.v).abs() > 0.02);

    // Allow the default slow variable to accumulate over ten model time units.
    for _ in 0..90 {
        rinzel.step(0.5);
        fhn.step(0.5);
    }
    assert!((rinzel.v - fhn.v).abs() > 1e-4);

    let mut ml = MorrisLecarNeuron::new();
    ml.w = 0.01;
    ml.phi = 0.0667;
    trace("ml", [1e-5, 1e-6], || {
        assert_eq!(ml.step(90.0), 0);
        [ml.v, ml.w]
    });
    let mut a = AdExNeuron {
        v: -70.6,
        w: 0.0,
        v_rest: -70.6,
        v_reset: -70.6,
        v_threshold: 20.,
        v_rh: -50.4,
        delta_t: 2.,
        tau: 281. / 30.,
        tau_w: 144.,
        a: 4.,
        b: 80.5,
        c_m: 281.,
        dt: 0.0001,
    };
    trace("adex", [1e-5, 1e-5], || {
        for _ in 0..1000 {
            assert_eq!(a.try_step(500.).unwrap(), 0);
        }
        [a.v, a.w]
    });
}

#[test]
fn all_to_all_gamma() {
    let mut phases = KuramotoSolver::new(
        sample::<3>("omega", 0.).to_vec(),
        vec![2.; 9],
        sample::<3>("gamma", 0.).to_vec(),
        0.,
    );
    // Dispatching only three phases to a large global worker pool dominates the solve.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            for _ in 0..1000 {
                phases.step(0.0001, 0);
            }
        });
    for (x, y) in phases.get_phases().iter().zip(sample::<3>("gamma", 0.1)) {
        let delta = (x - y).rem_euclid(TAU);
        assert!(delta.min(TAU - delta) < 0.001, "phase error {delta}");
    }
}

/// A fixed-point spike injects amplitude into a trace and the weight update
/// multiplies it again. Encode the square roots of the continuous amplitudes.
#[test]
fn isolated_spike_pairs() {
    let scale = 16384.0_f64;
    let params = StdpParams {
        a_plus: (scale * 0.01_f64.sqrt()).round() as i16,
        a_minus: (scale * 0.012_f64.sqrt()).round() as i16,
        decay: (scale * (-1.0_f64 / 20.0).exp()).round() as i16,
        w_min: 0,
        w_max: 16384,
    };
    for lag in [-1, 0, 1] {
        let mut n = StdpSynapse::new(8192, 16, 14);
        n.step(lag >= 0, lag <= 0, &params);
        if lag != 0 {
            n.step(lag < 0, lag > 0, &params);
        }
        let delta = f64::from(n.weight - 8192) / scale;
        let [reference] = sample("stdp", f64::from(lag));
        if lag == 0 {
            assert!(delta > 0. && reference < 0.);
        } else {
            assert!((delta - reference).abs() < 2. / scale);
        }
    }
}

/// Counterexamples to the former correspondence table.
#[test]
fn distinct_dynamics() {
    let mut avg = BitstreamAverager::new(10);
    for i in 0..10 {
        avg.push(i % 2);
    }
    let [filtered] = sample("equilibrium", 1.);
    assert_eq!(avg.estimate(), 0.5);
    assert!(filtered > 0. && filtered < avg.estimate());
    let [input, prediction] = sample("pc", 0.);
    let mut pc = PredictiveCodingNeuron::new();
    pc.pred = prediction;
    pc.step(input);
    let [_, continuous] = sample("pc", 1.);
    assert!((pc.pred - continuous).abs() > 0.001);
    let [rate, integral] = sample("homeostasis", 1.);
    // At zero input the spiking rate trace remains zero. The PI controller
    // drives its continuous rate towards a positive reference immediately.
    let mut adaptive = HomeostaticLif::with_defaults();
    adaptive.step(0.0);
    assert_eq!(adaptive.rate_trace, 0.0);
    assert!(rate > 0. && integral > rate);
    // Unforced Kuramoto coupling conserves the unwrapped mean. Cubic drift does not.
    let initial = sample::<3>("phase", 0.);
    let end = sample::<3>("phase", 1.);
    let mut unforced = KuramotoSolver::new(vec![0.; 3], vec![1.; 9], initial.to_vec(), 0.);
    for _ in 0..10 {
        unforced.step(0.1, 0);
    }
    let drift = |state: &[f64]| {
        (state.iter().sum::<f64>() - initial.iter().sum::<f64>())
            .sin()
            .abs()
    };
    assert!(drift(unforced.get_phases()) < 1e-12);
    assert!(drift(&end) > 1e-5);
}

/// Adding a common phase offset preserves Kuramoto increments. Treating
/// population activities as phases would incorrectly imply the same symmetry.
#[test]
fn population_rates_are_not_phases() {
    let initial = sample::<3>("gamma", 0.);
    let omega = sample::<3>("omega", 0.);
    let change = |shift: f64| {
        let mut phases = KuramotoSolver::new(
            omega.to_vec(),
            vec![2.; 9],
            initial.map(|x| x + shift).to_vec(),
            0.,
        );
        phases.step(0.01, 0);
        let mut wc = WilsonCowanUnit::new();
        wc.dt = 0.01;
        wc.e += shift;
        wc.i += shift;
        let e = wc.e;
        let mut ek = ErmentroutKopellPopulation::new();
        ek.r += shift;
        ek.v += shift;
        let r = ek.r;
        [
            (phases.phases[0] - initial[0] - shift).sin(),
            wc.step(0.0) - e,
            ek.step(0.0) - r,
        ]
    };
    let a = change(0.0);
    let b = change(0.1);
    assert!((a[0] - b[0]).abs() < 1e-12);
    assert!((a[1] - b[1]).abs() > 1e-8);
    assert!((a[2] - b[2]).abs() > 1e-8);
}

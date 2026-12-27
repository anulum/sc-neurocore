// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — refused steps of the RK4 neuron ports

//! The checked step of an RK4 port refuses what the Python neuron refuses and leaves the neuron
//! as it was; the unchecked one goes on, as it did in 4.2.0.

use sc_neurocore_engine::rk4_neurons::{AdExRk4, HodgkinHuxleyRk4, IzhikevichRk4};

/// The state of a neuron before and after one checked step, compared bit for bit.
macro_rules! refuses {
    ($neuron:expr, $current:expr, [$($field:ident),+], $reason:literal) => {{
        let mut neuron = $neuron;
        let before = [$(neuron.$field.to_bits()),+];
        assert_eq!(neuron.try_step($current), Err($reason));
        assert_eq!([$(neuron.$field.to_bits()),+], before);
    }};
}

#[test]
fn a_checked_step_equals_the_unchecked_one_within_the_bounds() {
    let (mut izh, mut izh_plain) = (IzhikevichRk4::new(1.0), IzhikevichRk4::new(1.0));
    let (mut adex, mut adex_plain) = (AdExRk4::new(0.1), AdExRk4::new(0.1));
    let (mut hh, mut hh_plain) = (HodgkinHuxleyRk4::new(0.01), HodgkinHuxleyRk4::new(0.01));
    let mut fired = [0; 3];
    for step in 0..2000 {
        let drive = 8.0 + f64::from(step % 7);
        let events = [
            izh.try_step(drive).unwrap(),
            adex.try_step(50.0 * drive).unwrap(),
            hh.try_step(drive).unwrap(),
        ];
        assert_eq!(
            events,
            [
                izh_plain.step(drive),
                adex_plain.step(50.0 * drive),
                hh_plain.step(drive)
            ]
        );
        for (count, event) in fired.iter_mut().zip(events) {
            *count += event;
        }
        assert_eq!((izh.v, izh.u), (izh_plain.v, izh_plain.u));
        assert_eq!((adex.v, adex.w), (adex_plain.v, adex_plain.w));
        assert_eq!(
            [hh.v, hh.m, hh.h, hh.n],
            [hh_plain.v, hh_plain.m, hh_plain.h, hh_plain.n]
        );
    }
    assert!(fired.iter().all(|&count| count > 0), "{fired:?}");
}

#[test]
fn izhikevich_refuses_a_lost_state() {
    const LOST: &str = "Izhikevich candidate state became non-finite";
    for (dt, current) in [
        (1.0, 1e200),
        (1.0, -1e308),
        (100.0, 1e308),
        (1000.0, 5.01e34),
    ] {
        refuses!(
            IzhikevichRk4::new(dt),
            current,
            [v, u],
            "Izhikevich candidate state became non-finite"
        );
        let mut unchecked = IzhikevichRk4::new(dt);
        unchecked.step(current);
        assert!(
            !unchecked.u.is_finite() || unchecked.v == unchecked.c,
            "{LOST}"
        );
    }
    let full = IzhikevichRk4 {
        v: 40.0,
        u: 1.5e308,
        a: 0.0,
        d: 1e308,
        ..IzhikevichRk4::new(1.0)
    };
    refuses!(
        full,
        1.5e308,
        [v, u],
        "Izhikevich candidate state became non-finite"
    );
}

#[test]
fn izhikevich_refuses_a_parameter_or_an_input_out_of_the_contract() {
    const REASON: &str = "invalid Izhikevich runtime state, parameter or current";
    let start = || IzhikevichRk4::new(1.0);
    for current in [f64::NAN, f64::INFINITY] {
        assert_eq!(start().try_step(current), Err(REASON));
    }
    for faulty in [
        IzhikevichRk4 {
            v: f64::NAN,
            ..start()
        },
        IzhikevichRk4 {
            u: f64::INFINITY,
            ..start()
        },
        IzhikevichRk4 {
            a: f64::NAN,
            ..start()
        },
        IzhikevichRk4 {
            b: f64::NAN,
            ..start()
        },
        IzhikevichRk4 {
            c: f64::NEG_INFINITY,
            ..start()
        },
        IzhikevichRk4 {
            d: f64::NAN,
            ..start()
        },
        IzhikevichRk4 {
            dt: f64::NAN,
            ..start()
        },
        IzhikevichRk4 { dt: 0.0, ..start() },
        IzhikevichRk4 {
            dt: -1.0,
            ..start()
        },
    ] {
        assert_eq!(faulty.clone().try_step(10.0), Err(REASON), "{faulty:?}");
    }
}

#[test]
fn adex_refuses_a_lost_state() {
    for current in [1e308, -1e308] {
        refuses!(
            AdExRk4::new(100.0),
            current,
            [v, w],
            "AdEx candidate state became non-finite"
        );
    }
    let full = AdExRk4 {
        v: 0.0,
        w: 1.5e308,
        tau_w: 1e300,
        b: 1e308,
        ..AdExRk4::new(0.1)
    };
    refuses!(
        full,
        1.5e308,
        [v, w],
        "AdEx candidate state became non-finite"
    );
}

#[test]
fn adex_refuses_a_parameter_or_an_input_out_of_the_contract() {
    const REASON: &str = "invalid AdEx runtime state, parameter or current";
    let start = || AdExRk4::new(0.1);
    assert_eq!(start().try_step(f64::NAN), Err(REASON));
    for faulty in [
        AdExRk4 {
            v: f64::NAN,
            ..start()
        },
        AdExRk4 {
            w: f64::INFINITY,
            ..start()
        },
        AdExRk4 {
            v_rest: f64::NAN,
            ..start()
        },
        AdExRk4 {
            v_reset: f64::NAN,
            ..start()
        },
        AdExRk4 {
            v_threshold: f64::INFINITY,
            ..start()
        },
        AdExRk4 {
            v_rh: f64::NAN,
            ..start()
        },
        AdExRk4 {
            a: f64::NAN,
            ..start()
        },
        AdExRk4 {
            b: f64::NAN,
            ..start()
        },
        AdExRk4 {
            delta_t: 0.0,
            ..start()
        },
        AdExRk4 {
            tau: 0.0,
            ..start()
        },
        AdExRk4 {
            tau_w: -1.0,
            ..start()
        },
        AdExRk4 {
            c_m: 0.0,
            ..start()
        },
        AdExRk4 { dt: 0.0, ..start() },
    ] {
        assert_eq!(faulty.clone().try_step(10.0), Err(REASON), "{faulty:?}");
    }
}

#[test]
fn hodgkin_huxley_refuses_a_state_out_of_its_physical_bounds() {
    refuses!(
        HodgkinHuxleyRk4::new(0.01),
        1e6,
        [v, m, h, n],
        "Hodgkin-Huxley candidate left finite physical bounds"
    );
    let mut coarse = HodgkinHuxleyRk4::new(0.4);
    assert_eq!(coarse.try_step(10.0), Ok(0));
    assert_eq!(coarse.try_step(10.0), Ok(0));
    refuses!(
        coarse,
        10.0,
        [v, m, h, n],
        "Hodgkin-Huxley candidate left finite physical bounds"
    );
}

#[test]
fn hodgkin_huxley_refuses_a_parameter_or_an_input_out_of_the_contract() {
    const REASON: &str = "invalid Hodgkin-Huxley runtime state, parameter or current";
    let start = || HodgkinHuxleyRk4::new(0.02);
    assert_eq!(start().try_step(f64::INFINITY), Err(REASON));
    for faulty in [
        HodgkinHuxleyRk4 {
            v: 251.0,
            ..start()
        },
        HodgkinHuxleyRk4 {
            v: f64::NAN,
            ..start()
        },
        HodgkinHuxleyRk4 { m: 1.06, ..start() },
        HodgkinHuxleyRk4 {
            h: -0.06,
            ..start()
        },
        HodgkinHuxleyRk4 {
            n: f64::NAN,
            ..start()
        },
        HodgkinHuxleyRk4 {
            c_m: 0.0,
            ..start()
        },
        HodgkinHuxleyRk4 {
            g_na: -1.0,
            ..start()
        },
        HodgkinHuxleyRk4 {
            g_k: -1.0,
            ..start()
        },
        HodgkinHuxleyRk4 {
            g_l: -1.0,
            ..start()
        },
        HodgkinHuxleyRk4 {
            e_na: f64::NAN,
            ..start()
        },
        HodgkinHuxleyRk4 {
            e_k: f64::NAN,
            ..start()
        },
        HodgkinHuxleyRk4 {
            e_l: f64::NAN,
            ..start()
        },
        HodgkinHuxleyRk4 {
            v_threshold: f64::NAN,
            ..start()
        },
        HodgkinHuxleyRk4 { dt: 0.0, ..start() },
        HodgkinHuxleyRk4 {
            dt: 1e-300,
            ..start()
        },
    ] {
        assert_eq!(faulty.clone().try_step(10.0), Err(REASON), "{faulty:?}");
    }
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

#![cfg(feature = "z3")]

use crossbeam_channel::bounded;
use sc_neurocore_engine::supervisor::{
    run_supervisor_steps, spawn_z3_verification_worker, verify_bounds_at_depth, PetriNetSnapshot,
    SupervisorExecutionError,
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

fn snapshot(markings: [i64; 4]) -> PetriNetSnapshot {
    PetriNetSnapshot {
        step_index: 0,
        active_markings: markings.to_vec(),
        transition_rates: vec![0.0; 3],
    }
}

#[test]
fn verifier_accepts_bounded_transfer_net_snapshot() {
    let bounded = snapshot([1, 1, 1, 0]);

    assert!(verify_bounds_at_depth(&bounded, 4));
}

#[test]
fn verifier_rejects_reachable_error_sink_overflow() {
    let unsafe_snapshot = snapshot([0, 0, 0, 101]);

    assert!(!verify_bounds_at_depth(&unsafe_snapshot, 4));
}

#[test]
fn verifier_refuses_a_negative_marking_instead_of_calling_it_safe() {
    // Asserted into Z3, a negative marking made the query unsatisfiable, which read as safe.
    for markings in [[-1, 0, 0, 0], [5, -3, 0, 0], [0, 0, 0, -1]] {
        assert!(
            !verify_bounds_at_depth(&snapshot(markings), 4),
            "{markings:?}"
        );
    }
    assert!(!verify_bounds_at_depth(&snapshot([-1, 0, 0, 0]), 0));
}

#[test]
fn worker_sets_shutdown_flag_for_unsafe_snapshot() {
    let (tx, rx) = bounded(1);
    let shutdown = Arc::new(AtomicBool::new(false));
    let worker = spawn_z3_verification_worker(rx, shutdown.clone(), 0);

    tx.send(snapshot([0, 0, 0, 101]))
        .expect("test channel should accept unsafe snapshot");
    drop(tx);
    worker
        .join()
        .expect("Z3 worker should exit after violation");

    assert!(shutdown.load(Ordering::Acquire));
}

#[test]
fn bounded_supervisor_run_returns_exact_step_count() {
    let executed = run_supervisor_steps(8, 7, 1, 0, 0, 1, 2)
        .expect("bounded supervisor run should stay inside Z3 safety envelope");

    assert_eq!(executed, 2);
}

#[test]
fn a_missing_verifier_core_preserves_the_bounded_step_count() {
    let executed = run_supervisor_steps(8, 7, 1, 0, 0, usize::MAX, 2)
        .expect("a missing core should leave the verifier free to run");

    assert_eq!(executed, 2);
}

#[test]
fn supervisor_rejects_zero_neuron_execution_request() {
    let err = run_supervisor_steps(0, 7, 1, 0, 0, 1, 2)
        .expect_err("zero-neuron execution must fail closed");

    assert_eq!(err, SupervisorExecutionError::InvalidNeuronCount);
}

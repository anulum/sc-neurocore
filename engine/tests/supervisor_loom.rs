// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Supervisor interleavings

//! Compile the production run protocol with Loom's thread and memory model.
use loom::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use loom::thread;

#[path = "../src/supervisor/run_flags.rs"]
mod run_flags;
use run_flags::{publish_failure, RunFlags};

/// A competing start must preserve both a forced stop and a verifier verdict.
#[test]
fn rejected_start_preserves_the_active_run() {
    loom::model(|| {
        let pool = Arc::new(RunFlags::new());
        let run = pool.try_begin().unwrap();
        let competitor = Arc::clone(&pool);
        let other = thread::spawn(move || assert!(competitor.try_begin().is_none()));
        assert!(pool.force_shutdown());
        assert!(!pool.tripped());
        assert!(pool.stop.load(Ordering::Acquire));
        publish_failure(&pool.failed, &pool.stop);
        other.join().unwrap();
        assert!(pool.stop.load(Ordering::Acquire));
        assert!(pool.tripped());
        drop(run);
        let _next = pool.try_begin().unwrap();
        assert!(!pool.stop.load(Ordering::Acquire));
        assert!(!pool.tripped());
    });
}

/// A stop observed from the verifier must also expose its failure before join.
#[test]
fn verifier_stop_publishes_its_verdict() {
    loom::model(|| {
        let pool = Arc::new(RunFlags::new());
        let _run = pool.try_begin().unwrap();
        let verifier = Arc::clone(&pool);
        let worker = thread::spawn(move || publish_failure(&verifier.failed, &verifier.stop));
        if pool.stop.load(Ordering::Acquire) {
            assert!(pool.tripped());
        }
        worker.join().unwrap();
        assert!(pool.stop.load(Ordering::Acquire));
        assert!(pool.tripped());
    });
}

/// Two callers racing to start may run sequentially but must never overlap.
#[test]
fn simultaneous_starts_serialize_ownership() {
    loom::model(|| {
        let pool = Arc::new(RunFlags::new());
        let inside = Arc::new(AtomicBool::new(false));
        let attempt = |flags: &RunFlags, busy: &AtomicBool| {
            if let Some(_run) = flags.try_begin() {
                assert!(!busy.swap(true, Ordering::AcqRel));
                assert!(busy.swap(false, Ordering::AcqRel));
            }
        };
        let peer = Arc::clone(&pool);
        let witness = Arc::clone(&inside);
        let worker = thread::spawn(move || attempt(&peer, &witness));
        attempt(&pool, &inside);
        worker.join().unwrap();
        assert!(pool.try_begin().is_some());
    });
}

/// A stop racing either boundary belongs to exactly the run that accepted it.
#[test]
fn stop_cannot_be_erased_or_leak_to_the_next_run() {
    loom::model(|| {
        let pool = Arc::new(RunFlags::new());
        let peer = Arc::clone(&pool);
        let caller = thread::spawn(move || peer.force_shutdown());
        let run = pool.try_begin().unwrap();
        let stopped = run.finish();
        assert_eq!(stopped, caller.join().unwrap());
        assert!(!pool.tripped());
        let next = pool.try_begin().unwrap();
        assert!(!pool.stop.load(Ordering::Acquire));
        assert!(!next.finish());
    });
}

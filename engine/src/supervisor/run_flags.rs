// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Supervisor run ownership

//! Shared by the native pool and the Loom test, which supplies instrumented atomics.
use super::{Arc, AtomicBool, Mutex, Ordering};

/// A single pool may have one active run. Only its owner may clear a previous verdict.
pub(super) struct RunFlags {
    active: Mutex<bool>,
    pub(super) stop: Arc<AtomicBool>,
    pub(super) failed: Arc<AtomicBool>,
}

impl RunFlags {
    /// Make an idle pool with no prior verdict.
    pub(super) fn new() -> Self {
        Self {
            active: Mutex::new(false),
            stop: Arc::new(AtomicBool::new(false)),
            failed: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Claim the pool before resetting it. A rejected start cannot erase a concurrent stop.
    pub(super) fn try_begin(&self) -> Option<ActiveRun<'_>> {
        let mut active = self.active.lock().expect("pool ownership lock poisoned");
        if *active {
            return None;
        }
        self.failed.store(false, Ordering::Release);
        self.stop.store(false, Ordering::Release);
        *active = true;
        Some(ActiveRun(Some(self)))
    }

    /// Return whether an active run accepted this request, without changing its verdict.
    pub(super) fn force_shutdown(&self) -> bool {
        let active = self.active.lock().expect("pool ownership lock poisoned");
        if *active {
            self.stop.store(true, Ordering::Release);
        }
        *active
    }

    /// Close the stop window and sample any final request under the same lock.
    fn end(&self) -> bool {
        let mut active = self.active.lock().expect("pool ownership lock poisoned");
        *active = false;
        self.stop.load(Ordering::Acquire)
    }

    /// Read the verdict of the current or most recently completed run.
    pub(super) fn tripped(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }
}

/// Release ownership on both ordinary returns and unwinding.
pub(super) struct ActiveRun<'a>(Option<&'a RunFlags>);

impl ActiveRun<'_> {
    /// Consume the guard so its destructor cannot clear the next run's ownership.
    pub(super) fn finish(mut self) -> bool {
        self.0.take().expect("active run").end()
    }
}

impl Drop for ActiveRun<'_> {
    fn drop(&mut self) {
        if let Some(flags) = self.0.take() {
            flags.end();
        }
    }
}

/// Publish the verdict before notifying the control loop.
pub(super) fn publish_failure(failed: &AtomicBool, stop: &AtomicBool) {
    failed.store(true, Ordering::Release);
    stop.store(true, Ordering::Release);
}

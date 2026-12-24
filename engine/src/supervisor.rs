// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Supervised control loop with a bounded safety verifier

//! Pure-Rust supervisory execution and verification pipeline.

#![deny(missing_docs)]

use core_affinity;
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::Duration;
use std::{error::Error, fmt};
use z3::{
    ast::{Bool, Int},
    SatResult, Solver,
};

const NUM_PLACES: usize = 4;
const NUM_TRANSITIONS: usize = 3;
const VERIFICATION_DEPTH: usize = 4;
const SAFETY_THRESHOLD_P3: i64 = 100;
const DEFAULT_SNAPSHOT_CAPACITY: usize = 2;
const DEFAULT_SNAPSHOT_PERIOD: u64 = 30;
const DEFAULT_STEP_INTERVAL_NS: u64 = 0;

// Transition structure for the transfer net used by the verifier.
const W_IN: [[i64; NUM_PLACES]; NUM_TRANSITIONS] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]];

const W_OUT: [[i64; NUM_PLACES]; NUM_TRANSITIONS] = [[0, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]];

/// Snapshot transferred from the RT loop to the Z3 worker.
#[derive(Clone, Debug)]
pub struct PetriNetSnapshot {
    /// Control-loop step at which the snapshot was taken.
    pub step_index: u64,
    /// Marking of the four places; place 3 is the error sink the verifier bounds.
    pub active_markings: Vec<i64>,
    /// Rate of each of the three transitions, then the step's control output.
    pub transition_rates: Vec<f64>,
}

/// Shared supervisor state for RT loop + worker lane.
#[derive(Clone, Debug)]
pub struct SupervisorState {
    /// Set by the verifier on a failed check, or by a forced shutdown; the control loop
    /// stops when it is set.
    pub safe_shutdown_flag: Arc<AtomicBool>,
    /// Bounded channel to the verifier; a snapshot sent while it is full is dropped.
    pub tx_snapshot: Sender<PetriNetSnapshot>,
}

/// Why a supervised run ended without a step count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SupervisorExecutionError {
    /// `n_neurons` was 0.
    InvalidNeuronCount,
    /// The verifier failed a snapshot, including one still queued when the loop ended.
    SafetyViolation,
    /// The verifier thread ended without a verdict, for example after a panic in it, so the
    /// run is not known to be safe.
    VerifierEnded,
    /// The run was stopped by a forced shutdown while the verifier had failed no snapshot.
    ForcedShutdown,
}

impl fmt::Display for SupervisorExecutionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidNeuronCount => f.write_str("n_neurons must be > 0"),
            Self::SafetyViolation => f.write_str("safety contract violation detected"),
            Self::VerifierEnded => f.write_str("the safety verifier ended without a verdict"),
            Self::ForcedShutdown => f.write_str("the run was stopped by a forced shutdown"),
        }
    }
}

impl Error for SupervisorExecutionError {}

#[derive(Debug)]
struct LightweightSnnPool {
    step_index: u64,
    n_neurons: usize,
    rng: u64,
    transition_rates: [f64; NUM_TRANSITIONS],
    markings: [i64; NUM_PLACES],
}

impl LightweightSnnPool {
    fn new(n_neurons: usize, seed: u64) -> Self {
        Self {
            step_index: 0,
            n_neurons,
            rng: seed ^ 0xA3BF_0000_1234_5678u64,
            transition_rates: [0.0; NUM_TRANSITIONS],
            markings: [12, 15, 8, 0],
        }
    }

    fn step(&mut self) -> f64 {
        self.step_index = self.step_index.saturating_add(1);
        self.rng = self
            .rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);

        let drift = ((self.rng >> 32) as i64) & 0xF;
        let drift = drift.saturating_sub(6);

        // Deterministic signed updates keep markings bounded.
        for (idx, mark) in self.markings.iter_mut().enumerate() {
            let local = ((drift + idx as i64) as f64) / 10.0;
            *mark = (*mark + drift)
                .clamp(0, 200)
                .saturating_add((self.n_neurons as i64) % 2);
            self.transition_rates[idx % NUM_TRANSITIONS] = local.abs();
        }

        // Add a slow rise in the error channel to exercise safety detection.
        self.markings[3] = (self.markings[3] + ((self.step_index as i64) / 8).min(2)) % 210;

        (self.rng as f64) / (u64::MAX as f64)
    }

    fn snapshot(&self, snapshot_step: u64, control_output: f64) -> PetriNetSnapshot {
        let mut transition_rates = self.transition_rates.to_vec();
        transition_rates.push(control_output);

        PetriNetSnapshot {
            step_index: snapshot_step,
            active_markings: self.markings.to_vec(),
            transition_rates,
        }
    }
}

fn bind_core(core_index: usize) {
    let Some(core_ids) = core_affinity::get_core_ids() else {
        return;
    };
    if let Some(core_id) = core_ids.get(core_index) {
        let _ = core_affinity::set_for_current(*core_id);
    }
}

/// Check with Z3 that no firing sequence of the transfer net reaches an unsafe marking.
///
/// Starting from the snapshot's marking (a missing place reads as 0), any set of the three
/// transitions may fire at each of `depth` steps while every marking stays non-negative.
/// Returns true when no sequence puts more than 100 tokens in place 3 after any of those
/// steps, which is also the answer for a `depth` of 0; a sequence that does, or an
/// undecided solver, gives false. A snapshot holding a negative marking is no valid state of
/// the net and gives false before the solver runs: asserted into the solver it would make
/// every query unsatisfiable, which reads as "safe".
pub fn verify_bounds_at_depth(snapshot: &PetriNetSnapshot, depth: usize) -> bool {
    if snapshot.active_markings.iter().any(|&marking| marking < 0) {
        return false;
    }
    // Since z3 0.21 the crate manages the context globally/thread-locally; AST and Solver
    // constructors no longer take an explicit `&Context`.
    let solver = Solver::new();

    let mut markings = Vec::with_capacity(depth + 1);
    for step in 0..=depth {
        let mut step_markings = Vec::with_capacity(NUM_PLACES);
        for place in 0..NUM_PLACES {
            let initial = i64::from(*snapshot.active_markings.get(place).unwrap_or(&0));
            if step == 0 {
                step_markings.push(Int::from_i64(initial));
            } else {
                step_markings.push(Int::new_const(format!("mark_{step}_{place}")));
            }
        }
        markings.push(step_markings);
    }

    let mut firings = Vec::with_capacity(depth);
    for step in 0..depth {
        let mut step_firings = Vec::with_capacity(NUM_TRANSITIONS);
        for transition in 0..NUM_TRANSITIONS {
            step_firings.push(Bool::new_const(format!("fire_{step}_{transition}")));
        }
        firings.push(step_firings);
    }

    for place in 0..NUM_PLACES {
        solver.assert(markings[0][place].ge(Int::from_i64(0)));
    }

    for step in 0..depth {
        for place in 0..NUM_PLACES {
            let mut next_value = markings[step][place].clone();

            for transition in 0..NUM_TRANSITIONS {
                let fire = &firings[step][transition];
                let as_int = fire.ite(&Int::from_i64(1), &Int::from_i64(0));

                let win = Int::from_i64(W_IN[transition][place]);
                let wout = Int::from_i64(W_OUT[transition][place]);
                if W_IN[transition][place] != 0 {
                    next_value -= &win * &as_int;
                }
                if W_OUT[transition][place] != 0 {
                    next_value += &wout * &as_int;
                }
            }

            solver.assert(markings[step + 1][place]._eq(&next_value));
            solver.assert(markings[step + 1][place].ge(Int::from_i64(0)));
        }
    }

    // Safety condition: no marking in error sink exceeds threshold.
    let threshold = Int::from_i64(SAFETY_THRESHOLD_P3);
    let mut violation_conditions: Vec<Bool> = Vec::with_capacity(depth);
    for step in 1..=depth {
        violation_conditions.push(markings[step][3].gt(&threshold));
    }
    if !violation_conditions.is_empty() {
        let violation = Bool::or(&violation_conditions);
        solver.assert(&violation);
    } else {
        return true;
    }

    match solver.check() {
        SatResult::Unsat => true,
        SatResult::Sat => false,
        SatResult::Unknown => false,
    }
}

/// Start the verifier thread: it checks each received snapshot at depth 4 and, on the first
/// that fails, sets `shutdown_flag` and stops. It ends when the channel closes. The thread is
/// pinned to `target_core` when that core exists.
pub fn spawn_z3_verification_worker(
    rx_snapshot: Receiver<PetriNetSnapshot>,
    shutdown_flag: Arc<AtomicBool>,
    target_core: usize,
) -> thread::JoinHandle<()> {
    spawn_verifier(
        rx_snapshot,
        shutdown_flag,
        Arc::new(AtomicBool::new(false)),
        target_core,
        verify_bounds_at_depth,
    )
}

/// Start a verifier thread that checks each snapshot with `verify` and, on the first that
/// fails, sets `failed` and then `shutdown_flag`, and stops. `failed` tells a failed snapshot
/// apart from a forced shutdown, which sets `shutdown_flag` alone.
fn spawn_verifier(
    rx_snapshot: Receiver<PetriNetSnapshot>,
    shutdown_flag: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    target_core: usize,
    verify: fn(&PetriNetSnapshot, usize) -> bool,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        bind_core(target_core);

        for snapshot in rx_snapshot {
            if !verify(&snapshot, VERIFICATION_DEPTH) {
                publish_failure(&failed, &shutdown_flag);
                break;
            }
        }
    })
}

fn execute_snn_control_loop(
    mut pool: LightweightSnnPool,
    supervisor: &SupervisorState,
    snapshot_period: u64,
    target_core: usize,
    max_steps: u64,
    step_interval_ns: u64,
) -> u64 {
    bind_core(target_core);

    let snapshot_period = snapshot_period.max(1);
    let mut executed_steps = 0;

    loop {
        if supervisor.safe_shutdown_flag.load(Ordering::Acquire) {
            break;
        }

        if max_steps != 0 && executed_steps >= max_steps {
            break;
        }

        let control_output = pool.step();
        executed_steps = executed_steps.saturating_add(1);

        if pool.step_index.is_multiple_of(snapshot_period) {
            let snapshot = pool.snapshot(pool.step_index, control_output);
            match supervisor.tx_snapshot.try_send(snapshot) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {}
                Err(TrySendError::Disconnected(_)) => break,
            }
        }

        if step_interval_ns != 0 {
            thread::sleep(Duration::from_nanos(step_interval_ns));
        }
    }

    executed_steps
}

mod run_flags;
use run_flags::{publish_failure, RunFlags};

fn run_supervisor_steps_with_flags(
    n_neurons: usize,
    seed: u64,
    snapshot_period: u64,
    step_interval_ns: u64,
    core_snn: usize,
    core_z3: usize,
    max_steps: u64,
    flags: &RunFlags,
    verify: fn(&PetriNetSnapshot, usize) -> bool,
) -> Result<u64, SupervisorExecutionError> {
    if n_neurons == 0 {
        return Err(SupervisorExecutionError::InvalidNeuronCount);
    }

    let safe_shutdown_flag = flags.stop.clone();

    let (tx_snapshot, rx_snapshot) = bounded::<PetriNetSnapshot>(DEFAULT_SNAPSHOT_CAPACITY);
    let z3_handle = spawn_verifier(
        rx_snapshot,
        safe_shutdown_flag.clone(),
        flags.failed.clone(),
        core_z3,
        verify,
    );

    let pool = LightweightSnnPool::new(n_neurons, seed);
    let executed = {
        let supervisor = SupervisorState {
            safe_shutdown_flag: safe_shutdown_flag.clone(),
            tx_snapshot,
        };
        execute_snn_control_loop(
            pool,
            &supervisor,
            snapshot_period,
            core_snn,
            max_steps,
            step_interval_ns,
        )
    };

    // All snapshot senders are dropped here so the Z3 worker can observe EOF.
    let verifier_outcome = z3_handle.join();

    if flags.tripped() {
        return Err(SupervisorExecutionError::SafetyViolation);
    }
    if verifier_outcome.is_err() {
        return Err(SupervisorExecutionError::VerifierEnded);
    }
    if safe_shutdown_flag.load(Ordering::Acquire) {
        return Err(SupervisorExecutionError::ForcedShutdown);
    }

    Ok(executed)
}

/// Run the control loop and its verifier until `max_steps` steps or a shutdown.
///
/// A snapshot is offered to the verifier every `snapshot_period` steps (at least 1) and is
/// dropped when two are already waiting; the loop sleeps `step_interval_ns` between steps
/// when that is not 0. The run ends after `max_steps` steps (0 sets no limit), when the
/// verifier fails a snapshot, or at the first snapshot offered after the verifier thread
/// ended. Returns the number of steps executed when the verifier ended normally and failed
/// no snapshot.
///
/// # Errors
///
/// - [`SupervisorExecutionError::InvalidNeuronCount`] for 0 neurons;
/// - [`SupervisorExecutionError::SafetyViolation`] when the verifier failed a snapshot,
///   including one still queued when the loop ended;
/// - [`SupervisorExecutionError::VerifierEnded`] when the verifier thread ended without a
///   verdict, for example after a panic in it (every profile unwinds).
pub fn run_supervisor_steps(
    n_neurons: usize,
    seed: u64,
    snapshot_period: u64,
    step_interval_ns: u64,
    core_snn: usize,
    core_z3: usize,
    max_steps: u64,
) -> Result<u64, SupervisorExecutionError> {
    run_supervisor_steps_with_flags(
        n_neurons,
        seed,
        snapshot_period,
        step_interval_ns,
        core_snn,
        core_z3,
        max_steps,
        &RunFlags::new(),
        verify_bounds_at_depth,
    )
}

#[pyclass(
    name = "PySpikingControllerPool",
    module = "sc_neurocore_engine.sc_neurocore_engine"
)]
/// Python handle on a supervised control loop.
///
/// `start` runs the loop of [`run_supervisor_steps`] with this handle's flags. It clears them
/// first: that is the contract, so a shutdown forced before `start` does not carry into the
/// run. The loop runs without the GIL, so another Python thread can call `force_shutdown`
/// while it runs.
pub struct PySpikingControllerPool {
    n_neurons: usize,
    seed: u64,
    snapshot_period: u64,
    step_interval_ns: u64,
    flags: RunFlags,
}

#[pymethods]
impl PySpikingControllerPool {
    #[new]
    #[pyo3(signature = (n_neurons=64, seed=7, step_interval_ns=DEFAULT_STEP_INTERVAL_NS, snapshot_period=DEFAULT_SNAPSHOT_PERIOD))]
    fn new(
        n_neurons: usize,
        seed: u64,
        step_interval_ns: u64,
        snapshot_period: u64,
    ) -> PyResult<Self> {
        if n_neurons == 0 {
            return Err(PyRuntimeError::new_err("n_neurons must be > 0."));
        }

        Ok(Self {
            n_neurons,
            seed,
            snapshot_period,
            step_interval_ns,
            flags: RunFlags::new(),
        })
    }

    /// Start native supervisor execution.
    ///
    /// * `core_snn`: Core affinity target for the real-time SNN lane.
    /// * `core_z3`: Core affinity target for the verifier lane.
    /// * `max_steps`: Hard runtime limit (0 for no hard limit).
    ///
    /// The loop runs without the Python GIL, so that another Python thread can call
    /// `force_shutdown` while it runs; with the GIL held, that call waited for the loop.
    ///
    /// The pool marks the run active before releasing the GIL. A stop requested while
    /// idle has no effect. Once active, even a stop before the first step counts.
    /// Only one run may use this pool at a time. A concurrent start raises a
    /// `RuntimeError` without resetting the active run. Separate pools can run concurrently.
    ///
    /// Returns the number of steps executed. Raises `RuntimeError` naming the cause when the
    /// verifier failed a snapshot, when the verifier ended without a verdict, or when
    /// `force_shutdown` stopped the run.
    #[pyo3(signature = (core_snn=1, core_z3=2, max_steps=0))]
    fn start(
        &self,
        py: Python<'_>,
        core_snn: usize,
        core_z3: usize,
        max_steps: usize,
    ) -> PyResult<usize> {
        let (n_neurons, seed, snapshot_period, step_interval_ns) = (
            self.n_neurons,
            self.seed,
            self.snapshot_period,
            self.step_interval_ns,
        );
        let flags = &self.flags;
        let run = flags
            .try_begin()
            .ok_or_else(|| PyRuntimeError::new_err("This supervisor pool is already running."))?;
        let outcome = py.detach(move || {
            run_supervisor_steps_with_flags(
                n_neurons,
                seed,
                snapshot_period,
                step_interval_ns,
                core_snn,
                core_z3,
                max_steps as u64,
                flags,
                verify_bounds_at_depth,
            )
        });
        // A stop can arrive after the final step while Python is reacquiring the GIL.
        // A verifier error still takes precedence over a simultaneous stop.
        let outcome = if run.finish() && outcome.is_ok() {
            Err(SupervisorExecutionError::ForcedShutdown)
        } else {
            outcome
        };
        match outcome {
            Ok(executed) => Ok(executed as usize),
            Err(SupervisorExecutionError::SafetyViolation) => Err(PyRuntimeError::new_err(
                "Hardware execution terminated: safety contract violation detected by Z3 worker.",
            )),
            Err(SupervisorExecutionError::VerifierEnded) => Err(PyRuntimeError::new_err(
                "Hardware execution terminated: the Z3 safety verifier ended without a verdict.",
            )),
            Err(SupervisorExecutionError::ForcedShutdown) => Err(PyRuntimeError::new_err(
                "Hardware execution stopped: force_shutdown was called.",
            )),
            Err(SupervisorExecutionError::InvalidNeuronCount) => Err(PyRuntimeError::new_err(
                SupervisorExecutionError::InvalidNeuronCount.to_string(),
            )),
        }
    }

    /// Say whether the verifier failed a snapshot in the last run.
    ///
    /// A forced shutdown does not trip it. `start` clears it when the next run begins.
    fn is_safety_tripped(&self) -> bool {
        self.flags.tripped()
    }

    /// Ask the running loop to stop; `start` then raises a `RuntimeError` saying so.
    ///
    /// Idle calls have no effect on future runs. After `start` marks a run active, a
    /// request counts until the run closes, including before its first control step.
    /// A verifier error takes precedence if both occur.
    fn force_shutdown(&self) {
        self.flags.force_shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn panicking_verifier(_snapshot: &PetriNetSnapshot, _depth: usize) -> bool {
        panic!("a verifier that ends without a verdict");
    }

    fn accepting_verifier(_snapshot: &PetriNetSnapshot, _depth: usize) -> bool {
        true
    }

    /// Derive a deadline from a complete run on this host.
    fn supervisor_patience() -> Duration {
        // A run of one step starts and ends both threads: what this host needs for that sets
        // how long a stopped run may take to end. It has a thread of its own, because a run
        // binds its thread to a processor.
        let begun = Instant::now();
        let single = thread::spawn(|| {
            run_supervisor_steps_with_flags(
                4,
                7,
                1,
                0,
                0,
                0,
                1,
                &RunFlags::new(),
                accepting_verifier,
            )
        });
        assert_eq!(single.join().expect("the single step returns"), Ok(1));
        (begun.elapsed() * 1000).clamp(Duration::from_secs(30), Duration::from_secs(600))
    }

    /// Fail a lost stop promptly even for a control loop with no step limit.
    fn await_stop(
        run: thread::JoinHandle<Result<u64, SupervisorExecutionError>>,
        patience: Duration,
    ) -> Result<u64, SupervisorExecutionError> {
        let waiting = Instant::now();
        loop {
            assert!(waiting.elapsed() < patience, "the supervisor did not stop");
            thread::sleep(Duration::from_millis(1));
            if run.is_finished() {
                return run.join().expect("the run thread returns");
            }
        }
    }

    /// Only the verifier can stop this run, by closing the channel or refusing a snapshot.
    fn run_until_verdict(
        verify: fn(&PetriNetSnapshot, usize) -> bool,
    ) -> Result<u64, SupervisorExecutionError> {
        let patience = supervisor_patience();
        let run = thread::spawn(move || {
            run_supervisor_steps_with_flags(4, 7, 1, 0, 0, 0, 0, &RunFlags::new(), verify)
        });
        await_stop(run, patience)
    }

    #[test]
    fn a_verifier_that_ends_without_a_verdict_is_reported_not_counted_as_safe() {
        assert_eq!(
            run_until_verdict(panicking_verifier),
            Err(SupervisorExecutionError::VerifierEnded)
        );
    }

    #[test]
    fn a_full_channel_drops_a_snapshot_but_not_the_run() {
        use std::sync::atomic::AtomicU64;

        // With one offer per step a gap proves that the producer filled the channel
        // and continued until the verifier could receive a later snapshot.
        static LAST_STEP: AtomicU64 = AtomicU64::new(0);
        LAST_STEP.store(0, Ordering::Relaxed);
        let outcome = run_until_verdict(|snapshot, _| {
            thread::sleep(Duration::from_millis(1));
            let previous = LAST_STEP.swap(snapshot.step_index, Ordering::Relaxed);
            snapshot.step_index == previous + 1
        });
        assert_eq!(outcome, Err(SupervisorExecutionError::SafetyViolation));
    }

    #[test]
    fn a_forced_shutdown_is_reported_as_such_and_trips_no_safety_flag() {
        let patience = supervisor_patience();
        // Claim the run before starting its worker, just as Python does before detaching.
        // One stop must suffice even if the worker has not taken its first step.
        let flags = Arc::new(RunFlags::new());
        let active = flags.try_begin().expect("idle pool");
        let worker = Arc::clone(&flags);
        let run = thread::spawn(move || {
            run_supervisor_steps_with_flags(4, 7, 1, 0, 0, 0, 0, &worker, accepting_verifier)
        });
        assert!(flags.force_shutdown());
        let outcome = await_stop(run, patience);
        assert_eq!(outcome, Err(SupervisorExecutionError::ForcedShutdown));
        assert!(active.finish());
        assert!(!flags.tripped());
    }

    #[test]
    fn unwinding_releases_the_pool_without_losing_the_last_verdict() {
        let flags = Arc::new(RunFlags::new());
        let owner = Arc::clone(&flags);
        let aborted = thread::spawn(move || {
            let _run = owner.try_begin().expect("idle pool");
            let outcome =
                run_supervisor_steps_with_flags(4, 7, 1, 0, 0, 0, 1, &owner, |_, _| false);
            assert_eq!(outcome, Err(SupervisorExecutionError::SafetyViolation));
            // A competing start must leave the pending verdict and stop intact.
            thread::scope(|scope| {
                scope.spawn(|| assert!(owner.try_begin().is_none()));
            });
            assert!(owner.tripped());
            assert!(owner.stop.load(Ordering::Acquire));
            panic!("owner exited before finish");
        });
        let error = aborted.join().expect_err("owner must unwind");
        assert_eq!(
            error.downcast_ref::<&str>(),
            Some(&"owner exited before finish")
        );
        assert!(!flags.force_shutdown());
        assert!(flags.tripped());

        let next = flags.try_begin().expect("unwinding released the pool");
        assert!(!flags.tripped());
        let outcome =
            run_supervisor_steps_with_flags(4, 7, 1, 0, 0, 0, 1, &flags, accepting_verifier);
        assert_eq!(outcome, Ok(1));
        assert!(!next.finish());
    }

    #[test]
    fn a_shutdown_forced_before_the_run_does_not_carry_into_it() {
        let flags = RunFlags::new();
        assert!(!flags.force_shutdown());
        let _run = flags.try_begin().expect("idle pool");
        let outcome =
            run_supervisor_steps_with_flags(4, 7, 1, 0, 0, 0, 10, &flags, accepting_verifier);
        assert_eq!(outcome, Ok(10));
    }

    #[test]
    fn each_error_names_its_cause() {
        assert_eq!(
            SupervisorExecutionError::VerifierEnded.to_string(),
            "the safety verifier ended without a verdict"
        );
        assert_eq!(
            SupervisorExecutionError::ForcedShutdown.to_string(),
            "the run was stopped by a forced shutdown"
        );
    }
}

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantum Cognition CLI

"""CLI entry point for the quantum cognition learning system.

Usage::

    # One-shot: index a repo, run learning steps, save state
    python -m sc_neurocore.quantum_cognition learn /path/to/repo

    # Continuous daemon: learn in cycles, each from other parts of the collection
    python -m sc_neurocore.quantum_cognition daemon --dashboard

    # Print saved learning state
    python -m sc_neurocore.quantum_cognition status

The daemon mode replaces the legacy ``run_gotm_brain.sh`` bash script,
using the ``agentic-shared/llm`` library for LLM communication instead
of raw ``curl`` calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timezone
from types import FrameType
from typing import Any

import numpy as np

from .gotm_brain import GOTMBrain, LearningStep

logger = logging.getLogger("sc_neurocore.quantum_cognition")

#: Root of the operator's collection, taken from the environment rather than
#: written down. A published wheel must not carry one workstation's absolute
#: path as a default: it exists on exactly one machine, and every other
#: installation would silently point at nothing. Unset means "no default" —
#: a path is then required, and the CLI says so.
GOTM_ROOT_ENV_VAR = "SC_NEUROCORE_GOTM_ROOT"
_DEFAULT_GOTM_PATH = os.environ.get(GOTM_ROOT_ENV_VAR, "")
_DEFAULT_STATE_FILE = "gotm_brain_state.json"
#: Below that root alone. Without one the records are written only where ``--snn-dir`` says.
_DEFAULT_SNN_DIR = (
    os.path.join(_DEFAULT_GOTM_PATH, "04_ARCANE_SAPIENCE", "snn_stimuli")
    if _DEFAULT_GOTM_PATH
    else ""
)


def _emit_snn_stimulus(snn_dir: str, chunk_summary: str, directive: str, step_index: int) -> None:
    """Write a canonical Remanentia SNN stimulus record.

    Parameters
    ----------
    snn_dir : str
        Directory that receives the JSON stimulus file. Empty means no record.
    chunk_summary : str
        Summary of the indexed content chunk that drove the learning step.
    directive : str
        Learning directive selected for the step.
    step_index : int
        Monotonic learning-step index from :class:`~.gotm_brain.LearningStep`.
    """
    if not snn_dir:
        return
    timestamp = datetime.now(timezone.utc)
    payload = {
        "content": f"QC step {step_index}: {directive} - {chunk_summary[:100]}",
        "project": "SC-NEUROCORE",
        "actor": "system",
        "timestamp": int(timestamp.timestamp()),
        "entities": ["SC-NEUROCORE", "quantum_cognition"],
        "kind": "event",
        "source_ref": "sc_neurocore.quantum_cognition.__main__:_emit_snn_stimulus",
    }
    path = os.path.join(snn_dir, f"qc_{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}_{step_index}.json")
    try:
        os.makedirs(snn_dir, exist_ok=True)
        text = json.dumps(payload, sort_keys=True, allow_nan=False)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    except OSError as exc:
        logger.warning("SNN stimulus write failed: %s", exc)


def _make_llm_endpoint(model: str | None) -> Any:
    """Create an agentic-shared endpoint for an explicit local model override.

    Parameters
    ----------
    model : str | None
        Local model alias passed through ``--model``. ``None`` keeps LLM guidance
        disabled for deterministic offline CLI runs.

    Returns
    -------
    Any
        An ``agentic-shared`` endpoint object when the local library is importable;
        otherwise ``None`` after logging a warning.
    """
    if model is None:
        return None
    try:
        from llm import Endpoint

        return Endpoint(model=model)
    except ImportError:
        logger.warning("agentic-shared not available, --model ignored")
        return None


def _repository(args: argparse.Namespace) -> str | None:
    """Return the directory to learn from, or log why there is none.

    The working directory is never taken in its place: a silent fallback would
    read whatever tree the process happens to be in.
    """
    repo_path: str = args.repo_path or _DEFAULT_GOTM_PATH
    if not repo_path:
        logger.error(
            "No repository given. Pass a path, or set %s to the root of your collection.",
            GOTM_ROOT_ENV_VAR,
        )
        return None
    if not os.path.isdir(repo_path):
        logger.error("There is no directory %s to learn from.", repo_path)
        return None
    return repo_path


def _resumed_brain(args: argparse.Namespace) -> GOTMBrain | None:
    """Return a brain with the saved state, or log that the state file does not fit.

    The file stays as it is, so a state that was saved with other settings is not lost.
    """
    brain = GOTMBrain(
        n_neurons=args.n_neurons,
        seed=args.seed,
        llm_endpoint=_make_llm_endpoint(args.model),
    )
    if args.state_file and os.path.exists(args.state_file):
        try:
            brain.load_state(args.state_file)
        except OSError as exc:
            logger.error("Cannot read state file %s: %s", args.state_file, exc.strerror)
            return None
        except (ValueError, LookupError, TypeError, AttributeError):
            logger.error(
                "State file %s holds no state of a brain with %d neurons. Name another file, "
                "or the number of neurons it was saved with.",
                args.state_file,
                args.n_neurons,
            )
            return None
        logger.info(
            "Resumed from %s (%d prior steps)",
            args.state_file,
            brain.get_learning_state()["total_steps"],
        )
    return brain


def _saved(brain: GOTMBrain, state_file: str | None) -> bool:
    """Write the state where a file is named, and log a file that cannot be written."""
    if not state_file:
        return True
    try:
        brain.save_state(state_file)
    except OSError as exc:
        logger.error("Cannot write state file %s: %s", state_file, exc.strerror)
        return False
    return True


def cmd_learn(args: argparse.Namespace) -> int:
    """Run one bounded learning pass over a repository.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``learn`` sub-command arguments, including the repository path,
        state-file path, model override, and SNN stimulus directory.

    Returns
    -------
    int
        Process-style exit code, ``0`` after the learning pass and state write
        complete, ``1`` when the state cannot be written, ``2`` when there is no
        repository or the state file does not fit.
    """
    repo_path = _repository(args)
    if repo_path is None:
        return 2
    brain = _resumed_brain(args)
    if brain is None:
        return 2
    logger.info("Learning from: %s", repo_path)
    steps = brain.learn_from_repo(
        repo_path,
        max_chunks=args.max_chunks,
    )

    # Emit SNN stimuli for each step
    for step in steps:
        _emit_snn_stimulus(args.snn_dir, step.chunk_summary, step.directive, step.step_index)

    saved = _saved(brain, args.state_file)

    # Print summary
    state = brain.get_learning_state()
    print(f"\n{'=' * 60}")
    print(f"Learning complete: {len(steps)} chunks processed")
    print(f"  Total steps:   {state['total_steps']}")
    print(f"  Total spikes:  {state['total_spikes']}")
    print(f"  Avg ATP:       {state['avg_atp']:.4f}")
    print(f"  Avg entangle:  {state['avg_entanglement']:.6f}")
    print(f"  LLM available: {state['has_llm']}")
    print(f"  Backend:       {state['bridge_backend']}")
    print(f"{'=' * 60}")

    return 0 if saved else 1


def _report_cycle(brain: GOTMBrain, cycle: int, steps: list[LearningStep]) -> None:
    """Print what one cycle of the daemon learned and the state it left."""
    state = brain.get_learning_state()
    print(f"\033[1;33m--- Cycle {cycle} Report ---\033[0m")
    print(f"  Chunks: {len(steps)}  Spikes: {sum(s.n_spikes for s in steps)}")
    print(f"  ATP: {state['avg_atp']:.4f}  Entanglement: {state['avg_entanglement']:.6f}")


def _pause(seconds: int, ended: Callable[[], bool]) -> None:
    """Wait the seconds one by one, and no further once the daemon is asked to end."""
    for _ in range(seconds):
        if ended():
            break
        time.sleep(1)


def cmd_daemon(args: argparse.Namespace) -> int:
    """Run the continuous repository-learning daemon.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``daemon`` sub-command arguments, including cycle size, sleep
        interval, state-file path, optional dashboard flag, and stimulus directory.

    Returns
    -------
    int
        Process-style exit code, ``0`` after graceful shutdown and final state
        persistence, ``1`` when that state cannot be written or the repository
        vanished, ``2`` when there is no repository or the state file does not fit.
    """
    repo_path = _repository(args)
    if repo_path is None:
        return 2
    brain = _resumed_brain(args)
    if brain is None:
        return 2

    stop_signal: int | None = None

    def request_stop(signum: int, frame: FrameType | None) -> None:
        """Record the signal without writing to a stream it may have interrupted."""
        nonlocal stop_signal
        stop_signal = signum

    with ExitStack() as handlers:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(sig, request_stop)
            handlers.callback(signal.signal, sig, previous)
        status = _daemon_cycles(args, repo_path, brain, lambda: stop_signal is not None)
        if stop_signal is not None:
            logger.info("Received signal %d, shutting down gracefully...", stop_signal)
        return status


def _daemon_cycles(
    args: argparse.Namespace, repo_path: str, brain: GOTMBrain, ended: Callable[[], bool]
) -> int:
    """Finish the current cycle on a stop request and save before reporting the exit."""
    cycle = 0
    status = 0

    # Optional dashboard
    dashboard = None
    if args.dashboard:
        try:
            from .dashboard import TerminalDashboard

            dashboard = TerminalDashboard()
        except ImportError:
            logger.warning("Dashboard module not available")

    print("\033[1;35m--- GOTM Brain Daemon Started ---\033[0m")
    print(
        f"  Neurons: {args.n_neurons}  |  LLM: {brain.get_learning_state()['has_llm']}  |  Path: {repo_path}"
    )
    print(f"  State file: {args.state_file}")
    print("  Press Ctrl+C to stop (state auto-saved)\n")

    try:
        while not ended():
            cycle += 1
            logger.info("--- Cycle %d ---", cycle)

            try:
                steps = brain.learn_from_repo(
                    repo_path,
                    max_chunks=args.max_chunks,
                    shuffle=True,
                )
            except FileNotFoundError:
                logger.error("The directory %s is not there any more.", repo_path)
                status = 1
                break

            # SNN stimuli
            for step in steps:
                _emit_snn_stimulus(
                    args.snn_dir,
                    step.chunk_summary,
                    step.directive,
                    step.step_index,
                )

            # Dashboard update
            if dashboard is not None:
                dashboard.draw(brain)

            _report_cycle(brain, cycle, steps)

            # Persist state after every cycle
            _saved(brain, args.state_file)

            if ended():
                break

            logger.info("Sleeping %ds before next cycle...", args.sleep)
            _pause(args.sleep, ended)

    finally:
        # Always save state on exit
        saved = _saved(brain, args.state_file)
        if saved and args.state_file:
            print(f"\n\033[1;32mState saved to {args.state_file}\033[0m")

    return status if saved else 1


def _state_lines(state: dict[str, Any]) -> list[str]:
    """Return the lines that describe a saved state."""
    lines = [
        f"  Neurons:         {state['n_neurons']}",
        f"  Total steps:     {state['total_steps']}",
        f"  Backend:         {state.get('bridge_backend', '?')}",
        f"  History length:  {len(state.get('history', []))}",
    ]

    pool = state.get("pool_state", {})
    emap = pool.get("entanglement_map", [])
    if emap:
        arr = np.array(emap)
        lines += [
            f"  Avg entangle:    {np.mean(arr):.6f}",
            f"  Max entangle:    {np.max(arr):.6f}",
            f"  Measurements:    {pool.get('measurement_count', 0)}",
        ]

    neurons = state.get("neuron_states", [])
    if neurons:
        atps = [n.get("atp_level", 0) for n in neurons]
        lines += [
            f"  Total spikes:    {sum(n.get('total_spikes', 0) for n in neurons)}",
            f"  Metabolic fails: {sum(n.get('metabolic_failures', 0) for n in neurons)}",
            f"  Avg ATP:         {np.mean(atps):.4f}",
        ]

    history = state.get("history", [])
    if history:
        lines.append("\n  Last 5 learning steps:")
        lines += [
            f"    [{h['step']:4d}] {h['directive']:10s} "
            f"spikes={h['n_spikes']:3d} ATP={h['avg_atp']:.3f} "
            f"ent={h['avg_entanglement']:.5f}"
            for h in history[-5:]
        ]
    return lines


def cmd_status(args: argparse.Namespace) -> int:
    """Print a saved learning-state summary.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed ``status`` sub-command arguments containing the state-file path.

    Returns
    -------
    int
        ``0`` when a readable state file is summarised, ``1`` when the file is
        absent, empty, unreadable, or holds something else.
    """
    if not args.state_file or not os.path.exists(args.state_file):
        print("No saved state found.")
        print(f"  Expected: {args.state_file}")
        return 1

    try:
        if os.path.getsize(args.state_file) == 0:
            print("No saved state found (file is empty).")
            print(f"  Path: {args.state_file}")
            return 1
        with open(args.state_file, encoding="utf-8") as f:
            state = json.load(f)
    except OSError as exc:
        print(f"Cannot read state file: {exc.strerror}")
        return 1
    except ValueError:
        print("Cannot read state file: it is no complete JSON text")
        return 1
    try:
        lines = _state_lines(state)
    except (LookupError, TypeError, ValueError, AttributeError):
        print("Cannot read state file: it holds no state of a brain")
        return 1

    print(f"\n{'=' * 60}")
    print(f"GOTM Brain State: {args.state_file}")
    print(f"{'=' * 60}")
    print("\n".join(lines))
    print(f"{'=' * 60}")
    return 0


def _at_least(minimum: int) -> Callable[[str], int]:
    """Return a reader of whole numbers from a smallest one on, for the command line."""

    def read(text: str) -> int:
        try:
            number = int(text)
        except ValueError:
            number = minimum - 1
        if number < minimum:
            raise argparse.ArgumentTypeError(f"{text!r} is not a whole number from {minimum} on")
        return number

    return read


def main(argv: list[str] | None = None) -> int:
    """Dispatch the quantum-cognition CLI.

    Parameters
    ----------
    argv : list[str] | None, default=None
        Optional argument vector. ``None`` uses ``sys.argv`` through
        :mod:`argparse`.

    Returns
    -------
    int
        Process-style exit code from the selected sub-command, or ``0`` after
        printing help when no sub-command is provided.
    """
    parser = argparse.ArgumentParser(
        prog="python -m sc_neurocore.quantum_cognition",
        description="GOTM Quantum Cognition Brain — learning system CLI",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    sub = parser.add_subparsers(dest="command", help="Sub-commands")

    # --- learn ---
    p_learn = sub.add_parser("learn", help="One-shot learning from a repository")
    p_learn.add_argument(
        "repo_path",
        nargs="?",
        default=None,
        help=f"Repository path (default: ${GOTM_ROOT_ENV_VAR})",
    )
    p_learn.add_argument(
        "--max-chunks", type=_at_least(1), default=None, help="Max chunks to process"
    )
    p_learn.add_argument(
        "--n-neurons",
        type=_at_least(2),
        default=32,
        help="Number of neurons (minimum 2, default 32)",
    )
    p_learn.add_argument("--seed", type=_at_least(0), default=42, help="Random seed")
    p_learn.add_argument("--model", default=None, help="LLM model alias (e.g. qwq:32b, gemma4:e4b)")
    p_learn.add_argument(
        "--state-file", default=_DEFAULT_STATE_FILE, help="Path to save/restore brain state"
    )
    p_learn.add_argument(
        "--snn-dir",
        default=_DEFAULT_SNN_DIR,
        help="SNN stimuli output directory (default: none, or below that root)",
    )

    # --- daemon ---
    p_daemon = sub.add_parser("daemon", help="Continuous learning daemon")
    p_daemon.add_argument(
        "repo_path",
        nargs="?",
        default=None,
        help=f"Repository path (default: ${GOTM_ROOT_ENV_VAR})",
    )
    p_daemon.add_argument(
        "--max-chunks", type=_at_least(1), default=50, help="Max chunks per cycle (default: 50)"
    )
    p_daemon.add_argument(
        "--n-neurons",
        type=_at_least(2),
        default=32,
        help="Number of neurons (minimum 2, default 32)",
    )
    p_daemon.add_argument("--seed", type=_at_least(0), default=42, help="Random seed")
    p_daemon.add_argument("--model", default=None, help="LLM model alias")
    p_daemon.add_argument(
        "--state-file", default=_DEFAULT_STATE_FILE, help="Path to save/restore brain state"
    )
    p_daemon.add_argument(
        "--snn-dir",
        default=_DEFAULT_SNN_DIR,
        help="SNN stimuli output directory (default: none, or below that root)",
    )
    p_daemon.add_argument(
        "--sleep", type=_at_least(0), default=5, help="Seconds between cycles (default: 5)"
    )
    p_daemon.add_argument("--dashboard", action="store_true", help="Show ANSI terminal dashboard")

    # --- status ---
    p_status = sub.add_parser("status", help="Print saved learning state")
    p_status.add_argument(
        "--state-file", default=_DEFAULT_STATE_FILE, help="Path to brain state file"
    )

    args = parser.parse_args(argv)

    # Logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.command == "learn":
        return cmd_learn(args)
    elif args.command == "daemon":
        return cmd_daemon(args)
    elif args.command == "status":
        return cmd_status(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())

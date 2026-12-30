# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — AER priority queue benchmark

"""Benchmark and invariant evidence for the AER priority queue.

The timing fields are local regression evidence. This benchmark records CPU
affinity and host load. Throughput claims require a run on reserved cores.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from benchmarks._benchmark_context import load_average
from benchmarks._hdl_synthesis import measure_yosys, source_hashes, synthesis_context
from sc_neurocore.hdl import AERPriorityEvent, AERPriorityQueueReference
from tools.json_sidecar import write_with_sidecar

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_JSON = REPO_ROOT / "benchmarks" / "results" / "bench_aer_priority_queue.json"


def _make_events(n_events: int) -> list[AERPriorityEvent]:
    return [
        AERPriorityEvent(
            target_id=(index * 17) & 0xFF,
            weight=((index * 31) % 255) - 127,
            timestamp=index & 0xFFFF,
            priority=(index * 5 + (index // 7)) & 0x3,
        )
        for index in range(n_events)
    ]


def _run_reference(events: list[AERPriorityEvent], repeats: int) -> tuple[float, dict[str, int]]:
    timings: list[float] = []
    invariant_totals = {
        "priority_violations": 0,
        "fifo_tie_violations": 0,
        "backpressure_rejections": 0,
        "deadline_traps": 0,
    }

    for _ in range(repeats):
        queue = AERPriorityQueueReference(capacity=64, max_latency_cycles=3)
        t0 = time.perf_counter_ns()
        for cycle, event in enumerate(events):
            out_ready = cycle % 11 != 0
            queue.step(event, out_ready=out_ready)
        while not queue.empty:
            queue.step(None, out_ready=True)
        t1 = time.perf_counter_ns()
        timings.append((t1 - t0) / len(events))

        ordering_queue = AERPriorityQueueReference(capacity=len(events))
        ordering_queue.extend(events)
        emitted = ordering_queue.drain()
        priorities = [event.priority for event in emitted]
        invariant_totals["priority_violations"] += sum(
            1 for left, right in zip(priorities, priorities[1:]) if left > right
        )
        for priority in range(4):
            original = [event.timestamp for event in events if event.priority == priority]
            observed = [event.timestamp for event in emitted if event.priority == priority]
            if observed != original[: len(observed)]:
                invariant_totals["fifo_tie_violations"] += 1
        invariant_totals["backpressure_rejections"] += int(queue.dropped_event)

        trap_queue = AERPriorityQueueReference(capacity=4, max_latency_cycles=3)
        trap_queue.enqueue(AERPriorityEvent(target_id=0, weight=0, timestamp=0, priority=0))
        for _cycle in range(5):
            trap_queue.step(None, out_ready=False)
        invariant_totals["deadline_traps"] += int(trap_queue.critical_deadline_violation)

    return statistics.median(timings), invariant_totals


def main() -> int:
    """Time event processing, synthesise the queue and write the measured report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--events", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()

    if args.events <= 0 or args.repeats <= 0:
        raise SystemExit("--events and --repeats must be positive")

    load_before = load_average()
    events = _make_events(args.events)
    median_ns_per_event, invariants = _run_reference(events, args.repeats)
    yosys_report = measure_yosys(
        "read_verilog -sv hdl/sc_aer_priority_queue.v; synth -top sc_aer_priority_queue; stat",
        count_key="cell_count",
    )
    host_context = synthesis_context(load_before)

    payload = {
        "benchmark": "aer_priority_queue_backpressure_contract",
        "language": "Python+SystemVerilog",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_hashes": source_hashes(
            Path(__file__),
            REPO_ROOT / "src/sc_neurocore/hdl/aer_priority_queue_reference.py",
            REPO_ROOT / "hdl/sc_aer_priority_queue.v",
        ),
        "events": args.events,
        "repeats": args.repeats,
        "median_ns_per_event": median_ns_per_event,
        "priority_violations": invariants["priority_violations"],
        "fifo_tie_violations": invariants["fifo_tie_violations"],
        "backpressure_rejections": invariants["backpressure_rejections"],
        "deadline_traps": invariants["deadline_traps"],
        "yosys": yosys_report,
        "host_context": host_context,
        "hardware_measurement_claimed": False,
        "benchmark_isolation_mode": "non-isolated-shared-host",
    }

    args.json.parent.mkdir(parents=True, exist_ok=True)
    write_with_sidecar(
        args.json,
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        "priority queue synthesis and event ordering",
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

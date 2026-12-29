<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# AER Priority Queue and Backpressure Contract

`sc_aer_priority_queue.v` orders events between sparse AER fanout and
the downstream receiver. It selects the most urgent queued event
first and preserves arrival order within a priority.

## Contract

Lower numeric priority is more urgent:

| Priority value | Meaning |
|----------------|---------|
| `0` | Critical control or safety event |
| `1` | High-priority inference/control event |
| `2` | Normal event |
| `3` | Best-effort event |

The queue guarantees:

- Strict priority: the lowest numeric priority present in the queue is selected.
- FIFO ties: events with the same priority leave in arrival order.
- Explicit input backpressure through `in_ready`.
- Sticky `dropped_event` trap when an upstream event arrives while the queue is full.
- Sticky `critical_deadline_violation` trap when a priority-0 event remains blocked longer than `MAX_LATENCY_CYCLES`.
- Bounded occupancy reported through `occupancy`.

## Router integration

`sc_aer_router.v` now exposes priority and ready/valid ports:

| Port | Direction | Purpose |
|------|-----------|---------|
| `in_event_ready` | output | Upstream admission signal for sparse source events. |
| `in_priority` | input | Priority copied to every fanout packet emitted for the source event. |
| `out_event_ready` | input | Downstream backpressure signal. The word on the output stays unchanged until it is taken. |
| `out_priority` | output | Priority associated with the emitted target packet. |
| `queue_full` | output | Priority queue cannot accept another fanout packet without a drain. |
| `dropped_event` | output | Sticky queue-overflow trap. The fanout walker waits for a free place, so it stays low. |
| `critical_deadline_violation` | output | Sticky priority-0 latency trap, for the head of the queue and for the word on the output. |
| `busy` | output | High while a source event is being served or a packet has not been taken yet. |

With `PRIORITY_ENABLED=0`, the router preserves the legacy serialized fanout
path and treats an unconnected `out_event_ready` as ready for simulation
backward compatibility.  Production top-level designs should still connect
`out_event_ready` explicitly.

With `PRIORITY_ENABLED=1`, each fanout packet enters `sc_aer_priority_queue`.
The fanout walker stalls when the queue deasserts `in_ready`; downstream
consumers throttle through `out_event_ready`.

A packet passes two places on its way out: the queue, then the output
registers. The registers take the next packet from the queue only when they are
empty or when the receiver takes their packet on the same clock edge, so every
packet is handed over exactly once, whatever the pattern of `out_event_ready`.
A packet that has reached the output is no longer overtaken: an urgent packet
that arrives behind a stalled receiver leaves second. The deadline trap counts
each place on its own, so a priority-0 packet can wait up to
`MAX_LATENCY_CYCLES` clocks in the queue and as many again on the output before
the trap latches.

## Verification surfaces

The committed verification path is module-specific:

| Surface | File |
|---------|------|
| Python reference model | `src/sc_neurocore/hdl/aer_priority_queue_reference.py` |
| Behavioural tests and HDL simulation | `tests/test_aer_priority_queue.py` |
| Router output under every stall pattern of eight clocks | `tests/test_aer_router_backpressure.py` |
| Formal harness | `hdl/formal/sc_aer_priority_queue_formal.v` |
| SymbiYosys job | `hdl/formal/sc_aer_priority_queue.sby` |
| Benchmark evidence | `benchmarks/results/local_python_2026-06-04_aer_priority_queue.json` |

The bounded check uses SymbiYosys, Yosys and `cvc5` on a queue with two
slots. Its 16 steps include reset, a priority change, a tie, a full queue
and an attempted write while full. In the prepared model the full and
backpressure checks first run at step 12, the drop check at step 13 and
the check that the drop persists at step 15. Steps start at zero. The
job also checks that a missed priority-0 deadline stays visible.

Run the [assertion checks](../formal/external_results.md#assertion-enable-non-vacuity)
to verify that each condition occurs within the bound. Timing and induction
across other configurations need separate proofs.

The formal job covers the queue alone. The router's output registers are covered
by simulation: three events with three targets each, five sets of priorities and
all 256 patterns in which the receiver can refuse over eight clocks.

## Benchmark boundary

The 2026-06-04 benchmark is not an FPGA timing claim.  It is a regression and
contract artefact that records Python reference timing, SystemVerilog Yosys
elaboration, zero priority-order violations, zero FIFO-tie violations,
backpressure rejections, deadline traps, CPU affinity, cgroup effective CPU set,
host load, governor, and frequency context.  The local run used a temporary
runtime cpuset shield rather than plain `taskset`; boot-time
`isolcpus`/`nohz_full` remains the stronger option for final production
throughput claims.  FPGA claims still require board-level timing and power
reports.

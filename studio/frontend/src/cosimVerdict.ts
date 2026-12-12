// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What a co-simulation result establishes, in words

import type { ModelCosimReport } from "./api/client";

/**
 * Compare the two recorded SHA-256 values for one stimulus schedule.
 *
 * @param reference - Digest from the generated kernel.
 * @param rtl - Digest from the simulated design.
 * @returns Whether both are the same lowercase SHA-256.
 */
function matchingTraces(reference: unknown, rtl: unknown): boolean {
  return typeof reference === "string" && /^[0-9a-f]{64}$/.test(reference) && reference === rtl;
}

/** Fields checked at runtime, including on incomplete reports loaded from JSON. */
interface ParityEvidence {
  schema_version?: unknown;
  status?: unknown;
  bit_exact?: unknown;
  first_mismatch?: unknown;
  reference?: { trace_sha256?: unknown };
  rtl?: { trace_sha256?: unknown };
  stress?: {
    bit_exact?: unknown;
    first_mismatch?: unknown;
    reference_trace_sha256?: unknown;
    rtl_trace_sha256?: unknown;
  } | null;
}

/**
 * Require consistent evidence for each run before showing or using a pass.
 *
 * @param report - Co-simulation evidence supplied to Studio.
 * @returns Whether every reported run establishes agreement.
 */
export function hasCosimParity<T extends ParityEvidence>(report: T | null): report is T & { bit_exact: true } {
  if (report === null) return false;
  const stress = report.stress;
  return report.schema_version === "studio.cosim-parity.v1"
    && report.status === "completed"
    && report.bit_exact === true
    && report.first_mismatch == null
    && matchingTraces(report.reference?.trace_sha256, report.rtl?.trace_sha256)
    && (stress === undefined || (
      stress?.bit_exact === true
      && stress.first_mismatch == null
      && matchingTraces(stress.reference_trace_sha256, stress.rtl_trace_sha256)
    ));
}

/** The verdict line, the run it covers, a mismatch if any, and its caveats. */
export interface CosimVerdict {
  pass: boolean;
  label: string;
  cycles: string;
  mismatch: string | null;
  title: string;
}

/**
 * Say what a co-simulation compared and what its agreement does not show.
 *
 * Agreement means the RTL and the generated bit-true C kernel produced equal
 * traces for the stimuli run. It is neither the model's scientific fidelity
 * nor a proof for other stimuli, and the verdict says so.
 *
 * @param report - The co-simulation report.
 * @returns The verdict to render.
 */
export function cosimVerdict(report: ModelCosimReport): CosimVerdict {
  const stress = report.stress;
  const mismatch = report.first_mismatch
    ? `cycle ${String(report.first_mismatch.cycle)}: ${report.first_mismatch.signals.join(", ")}`
    : stress?.first_mismatch
      ? `stress cycle ${String(stress.first_mismatch.cycle)}: ${stress.first_mismatch.signals.join(", ")}`
      : null;
  const caveats = [
    report.boundary?.statement
      ?? "the RTL against the generated bit-true C kernel for the stimulus run",
    ...(report.boundary?.not_covered ?? []).map((item) => `Not covered: ${item}.`),
    "Not the model's scientific fidelity, and not a proof.",
  ];
  const pass = hasCosimParity(report);
  return {
    pass,
    label: pass ? "RTL = bit-true C kernel"
      : !report.bit_exact ? "RTL ≠ bit-true C kernel" : "Inconsistent co-simulation evidence",
    cycles: stress
      ? `${String(report.sample_count)} requested + ${String(stress.sample_count)} stress cycles`
      : `${String(report.sample_count)} cycles`,
    mismatch,
    title: caveats.join(" "),
  };
}

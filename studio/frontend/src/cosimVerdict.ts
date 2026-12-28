// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — What a co-simulation result establishes, in words

import type { ModelCosimReport } from "./api/client";
import { countText } from "./countText";

/**
 * Compare two recorded SHA-256 values; two that are both missing or malformed do not match.
 *
 * @param first - Digest from one record.
 * @param second - Digest from the other.
 * @returns Whether both are the same lowercase SHA-256.
 */
export function sameSha256(first: unknown, second: unknown): boolean {
  return typeof first === "string" && /^[0-9a-f]{64}$/.test(first) && first === second;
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
    && sameSha256(report.reference?.trace_sha256, report.rtl?.trace_sha256)
    && (stress === undefined || (
      stress?.bit_exact === true
      && stress.first_mismatch == null
      && sameSha256(stress.reference_trace_sha256, stress.rtl_trace_sha256)
    ));
}

/**
 * Say why a co-simulation that has just ended does not vouch for the compiled RTL.
 *
 * Agreement for other RTL says nothing about what would be synthesised now, so
 * the report must name the very source of the compilation.
 *
 * @param report - The report of the run, or `null` when it gave none.
 * @param compiledSha256 - Digest of the RTL last compiled, if there is one.
 * @param error - The error the run left in the workspace, if any.
 * @returns The reason, or `null` when the compiled RTL is confirmed.
 */
export function cosimAttemptFailure(
  report: ModelCosimReport | null, compiledSha256: string | undefined, error: string | null,
): string | null {
  if (!hasCosimParity(report)) return error ?? "RTL co-simulation did not produce bit-exact parity.";
  return sameSha256(report.rtl.source_sha256, compiledSha256)
    ? null : "The co-simulated RTL does not match the current compiled artefact.";
}

/** The verdict line, the run it covers, a mismatch if any, and its caveats. */
export interface CosimVerdict {
  pass: boolean;
  label: string;
  /** How many model steps were compared; a step can take several clock cycles. */
  steps: string;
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
    ? `step ${String(report.first_mismatch.cycle)}: ${report.first_mismatch.signals.join(", ")}`
    : stress?.first_mismatch
      ? `stress step ${String(stress.first_mismatch.cycle)}: ${stress.first_mismatch.signals.join(", ")}`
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
    steps: stress
      ? `${String(report.sample_count)} requested + ${countText(stress.sample_count, "stress step")}`
      : countText(report.sample_count, "step"),
    mismatch,
    title: caveats.join(" "),
  };
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Candidate job identity and result admission

import { parseStudioJobRecord } from "./analysisJobRecordValidation";
import type { CandidateReviewPacket, CandidateRun } from "./api/candidatesApi";
import type { StudioJobRecord } from "./api/types";

/** The two supported scientific operations. */
export type CandidateOperation = "simulate" | "review";

/** Immutable scientific input identity retained by the ledger. */
export interface CandidateJobAdmission {
  candidate_operation: CandidateOperation;
  candidate_name: string;
  candidate_sha256: string;
  request_sha256: string;
  projected_steps: number;
}

/** An admitted owner-scoped record, including a checked scientific result. */
export interface CandidateJob extends Omit<StudioJobRecord, "result"> {
  admission: CandidateJobAdmission;
  experiment_sha256: string;
  result: CandidateRun | CandidateReviewPacket | null;
}

/** A submission receipt bound to its embedded job and status route. */
export interface CandidateJobReceipt {
  job: CandidateJob;
  status_route: string;
}

/**
 * Determine whether an untrusted value is a JSON object.
 *
 * @param value - Untrusted JSON field.
 * @returns Whether the complete value satisfies this field contract.
 */
function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Check a finite scalar.
 *
 * @param value - Untrusted JSON field.
 * @returns Whether the complete value satisfies this field contract.
 */
function finite(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Check a bounded-count representation.
 *
 * @param value - Untrusted JSON field.
 * @returns Whether the complete value satisfies this field contract.
 */
function count(value: unknown): value is number {
  return finite(value) && Number.isSafeInteger(value) && value >= 0;
}

/**
 * Check a lower-case SHA-256 representation.
 *
 * @param value - Untrusted JSON field.
 * @returns Whether the complete value satisfies this field contract.
 */
function digest(value: unknown): value is string {
  return typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
}

/**
 * Compare each sample series with the steps actually finished by the worker.
 *
 * @param trace - State series sampled from step zero at a fixed stride.
 * @param state - Terminal values, absent after numerical divergence.
 * @param completed - Number of steps before the first failure or normal completion.
 * @param stride - Interval between the samples in steps.
 * @returns Whether the series, state names and any shared last point agree.
 */
function traces(
  trace: unknown, state: Record<string, unknown> | null, completed: number, stride: number,
): boolean {
  if (!record(trace)) return false;
  const names = Object.keys(trace);
  if (names.length === 0 || (state !== null && Object.keys(state).length !== names.length)) return false;
  const samples = Math.ceil(completed / stride);
  for (const name of names) {
    const points = trace[name];
    if (!Array.isArray(points) || points.length !== samples || !points.every(finite)) return false;
    if (state !== null && (!finite(state[name])
      || ((completed - 1) % stride === 0 && state[name] !== points.at(-1)))) return false;
  }
  return true;
}

/**
 * Check one simulation against the admitted model and integration length.
 *
 * @param value - Untrusted scientific result.
 * @param name - Model name from the validated admission.
 * @param steps - Number of steps requested, including any interrupted by divergence.
 * @returns Whether the evidence could describe this calculation.
 */
function run(value: Record<string, unknown>, name: string, steps: number): boolean {
  if (value.candidate !== name || value.steps !== steps || steps === 0
    || !record(value.units) || typeof value.units.current !== "string" || typeof value.units.time !== "string"
    || !finite(value.current) || !record(value.profile) || typeof value.profile.method !== "string"
    || !finite(value.profile.dt) || value.profile.dt <= 0 || typeof value.profile.time_unit !== "string"
    || !count(value.spike_count) || !Array.isArray(value.spike_steps) || value.spike_count !== value.spike_steps.length
    || !count(value.sample_every) || value.sample_every === 0) return false;
  const stop = value.diverged_at_step;
  const state = value.final_state;
  if (stop === null) {
    if (value.divergence !== null || !record(state)) return false;
  } else if (!count(stop) || stop >= steps || typeof value.divergence !== "string" || state !== null) return false;
  const completed = stop ?? steps;
  let previous = -1;
  for (const step of value.spike_steps) {
    if (!count(step) || step <= previous || step >= completed) return false;
    previous = step;
  }
  return traces(value.trace, state, completed, value.sample_every);
}

/** An author's bounds and whether this run can supply a value for them. */
interface ProposedMeasurement {
  bounds: unknown;
  available: boolean;
}

/**
 * Check one reported quantity against the bounds proposed by the author.
 *
 * @param check - Observation from the worker.
 * @param proposal - Bounds and availability of the named quantity, absent for unexpected or repeated checks.
 * @param completed - Number of steps that could have produced a spike.
 * @returns Whether the measurement and its stated outcome are consistent.
 */
function comparison(
  check: Record<string, unknown>, proposal: ProposedMeasurement | undefined, completed: number,
): boolean {
  if (proposal === undefined) return false;
  const expected = proposal.bounds;
  if (!record(check.bounds) || !record(expected)
    || Object.keys(check.bounds).some((key) => key !== "min" && key !== "max")
    || Object.keys(expected).some((key) => key !== "min" && key !== "max")) return false;
  const { min, max } = check.bounds;
  if ((min === undefined && max === undefined) || (min !== undefined && !finite(min))
    || (max !== undefined && !finite(max)) || (min !== undefined && max !== undefined && min > max)
    || min !== expected.min || max !== expected.max) return false;
  const value = check.observed;
  if (!proposal.available) return value === null && check.held === false;
  if (!finite(value)) return false;
  if (check.quantity === "spike_count" && (!count(value) || value > completed)) return false;
  return check.held === (value >= (min ?? -Infinity) && value <= (max ?? Infinity));
}

/**
 * Determine a test verdict only when each proposed quantity has one observation.
 *
 * @param checks - Reported comparisons, in any order.
 * @param expected - Spike and state bounds from the author's test.
 * @param steps - Requested integration length.
 * @param stop - Step of divergence, if any.
 * @param state - Variables declared by the candidate, excluding model parameters.
 * @returns The supported outcome, or null for a contradictory report.
 */
function verdict(
  checks: unknown, expected: unknown, steps: number, stop: number | null, state: Record<string, unknown>,
): boolean | null {
  if (!record(expected) || !Array.isArray(checks) || checks.length === 0
    || Object.keys(expected).some((key) => key !== "spike_count" && key !== "final_state")) return null;
  const pending = new Map<string, ProposedMeasurement>();
  if ("spike_count" in expected) pending.set("spike_count", { bounds: expected.spike_count, available: true });
  if ("final_state" in expected) {
    if (!record(expected.final_state) || !Object.keys(expected.final_state).length) return null;
    for (const [name, bounds] of Object.entries(expected.final_state)) {
      pending.set(`final_state.${name}`, { bounds, available: stop === null && Object.hasOwn(state, name) });
    }
  }
  if (pending.size !== checks.length) return null;
  let passed = stop === null;
  for (const check of checks) {
    if (!record(check) || typeof check.quantity !== "string"
      || !comparison(check, pending.get(check.quantity), stop ?? steps)) return null;
    pending.delete(check.quantity);
    if (!check.held) passed = false;
  }
  return passed;
}

/**
 * Bind the review to the same ordered proposals and sum the requested work.
 *
 * @param value - Untrusted review packet from a stored job.
 * @param name - Model name recorded at admission.
 * @param steps - Admitted sum of the proposed test lengths.
 * @returns Whether each reported outcome is consistent with its evidence.
 */
function review(value: Record<string, unknown>, name: string, steps: number): boolean {
  if (value.schema_version !== "sc-neurocore.studio.candidate-review.v1"
    || !digest(value.packet_sha256) || typeof value.reference_tests_passed !== "boolean"
    || !Array.isArray(value.not_established) || !value.not_established.every((item) => typeof item === "string")
    || !record(value.candidate) || value.candidate.name !== name || !Array.isArray(value.candidate.reference_tests)
    || !Array.isArray(value.reference_tests) || value.reference_tests.length !== value.candidate.reference_tests.length) return false;

  const model = value.candidate.model;
  if (!record(model) || !record(model.state) || Object.keys(model.state).length === 0) return false;
  for (const [variable, initial] of Object.entries(model.state)) {
    if (!/^[A-Za-z][A-Za-z0-9_]{0,63}$/.test(variable) || !finite(initial)) return false;
  }

  let total = 0;
  let passed = true;
  for (const [index, test] of value.reference_tests.entries()) {
    const proposal: unknown = value.candidate.reference_tests[index];
    if (!record(test) || !record(proposal) || typeof test.name !== "string" || test.name !== proposal.name
      || !count(test.steps) || test.steps === 0 || test.steps !== proposal.steps
      || !finite(test.current) || test.current !== proposal.current
      || (test.diverged_at_step !== null && (!count(test.diverged_at_step) || test.diverged_at_step >= test.steps))) return false;
    const held = verdict(test.checks, proposal.expect, test.steps, test.diverged_at_step, model.state);
    if (held === null || test.passed !== held) return false;
    total += test.steps;
    passed &&= held;
  }
  // Earlier packets used all([]) and recorded true for an empty review.
  // Keep those packets readable. The panel reports absence from the list itself.
  return total === steps && (total === 0 || value.reference_tests_passed === passed);
}

/**
 * Select the result grammar and compare its identity with the ledger.
 *
 * @param value - Untrusted scientific result.
 * @param admission - Validated input identity of the selected calculation.
 * @returns Whether the named operation could have produced the supplied result.
 */
function scientificResult(value: Record<string, unknown>, admission: CandidateJobAdmission): boolean {
  return value.candidate_sha256 === admission.candidate_sha256 && (admission.candidate_operation === "simulate"
    ? run(value, admission.candidate_name, admission.projected_steps)
    : review(value, admission.candidate_name, admission.projected_steps));
}

/**
 * Validate a ledger response before using its identity or numerical result.
 *
 * @param value - Untrusted HTTP response.
 * @param expectedId - Job requested by the caller, when observing one job.
 * @param summary - History intentionally omits potentially large results.
 * @returns The checked record.
 * @throws {Error} When identity, operation, state or scientific payload is inconsistent.
 */
export function parseCandidateJob(value: unknown, expectedId?: string, summary = false): CandidateJob {
  const base = parseStudioJobRecord(value, { expectedJobId: expectedId, expectedKind: "analysis" });
  if (!base.ok || !record(value) || !/^sj_[0-9a-f]{16}$/.test(base.value.job_id)) {
    throw new Error("Invalid candidate job record.");
  }
  const admission = value.admission;
  if (!record(admission) || (admission.candidate_operation !== "simulate" && admission.candidate_operation !== "review")
    || typeof admission.candidate_name !== "string" || admission.candidate_name.length === 0
    || !digest(admission.candidate_sha256) || !digest(admission.request_sha256)
    || !count(admission.projected_steps) || value.experiment_sha256 !== admission.request_sha256
    || base.value.execution_model !== "process") {
    throw new Error("Invalid candidate job input identity.");
  }
  const identity: CandidateJobAdmission = {
    candidate_operation: admission.candidate_operation,
    candidate_name: admission.candidate_name,
    candidate_sha256: admission.candidate_sha256,
    request_sha256: admission.request_sha256,
    projected_steps: admission.projected_steps,
  };
  const result = base.value.result;
  if (summary && result !== null) throw new Error("Candidate history contains a full result.");
  if (result !== null && (base.value.status !== "completed" || !scientificResult(result, identity))) {
    throw new Error("Invalid candidate job scientific result.");
  }
  if (!summary && base.value.status === "completed" && result === null) {
    throw new Error("Completed candidate job has no result.");
  }
  return {
    ...base.value,
    admission: identity,
    experiment_sha256: admission.request_sha256,
    result: result as CandidateJob["result"],
  };
}

/**
 * Check a submission receipt's operation, hashes and embedded record together.
 *
 * @param value - Untrusted submission response.
 * @param operation - Operation submitted by the caller.
 * @returns A receipt safe to observe without resubmitting the calculation.
 */
export function parseCandidateJobReceipt(value: unknown, operation: CandidateOperation): CandidateJobReceipt {
  if (!record(value) || value.schema_version !== "studio.candidate.job.v1") throw new Error("Invalid candidate job receipt.");
  const job = parseCandidateJob(value.job);
  const identity = job.admission;
  const route = `/api/candidates/jobs/${job.job_id}`;
  if (value.operation !== operation || identity.candidate_operation !== operation || value.job_id !== job.job_id
    || value.candidate_sha256 !== identity.candidate_sha256 || value.request_sha256 !== identity.request_sha256
    || value.projected_steps !== identity.projected_steps || value.status_route !== route) {
    throw new Error("Candidate job receipt does not match its input identity.");
  }
  return { job, status_route: route };
}

/**
 * Validate a bounded history response, retaining the server's newest-first order.
 *
 * @param value - Untrusted history response.
 * @returns Checked records without full result arrays.
 */
export function parseCandidateJobHistory(value: unknown): CandidateJob[] {
  if (!record(value) || value.schema_version !== "studio.candidate.jobs.v1" || !Array.isArray(value.jobs)
    || value.jobs.length > 100) throw new Error("Invalid candidate job history.");
  const jobs = value.jobs.map((job: unknown) => parseCandidateJob(job, undefined, true));
  if (new Set(jobs.map((job) => job.job_id)).size !== jobs.length) throw new Error("Candidate history repeats a job.");
  return jobs;
}

/**
 * Report whether polling can still observe a live transition.
 *
 * @param job - Checked ledger observation.
 * @returns Whether the supervisor can still change the live execution state.
 */
export function candidateJobActive(job: CandidateJob): boolean {
  return ["pending", "running", "cancelling"].includes(job.status);
}

/**
 * Keep successive observations bound to the input admitted for this job.
 *
 * @param expected - Original receipt or stored history identity.
 * @param observed - Complete independently parsed status or cancellation response.
 * @returns The response after comparing every immutable identity field.
 * @throws {Error} When a response would relabel the selected calculation.
 */
export function bindCandidateJobObservation(expected: CandidateJob, observed: CandidateJob): CandidateJob {
  const before = expected.admission;
  const after = observed.admission;
  if (expected.job_id !== observed.job_id || expected.owner !== observed.owner
    || expected.created_at_utc !== observed.created_at_utc || expected.request_id !== observed.request_id
    || before.candidate_operation !== after.candidate_operation || before.candidate_name !== after.candidate_name
    || before.candidate_sha256 !== after.candidate_sha256 || before.request_sha256 !== after.request_sha256
    || before.projected_steps !== after.projected_steps) {
    throw new Error("Candidate job observation changed its admitted input identity.");
  }
  return observed;
}

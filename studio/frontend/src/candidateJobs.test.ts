// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Candidate job responses from the public service and its workers

import { beforeAll, describe, expect, it } from "vitest";
import candidate from "../e2e/fixtures/SlowAdaptationAdEx.candidate.json";
import { jobReaches, startCandidateTestServer } from "./candidateTestServer";
import {
  bindCandidateJobObservation, candidateJobActive, parseCandidateJob, parseCandidateJobHistory,
  parseCandidateJobReceipt, type CandidateJob, type CandidateOperation,
} from "./candidateJobs";

/** Unaltered HTTP records before the Studio readers project them onto public types. */
type Document = Record<string, unknown>;

/** Both observations of one submission, including the original acknowledgement. */
interface Run {
  receipt: Document;
  completed: Document;
}

/** Read an object without assuming that it is a well-formed job. */
function object(value: unknown): Document {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected an object.");
  return value as Document;
}

/** Retain the wire fields so that every negative input starts from the real response. */
async function read(origin: string, route: string, body?: Document): Promise<Document> {
  const response = await fetch(origin + route, {
    method: body ? "POST" : "GET",
    headers: { "Content-Type": "application/json", "Sec-Fetch-Site": "same-origin" },
    body: body ? JSON.stringify(body) : undefined,
  });
  expect(response.status, route).toBe(body ? 202 : 200);
  return object(await response.json());
}

/** Follow the admitted calculation through its supervised process and terminal readback. */
async function finish(origin: string, operation: CandidateOperation, body: Document): Promise<Run> {
  const route = operation === "simulate" ? "/simulate" : "/review-packet";
  const receipt = await read(origin, "/api/candidates" + route, body);
  const accepted = parseCandidateJobReceipt(receipt, operation);
  const id = accepted.job.job_id;
  await jobReaches(async () => parseCandidateJob(await read(origin, accepted.status_route), id), "completed");
  const completed = await read(origin, accepted.status_route);
  const final = parseCandidateJob(completed, id);
  expect(final.status).toBe("completed");
  expect(bindCandidateJobObservation(accepted.job, final)).toBe(final);
  return { receipt, completed };
}

let simulation: Run;
let strided: Run;
let betweenSamples: Run;
let partial: Run;
let empty: Run;
let outOfBounds: Run;
let review: Run;
let divergent: Run;
let failedReview: Run;
let history: Document;

beforeAll(async () => {
  const server = await startCandidateTestServer();
  try {
    const { origin } = server;
    simulation = await finish(origin, "simulate", { candidate, current: 16_000, steps: 2 });
    strided = await finish(origin, "simulate", { candidate, current: 800, steps: 5001 });
    review = await finish(origin, "review", { candidate });
    betweenSamples = await finish(origin, "simulate", { candidate, current: 800, steps: 5002 });
    const overflow = structuredClone(candidate);
    overflow.model.dynamics.w = "(w * w / b_adapt * 1e6 + b_adapt * 1e6) / tau_w";
    partial = await finish(origin, "simulate", { candidate: overflow, current: 0, steps: 200 });
    empty = await finish(origin, "review", { candidate: { ...candidate, reference_tests: [] } });
    // A zero derivative makes the independently known endpoint exactly the initial voltage.
    const rest = structuredClone(candidate);
    rest.model.dynamics.v = "(v - v) / tau";
    outOfBounds = await finish(origin, "review", {
      candidate: {
        ...rest,
        reference_tests: [
          { name: "at rest", current: 0, steps: 4, expect: { final_state: { v: { min: -65, max: -65 } } } },
          { name: "a spike", current: 0, steps: 4, expect: { spike_count: { min: 1 } } },
          { name: "below rest", current: 0, steps: 4, expect: { final_state: { v: { max: -66 } } } },
          { name: "parameter outside state", current: 0, steps: 4, expect: { final_state: { v_rest: { max: -66 } } } },
        ],
      },
    });
    const unstable = structuredClone(candidate);
    unstable.model.dynamics.v = "exp(1000) * v / tau";
    divergent = await finish(origin, "simulate", { candidate: unstable, current: 0, steps: 2 });
    failedReview = await finish(origin, "review", { candidate: unstable });
    history = await read(origin, "/api/candidates/jobs");
  } finally {
    await server.stop();
  }
});

/** Change exactly one existing field, including array elements, without JSON coercion of non-finite numbers. */
function substitute(input: Document, path: string, value: unknown): Document {
  const result = structuredClone(input);
  const keys = path.split(".");
  let parent: unknown = result;
  for (const key of keys.slice(0, -1)) {
    if (parent === null || typeof parent !== "object") throw new Error("Missing input path.");
    parent = Reflect.get(parent, key);
  }
  const key = keys.at(-1);
  if (parent === null || typeof parent !== "object" || !key || !Object.hasOwn(parent, key)) {
    throw new Error("Missing field in the stored calculation.");
  }
  expect(Reflect.get(parent, key)).not.toStrictEqual(value);
  expect(Reflect.set(parent, key, value)).toBe(true);
  return result;
}

/** Check both the reason for refusal and preservation of the supplied record. */
function refuses(input: Document, reason: string): void {
  const before = structuredClone(input);
  expect(() => parseCandidateJob(input)).toThrow(reason);
  expect(input).toStrictEqual(before);
}

const wrongHash = "0".repeat(64);
const invalidRecord = "Invalid candidate job record.";
const invalidInput = "Invalid candidate job input identity.";
const invalidResult = "Invalid candidate job scientific result.";
const noResult = "Completed candidate job has no result.";

describe("candidate job protocol", () => {
  it("admits one spike at the final step of a two-step simulation", () => {
    const run = parseCandidateJob(simulation.completed);
    expect(run.admission).toMatchObject({ candidate_name: candidate.name, projected_steps: 2 });
    expect(run.result).toMatchObject({ candidate: candidate.name, steps: 2, spike_count: 1, spike_steps: [1] });
  });

  it("admits a passing review with a measured voltage", () => {
    const passed = parseCandidateJob(review.completed);
    expect(passed.result).toHaveProperty("reference_tests_passed", true);
    expect(passed.result).toHaveProperty("reference_tests.0.diverged_at_step", null);
    expect(passed.result).toHaveProperty("reference_tests.0.checks.1.observed", expect.any(Number));
  });

  it("admits a failed review with an unavailable measurement after divergence", () => {
    const failed = parseCandidateJob(failedReview.completed);
    expect(failed.result).toHaveProperty("reference_tests_passed", false);
    expect(failed.result).toHaveProperty("reference_tests.0.checks.1.observed", null);
  });

  it("admits a simulation that diverged before its first successful step", () => {
    expect(parseCandidateJob(divergent.completed).result).toMatchObject({ final_state: null, diverged_at_step: 0 });
  });

  it.each([
    ["pending", true], ["running", true], ["cancelling", true],
    ["failed", false], ["cancelled", false], ["timed_out", false], ["interrupted", false], ["unknown", false],
  ] as const)(
    "recognises the polling policy of a result-free %s record", (status, shouldPoll) => {
      const job = parseCandidateJob({ ...object(simulation.receipt.job), status });
      expect(job.status).toBe(status);
      expect(job.result).toBeNull();
      expect(candidateJobActive(job)).toBe(shouldPoll);
    },
  );

  it.each([
    { path: "job_id", condition: "a malformed job number", value: "foreign", reason: invalidRecord },
    { path: "execution_model", condition: "a thread", value: "thread", reason: invalidInput },
    { path: "kind", condition: "a compiler job", value: "compiler", reason: invalidRecord },
    { path: "status", condition: "an unrecognised state", value: "guessed", reason: invalidRecord },
    { path: "admission", condition: "null metadata", value: null, reason: invalidInput },
    { path: "admission.candidate_operation", condition: "an unknown operation", value: "other", reason: invalidInput },
    { path: "admission.candidate_name", condition: "a numeric name", value: 3, reason: invalidInput },
    { path: "admission.candidate_name", condition: "an empty name", value: "", reason: invalidInput },
    { path: "admission.candidate_sha256", condition: "a null digest", value: null, reason: invalidInput },
    { path: "admission.request_sha256", condition: "a malformed digest", value: "bad", reason: invalidInput },
    { path: "admission.projected_steps", condition: "negative work", value: -1, reason: invalidInput },
    { path: "experiment_sha256", condition: "a different input digest", value: wrongHash, reason: invalidInput },
    { path: "result", condition: "a missing result", value: null, reason: noResult },
    { path: "result", condition: "an array in place of a record", value: [], reason: invalidRecord },
    { path: "result.candidate", condition: "a null name", value: null, reason: invalidResult },
    { path: "result.candidate_sha256", condition: "a different candidate digest", value: wrongHash, reason: invalidResult },
    { path: "result.units", condition: "null units", value: null, reason: invalidResult },
    { path: "result.units.current", condition: "a boolean unit", value: false, reason: invalidResult },
    { path: "result.units.time", condition: "a numeric unit", value: 2, reason: invalidResult },
    { path: "result.steps", condition: "zero steps", value: 0, reason: invalidResult },
    { path: "result.steps", condition: "a fractional step", value: 0.5, reason: invalidResult },
    { path: "result.current", condition: "positive infinity", value: Infinity, reason: invalidResult },
    { path: "result.profile", condition: "null metadata", value: null, reason: invalidResult },
    { path: "result.profile.method", condition: "a numeric method", value: 3, reason: invalidResult },
    { path: "result.profile.dt", condition: "a zero time step", value: 0, reason: invalidResult },
    { path: "result.profile.time_unit", condition: "a boolean unit", value: false, reason: invalidResult },
    { path: "result.spike_count", condition: "a negative count", value: -1, reason: invalidResult },
    { path: "result.spike_steps", condition: "a null series", value: null, reason: invalidResult },
    { path: "result.spike_steps", condition: "a negative step", value: [-1], reason: invalidResult },
    { path: "result.spike_count", condition: "more reported spikes than events", value: 2, reason: invalidResult },
    { path: "result.final_state", condition: "an array in place of state", value: [], reason: invalidResult },
    { path: "result.final_state.v", condition: "NaN", value: NaN, reason: invalidResult },
    { path: "result.diverged_at_step", condition: "a negative step", value: -1, reason: invalidResult },
    { path: "result.divergence", condition: "a boolean reason", value: false, reason: invalidResult },
    { path: "result.sample_every", condition: "a zero sampling interval", value: 0, reason: invalidResult },
    { path: "result.trace", condition: "null traces", value: null, reason: invalidResult },
    { path: "result.trace.v", condition: "a scalar trace", value: 1, reason: invalidResult },
    { path: "result.trace.v", condition: "an infinite sample in a short trace", value: [Infinity], reason: invalidResult },
    { path: "result.trace.v.0", condition: "infinity at the original length", value: Infinity, reason: invalidResult },
  ])("refuses simulation $path with $condition", ({ path, value, reason }) => {
    refuses(substitute(simulation.completed, path, value), reason);
  });

  for (const { path, value, condition, reason } of [
    { path: "result", condition: "a missing packet", value: null, reason: noResult },
    { path: "result", condition: "a boolean packet", value: false, reason: invalidRecord },
    { path: "result.schema_version", condition: "an unsupported version", value: "other", reason: invalidResult },
    { path: "result.packet_sha256", condition: "a malformed digest", value: "bad", reason: invalidResult },
    { path: "result.reference_tests_passed", condition: "a numeric verdict", value: 1, reason: invalidResult },
    { path: "result.not_established", condition: "a null list", value: null, reason: invalidResult },
    { path: "result.not_established", condition: "a numeric limitation", value: [3], reason: invalidResult },
    { path: "result.reference_tests", condition: "a null list", value: null, reason: invalidResult },
    { path: "result.reference_tests", condition: "a null test", value: [null], reason: invalidResult },
    { path: "result.reference_tests.0.name", condition: "a numeric name", value: 1, reason: invalidResult },
    { path: "result.reference_tests.0.passed", condition: "a null verdict", value: null, reason: invalidResult },
    { path: "result.reference_tests.0.diverged_at_step", condition: "a text step", value: "unknown", reason: invalidResult },
    { path: "result.reference_tests.0.checks", condition: "a null list", value: null, reason: invalidResult },
    { path: "result.reference_tests.0.checks", condition: "a null check", value: [null], reason: invalidResult },
    { path: "result.reference_tests.0.checks.0.quantity", condition: "a numeric quantity", value: 0, reason: invalidResult },
    { path: "result.reference_tests.0.checks.0.observed", condition: "NaN", value: NaN, reason: invalidResult },
    { path: "result.reference_tests.0.checks.0.held", condition: "a numeric outcome", value: 1, reason: invalidResult },
    { path: "result.reference_tests.0.checks.0.bounds", condition: "no bounds", value: {}, reason: invalidResult },
    { path: "result.reference_tests.0.checks.0.bounds", condition: "a text minimum", value: { min: "0" }, reason: invalidResult },
    { path: "result.reference_tests.0.checks.0.bounds", condition: "a boolean maximum", value: { max: false }, reason: invalidResult },
  ]) {
    it(`refuses review ${path} with ${condition}`, () => {
      refuses(substitute(failedReview.completed, path, value), reason);
    });
  }

  it("accepts a sampled trace whose last point is the last completed step", () => {
    const result = parseCandidateJob(strided.completed).result;
    if (!result || !("trace" in result)) throw new Error("Missing simulation trace.");
    expect(result.sample_every).toBe(2);
    expect(result.trace.v).toHaveLength(2501);
    expect(result.trace.v?.at(-1)).toBe(result.final_state?.v);
    expect(result.spike_count).toBeGreaterThan(1);
  });

  it("admits a terminal state between samples without changing the preceding sample", () => {
    const result = parseCandidateJob(betweenSamples.completed).result;
    if (!result || !("trace" in result)) throw new Error("Missing simulation trace.");
    expect(result.sample_every).toBe(2);
    expect(result.trace.v).toHaveLength(2501);
    expect(result.trace.v?.at(-1)).not.toBe(result.final_state?.v);
    const earlier = parseCandidateJob(strided.completed).result;
    if (!earlier || !("trace" in earlier)) throw new Error("Missing earlier trace.");
    expect(result.trace).toStrictEqual(earlier.trace);
  });

  it("keeps exactly the successful steps before a later divergence", () => {
    const result = parseCandidateJob(partial.completed).result;
    if (!result || !("trace" in result) || result.diverged_at_step === null) throw new Error("Expected a divergence.");
    expect(result.diverged_at_step).toBeGreaterThan(0);
    expect(result.trace.w).toHaveLength(result.diverged_at_step);
    expect(result.final_state).toBeNull();
    refuses(substitute(partial.completed, "result.diverged_at_step", result.diverged_at_step - 1), invalidResult);
  });

  it("admits a review without proposals while reporting no reference success", () => {
    const job = parseCandidateJob(empty.completed);
    expect(job.admission.projected_steps).toBe(0);
    expect(job.result).toMatchObject({ reference_tests_passed: false, reference_tests: [] });
  });

  it("accepts a voltage equal to both inclusive limits without a spike-count proposal", () => {
    const job = parseCandidateJob(outOfBounds.completed);
    const packet = job.result;
    if (!packet || !("reference_tests" in packet)) throw new Error("Missing review.");
    expect(packet.reference_tests[0]).toMatchObject({
      passed: true,
      checks: [{ quantity: "final_state.v", bounds: { min: -65, max: -65 }, observed: -65, held: true }],
    });
  });

  it("reports the same measured voltage outside a tighter maximum without divergence", () => {
    const packet = parseCandidateJob(outOfBounds.completed).result;
    if (!packet || !("reference_tests" in packet)) throw new Error("Missing review.");
    expect(packet.reference_tests[2]).toMatchObject({
      passed: false, diverged_at_step: null,
      checks: [{ quantity: "final_state.v", bounds: { max: -66 }, observed: -65, held: false }],
    });
  });

  it("retains a failed comparison without an observation for a parameter outside the final state", () => {
    const packet = parseCandidateJob(outOfBounds.completed).result;
    if (!packet || !("reference_tests" in packet)) throw new Error("Missing review.");
    expect(packet.reference_tests[3]).toMatchObject({
      name: "parameter outside state", passed: false, diverged_at_step: null,
      checks: [{ quantity: "final_state.v_rest", bounds: { max: -66 }, observed: null, held: false }],
    });
  });

  it("refuses a missing voltage even when the measured voltage failed its bound", () => {
    refuses(substitute(outOfBounds.completed, "result.reference_tests.2.checks.0.observed", null), invalidResult);
  });

  it("refuses a reported state reading for a parameter even when the reading fails its bound", () => {
    refuses(substitute(outOfBounds.completed, "result.reference_tests.3.checks.0.observed", -65), invalidResult);
  });

  it("refuses a fulfilled bound without a state measurement", () => {
    refuses(substitute(outOfBounds.completed, "result.reference_tests.3.checks.0.held", true), invalidResult);
  });

  it("refuses an absent model in a completed reference packet", () => {
    refuses(substitute(review.completed, "result.candidate.model", null), invalidResult);
  });

  it("refuses null state declarations in a completed reference packet", () => {
    refuses(substitute(review.completed, "result.candidate.model.state", null), invalidResult);
  });

  it("refuses a review of a model with no state variables", () => {
    refuses(substitute(review.completed, "result.candidate.model.state", {}), invalidResult);
  });

  it("refuses a missing starting voltage in a completed model review", () => {
    refuses(substitute(review.completed, "result.candidate.model.state.v", null), invalidResult);
  });

  it("refuses a boolean starting voltage even if the measured endpoint passed", () => {
    refuses(substitute(review.completed, "result.candidate.model.state.v", false), invalidResult);
  });

  it("refuses a finite-looking starting voltage that overflows on reading", () => {
    refuses(substitute(review.completed, "result.candidate.model.state.v", JSON.parse("1e400")), invalidResult);
  });

  it("refuses a state name containing a space alongside the reported variable", () => {
    const state = { ...candidate.model.state, "starting voltage": -65 };
    refuses(substitute(review.completed, "result.candidate.model.state", state), invalidResult);
  });

  it("preserves an observed failure to reach the requested spike count", () => {
    const job = parseCandidateJob(outOfBounds.completed);
    expect(job.result).toHaveProperty("reference_tests_passed", false);
    expect(job.result).toHaveProperty("reference_tests.0.passed", true);
    expect(job.result).toHaveProperty("reference_tests.1.diverged_at_step", null);
    expect(job.result).toHaveProperty("reference_tests.1.checks.0.held", false);
    expect(job.result).toHaveProperty("reference_tests.1.checks.0.observed", 0);
  });

  it("refuses two spikes on the same step of the single candidate", () => {
    const result = parseCandidateJob(strided.completed).result;
    if (!result || !("spike_steps" in result)) throw new Error("Missing spike events.");
    refuses(substitute(strided.completed, "result.spike_steps.1", result.spike_steps[0]), invalidResult);
  });

  it.each([
    { path: "result.candidate", condition: "the name of a different model", value: "AnotherAdEx" },
    { path: "result.steps", condition: "an extra integration step", value: 3 },
    { path: "result.spike_steps.0", condition: "an index past the last step", value: 2 },
    { path: "result.final_state", condition: "a missing state variable", value: { v: -68 } },
    { path: "result.trace.v", condition: "a missing sample", value: [-68] },
    { path: "result.trace", condition: "an empty collection", value: {} },
    { path: "result.trace.v.1", condition: "a last sample unlike the final state", value: 10 },
  ])("refuses simulation $path with $condition", ({ path, value }) => {
    refuses(substitute(simulation.completed, path, value), invalidResult);
  });

  it("refuses divergence past the last integration step", () => {
    refuses(substitute(divergent.completed, "result.diverged_at_step", 2), invalidResult);
  });

  for (const { path, condition, value } of [
    { path: "result.reference_tests_passed", condition: "a failed verdict for passing tests", value: false },
    { path: "result.reference_tests.0.passed", condition: "a failed test despite satisfied bounds", value: false },
    { path: "result.reference_tests.0.checks.0.held", condition: "an unmet bound in a passing test", value: false },
    { path: "result.reference_tests.0.checks.0.observed", condition: "a missing passing measurement", value: null },
    { path: "result.candidate.reference_tests.0.expect.final_state", condition: "null state bounds", value: null },
    { path: "result.candidate.reference_tests.0.expect.spike_count", condition: "an unrecognised limit", value: { max: 0, mean: 0 } },
    { path: "result.reference_tests.0.checks.1.bounds", condition: "inverted limits", value: { min: -64, max: -66 } },
    { path: "result.reference_tests.0.checks.1.observed", condition: "a text voltage", value: "-65" },
    { path: "result.reference_tests.0.checks.0.bounds", condition: "an undeclared limit", value: { max: 0, gt: -1 } },
    { path: "result.candidate.name", condition: "a different model name", value: "AnotherAdEx" },
    { path: "result.reference_tests.0.steps", condition: "work beyond the admission", value: 6001 },
    { path: "result.reference_tests.0.checks.0.quantity", condition: "a different measured variable", value: "final_state.w" },
    { path: "result.reference_tests.0.checks.0.bounds", condition: "an undeclared wider limit", value: { max: 1 } },
    { path: "result.reference_tests.1.checks.0.observed", condition: "a fractional spike count", value: 1.5 },
    { path: "result.reference_tests.1.checks.0.observed", condition: "more spikes than steps", value: 5001 },
    { path: "result.candidate.reference_tests.0.expect", condition: "an omitted final state check", value: { spike_count: { max: 0 } } },
  ]) {
    it(`refuses review ${path} with ${condition}`, () => {
      refuses(substitute(review.completed, path, value), invalidResult);
    });
  }

  it("refuses two satisfied checks of the same quantity in place of the final state check", () => {
    const packet = object(review.completed.result);
    if (!Array.isArray(packet.reference_tests)) throw new Error("Missing reference tests.");
    const checks = object(packet.reference_tests[0]).checks;
    if (!Array.isArray(checks)) throw new Error("Missing reference measurements.");
    refuses(substitute(review.completed, "result.reference_tests.0.checks.1", checks[0]), invalidResult);
  });

  it("refuses a state measurement after divergence even when it misses the bound", () => {
    refuses(substitute(failedReview.completed, "result.reference_tests.0.checks.1.observed", 123), invalidResult);
  });

  it("refuses a passing packet for a divergent reference run", () => {
    refuses(substitute(failedReview.completed, "result.reference_tests_passed", true), invalidResult);
  });

  it("refuses a result attached to a failed job", () => {
    refuses(substitute(simulation.completed, "status", "failed"), invalidResult);
  });

  it("refuses a duplicate candidate job in the real history", () => {
    if (!Array.isArray(history.jobs)) throw new Error("No jobs.");
    const jobs: unknown[] = history.jobs;
    const repeated = { ...history, jobs: [...jobs, jobs[0]] };
    const before = structuredClone(repeated);
    expect(() => parseCandidateJobHistory(repeated)).toThrow("Candidate history repeats a job.");
    expect(repeated).toStrictEqual(before);
  });

  it("refuses full simulation results in a history summary", () => {
    const full = { ...history, jobs: [simulation.completed] };
    const before = structuredClone(full);
    expect(() => parseCandidateJobHistory(full)).toThrow("Candidate history contains a full result.");
    expect(full).toStrictEqual(before);
  });

  it("binds the receipt to the admitted operation, fields and status route", () => {
    const value = simulation.receipt;
    const job = parseCandidateJobReceipt(value, "simulate").job;
    expect(job.job_id).toBe(simulation.completed.job_id);
    expect(parseCandidateJobReceipt(value, "simulate").status_route).toBe(`/api/candidates/jobs/${job.job_id}`);
  });

  it.each(["operation", "job_id", "candidate_sha256", "request_sha256", "projected_steps", "status_route"] as const)(
    "refuses a receipt whose %s differs from the admitted simulation", (field) => {
      const value = simulation.receipt;
      const { request_sha256, candidate_sha256 } = parseCandidateJobReceipt(value, "simulate").job.admission;
      const replacements = {
        operation: "review", job_id: review.receipt.job_id, candidate_sha256: request_sha256,
        request_sha256: candidate_sha256, projected_steps: 3, status_route: "/other",
      };
      const changed = substitute(value, field, replacements[field]);
      const before = structuredClone(changed);
      expect(() => parseCandidateJobReceipt(changed, "simulate")).toThrow("Candidate job receipt does not match its input identity.");
      expect(changed).toStrictEqual(before);
    },
  );

  it("refuses a null receipt", () => {
    expect(() => parseCandidateJobReceipt(null, "simulate")).toThrow("Invalid candidate job receipt.");
  });

  it("refuses a receipt with an unknown schema", () => {
    const changed = substitute(simulation.receipt, "schema_version", "other");
    const before = structuredClone(changed);
    expect(() => parseCandidateJobReceipt(changed, "simulate")).toThrow("Invalid candidate job receipt.");
    expect(changed).toStrictEqual(before);
  });

  it("refuses a review acknowledgement wrapped around a simulation", () => {
    const changed = substitute(simulation.receipt, "operation", "review");
    const before = structuredClone(changed);
    expect(() => parseCandidateJobReceipt(changed, "review")).toThrow("Candidate job receipt does not match its input identity.");
    expect(changed).toStrictEqual(before);
  });

  it("refuses a completed job when a different ID was requested", () => {
    const before = structuredClone(simulation.completed);
    expect(() => parseCandidateJob(simulation.completed, "sj_0000000000000000")).toThrow(invalidRecord);
    expect(simulation.completed).toStrictEqual(before);
  });

  it("refuses the candidate digest in place of experiment_sha256", () => {
    const { candidate_sha256 } = parseCandidateJobReceipt(simulation.receipt, "simulate").job.admission;
    refuses(substitute(simulation.completed, "experiment_sha256", candidate_sha256), invalidInput);
  });

  it("refuses the request digest in place of result.candidate_sha256", () => {
    const { request_sha256 } = parseCandidateJobReceipt(simulation.receipt, "simulate").job.admission;
    refuses(substitute(simulation.completed, "result.candidate_sha256", request_sha256), invalidResult);
  });

  it("receives the submitted jobs in reverse order without their result arrays", () => {
    const jobs = parseCandidateJobHistory(history);
    expect(jobs.map((job) => job.job_id)).toStrictEqual(
      [failedReview, divergent, outOfBounds, empty, partial, betweenSamples, review, strided, simulation].map((run) => run.receipt.job_id),
    );
    for (const job of jobs) expect(job.result).toBeNull();
  });

  it.each(["null document", "empty object", "null jobs", "101 records"] as const)(
    "refuses malformed candidate history with %s", (condition) => {
      const malformed = {
        "null document": null,
        "empty object": {},
        "null jobs": { ...history, jobs: null },
        "101 records": { ...history, jobs: Array(101).fill(simulation.completed) },
      }[condition];
      const before = structuredClone(malformed);
      expect(() => parseCandidateJobHistory(malformed)).toThrow("Invalid candidate job history.");
      expect(malformed).toStrictEqual(before);
    },
  );

  it.each([
    { condition: "no final state after completion", final_state: null, diverged_at_step: null, divergence: null },
    { condition: "a final state after divergence", final_state: { v: -65 }, diverged_at_step: 1, divergence: "overflow" },
    { condition: "a missing divergence reason", final_state: null, diverged_at_step: 1, divergence: null },
    { condition: "a negative divergence step", final_state: null, diverged_at_step: -1, divergence: "overflow" },
    { condition: "a divergence reason without a step", final_state: { v: -65 }, diverged_at_step: null, divergence: "overflow" },
  ])("refuses contradictory simulation evidence with $condition", ({ condition, ...fields }) => {
    const result = { ...object(simulation.completed.result), ...fields };
    expect(result, condition).not.toStrictEqual(simulation.completed.result);
    refuses({ ...simulation.completed, result }, invalidResult);
  });
});

/** Establish a valid standalone observation before comparing its immutable identity. */
function refusesRelabelledJob(original: CandidateJob, changed: Document): void {
  const observed = parseCandidateJob(changed);
  const before = structuredClone({ original, observed });
  expect(() => bindCandidateJobObservation(original, observed)).toThrow("changed its admitted input identity");
  expect({ original, observed }).toStrictEqual(before);
}

describe("candidate observation identity", () => {
  it("accepts the observed transition while keeping custody of the same calculation", () => {
    const original = parseCandidateJob(simulation.receipt.job);
    const terminal = parseCandidateJob(simulation.completed);
    expect(candidateJobActive(original)).toBe(true);
    expect(candidateJobActive(terminal)).toBe(false);
    expect(bindCandidateJobObservation(original, terminal)).toBe(terminal);
  });

  it.each([
    { field: "candidate_sha256", substituted: "request_sha256" },
    { field: "request_sha256", substituted: "candidate_sha256" },
  ] as const)("refuses the real $substituted in place of $field at observation", ({ field, substituted }) => {
    const original = parseCandidateJobReceipt(simulation.receipt, "simulate").job;
    const value = original.admission[substituted];
    const changed = substitute(object(simulation.receipt.job), `admission.${field}`, value);
    if (field === "request_sha256") changed.experiment_sha256 = value;
    refusesRelabelledJob(original, changed);
  });

  it.each([
    { path: "job_id", value: "sj_fedcba9876543210" },
    { path: "owner", value: "bob" },
    { path: "created_at_utc", value: "2026-10-29T00:00:00Z" },
    { path: "request_id", value: "other-request" },
    { path: "admission.candidate_operation", value: "review" },
    { path: "admission.candidate_name", value: "ChangedCandidate" },
    { path: "admission.candidate_sha256", value: wrongHash },
    { path: "admission.request_sha256", value: wrongHash },
    { path: "admission.projected_steps", value: 3 },
  ])("rejects an independently readable observation with changed $path", ({ path, value }) => {
    const record = object(simulation.receipt.job);
    const original = parseCandidateJob(record);
    const changed = substitute(record, path, value);
    if (path === "admission.request_sha256") changed.experiment_sha256 = value;
    refusesRelabelledJob(original, changed);
  });
});

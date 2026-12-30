// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Real HTTP graph-contract admission and tamper controls

import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  bindGraphJobObservation, bindGraphJobPreparation, graphJobActive, parseGraphJob, parseGraphJobHistory,
  parseGraphJobReceipt, parseGraphJobValidation,
} from "./graphJobs";

/** Read one untrusted object from the recorded real HTTP/worker contract. */
function object(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error("Fixture is not an object");
  return value as Record<string, unknown>;
}

/** Keep each case independent while retaining the actual producer's payload shape. */
function fixture(): Record<string, unknown> {
  const value: unknown = JSON.parse(readFileSync(new URL("./test-data/graphJobContract.json", import.meta.url), "utf8"));
  return object(value);
}

describe("server-resolved graph validation", () => {
  it("binds a recovered real job to its retained preparation", async () => {
    const sample = fixture();
    const job = await parseGraphJob(sample.completed, "alice");
    const prepared = await parseGraphJobValidation(sample.validation, sample.request);
    expect(bindGraphJobPreparation(job, prepared)).toBe(job);
  });

  it.each(["graph_sha256", "request_sha256", "submission_sha256", "projected_neuron_steps"] as const)(
    "refuses a recovered job prepared with a different %s", async (field) => {
      const sample = fixture();
      const job = await parseGraphJob(sample.completed, "alice");
      const prepared = await parseGraphJobValidation(sample.validation, sample.request);
      const changed = { ...prepared, [field]: field === "projected_neuron_steps" ? prepared.projected_neuron_steps + 1 : "0".repeat(64) };
      expect(changed).not.toStrictEqual(prepared);
      const before = structuredClone({ job, changed });
      expect(() => bindGraphJobPreparation(job, changed)).toThrow("Recovered graph job changed the retained submission.");
      expect({ job, changed }).toStrictEqual(before);
    },
  );

  it("independently verifies the real Python request seal and mode-bound submission digest", async () => {
    const sample = fixture();
    const checked = await parseGraphJobValidation(sample.validation, sample.request);
    expect(checked.projected_neuron_steps).toBe(800);
    expect(checked.n_steps * checked.n_neurons).toBe(checked.projected_neuron_steps);
    const admitted = await parseGraphJobReceipt(sample.admission, "alice", checked);
    expect(admitted.job.admission.graph_sha256).toBe(checked.graph_sha256);
    expect(admitted.job.experiment_sha256).toBe(checked.submission_sha256);
  });

  it.each([
    { path: "schema_version", condition: "an unknown version", value: "unknown" },
    { path: "execution_mode", condition: "a synchronous run", value: "synchronous" },
    { path: "graph_sha256", condition: "a malformed digest", value: "bad" },
    { path: "request_sha256", condition: "null in place of a digest", value: null },
    { path: "request_seal_sha256", condition: "a malformed digest", value: "bad" },
    { path: "submission_sha256", condition: "a malformed digest", value: "bad" },
    { path: "n_steps", condition: "zero steps", value: 0 },
    { path: "n_neurons", condition: "zero neurons", value: 0 },
    { path: "projected_neuron_steps", condition: "negative work", value: -1 },
    { path: "projected_neuron_steps", condition: "a count unequal to steps times neurons", value: 1 },
    { path: "n_steps", condition: "positive infinity", value: Infinity },
    { path: "n_neurons", condition: "a count written as text", value: "4" },
  ])("refuses a preview $path with $condition", async ({ path, value }) => {
    const sample = fixture();
    const expected = await parseGraphJobValidation(sample.validation, sample.request);
    expect(expected.projected_neuron_steps).toBe(800);
    const invalid = { ...object(sample.validation), [path]: value };
    expect(invalid).not.toStrictEqual(sample.validation);
    const before = structuredClone({ invalid, request: sample.request });
    await expect(parseGraphJobValidation(invalid, sample.request)).rejects.toThrow("Invalid asynchronous graph validation.");
    expect({ invalid, request: sample.request }).toStrictEqual(before);
  });

  it.each(["a changed seed", "a different submission digest", "a missing preview"] as const)(
    "refuses validation with %s", async (condition) => {
      const { validation, request } = fixture();
      const checked = condition === "a missing preview" ? null : condition === "a different submission digest"
        ? { ...object(validation), submission_sha256: "0".repeat(64) } : validation;
      const submitted = condition === "a changed seed" ? { ...object(request), seed: 43 } : request;
      expect([checked, submitted]).not.toStrictEqual([validation, request]);
      const before = structuredClone({ checked, submitted });
      const reason = checked === null ? "Invalid asynchronous graph validation." : "Graph validation does not match the submitted request.";
      await expect(parseGraphJobValidation(checked, submitted)).rejects.toThrow(reason);
      expect({ checked, submitted }).toStrictEqual(before);
    },
  );
});

describe("actor-owned graph records", () => {
  it("reads actual pending acknowledgement, completed custody and result-free history", async () => {
    const sample = fixture();
    const completed = await parseGraphJob(sample.completed, "alice");
    expect(completed.result?.result_size_bytes).toBe(9866);
    expect(completed.result?.graph_sha256).toBe(completed.admission.graph_sha256);
    const history = await parseGraphJobHistory(sample.history, "alice");
    expect(history.map((job) => job.job_id)).toEqual([completed.job_id]);
    expect(history[0]?.result).toBeNull();
    const pending = await parseGraphJob(object(sample.admission).job, "alice");
    expect(pending.owner).toBe("alice");
    expect(bindGraphJobObservation(pending, completed)).toBe(completed);
  });

  it.each([
    { path: "job_id", condition: "an invalid identifier", value: "not-a-job" },
    { path: "owner", condition: "another account", value: "bob" },
    { path: "kind", condition: "a compilation task", value: "compiler" },
    { path: "execution_model", condition: "a thread instead of a process", value: "thread" },
    { path: "workspace", condition: "empty text", value: "" },
    { path: "workspace", condition: "null metadata", value: null },
    { path: "experiment_sha256", condition: "a malformed digest", value: "bad" },
  ])("refuses a job record $path with $condition", async ({ path, value }) => {
    const record = object(fixture().completed);
    expect((await parseGraphJob(record, "alice")).status).toBe("completed");
    const invalid = { ...record, [path]: value };
    expect(invalid).not.toStrictEqual(record);
    const before = structuredClone(invalid);
    await expect(parseGraphJob(invalid, "alice")).rejects.toThrow("Invalid graph job record or actor.");
    expect(invalid).toStrictEqual(before);
  });

  it.each(["a null document", "an empty actor", "another selected ID", "an inconsistent digest"] as const)(
    "refuses a graph record with %s", async (condition) => {
      const record = object(fixture().completed);
      const raw = condition === "a null document" ? null : condition === "an inconsistent digest"
        ? { ...record, experiment_sha256: "0".repeat(64) } : record;
      const owner = condition === "an empty actor" ? "" : "alice";
      const selected = condition === "another selected ID" ? "sj_0000000000000000" : undefined;
      const reason = condition === "an inconsistent digest" ? "Graph job submission digest is inconsistent." : "Invalid graph job record or actor.";
      const before = structuredClone(raw);
      await expect(parseGraphJob(raw, owner, selected)).rejects.toThrow(reason);
      expect(raw).toStrictEqual(before);
    },
  );

  it.each([
    { path: "graph_operation", condition: "an unsupported operation", value: "fit" },
    { path: "graph_sha256", condition: "a malformed digest", value: "bad" },
    { path: "request_sha256", condition: "a malformed digest", value: "bad" },
    { path: "projected_neuron_steps", condition: "zero work", value: 0 },
    { path: "projected_neuron_steps", condition: "NaN", value: NaN },
  ])("refuses admission $path with $condition", async ({ path, value }) => {
    const record = object(fixture().completed);
    expect((await parseGraphJob(record, "alice")).status).toBe("completed");
    const invalid = { ...record, admission: { ...object(record.admission), [path]: value } };
    expect(invalid).not.toStrictEqual(record);
    const before = structuredClone(invalid);
    await expect(parseGraphJob(invalid, "alice")).rejects.toThrow("Invalid graph job input identity.");
    expect(invalid).toStrictEqual(before);
  });

  it("does not repair absent admission metadata", async () => {
    const record = object(fixture().completed);
    await expect(parseGraphJob({ ...record, admission: null }, "alice")).rejects.toThrow("Invalid graph job input identity");
  });

  it.each([
    { path: "schema_version", condition: "an unknown version", value: "unknown" },
    { path: "graph_sha256", condition: "a different graph", value: "0".repeat(64) },
    { path: "result_artifact", condition: "a different relative path", value: "../other.json" },
    { path: "result_sha256", condition: "a malformed digest", value: "bad" },
    { path: "result_size_bytes", condition: "zero bytes", value: 0 },
    { path: "n_steps", condition: "zero steps", value: 0 },
    { path: "n_total", condition: "zero neurons", value: 0 },
    { path: "n_spikes", condition: "a negative count", value: -1 },
    { path: "n_steps", condition: "a count inconsistent with projected work", value: 201 },
  ])("refuses a result receipt $path with $condition", async ({ path, value }) => {
    const record = object(fixture().completed);
    expect((await parseGraphJob(record, "alice")).status).toBe("completed");
    const invalid = { ...record, result: { ...object(record.result), [path]: value } };
    expect(invalid).not.toStrictEqual(record);
    const before = structuredClone(invalid);
    await expect(parseGraphJob(invalid, "alice")).rejects.toThrow("Invalid graph result receipt.");
    expect(invalid).toStrictEqual(before);
  });

  it("requires the completed receipt for a detail but omits it in history", async () => {
    const record = { ...object(fixture().completed), result: null };
    const before = structuredClone(record);
    await expect(parseGraphJob(record, "alice")).rejects.toThrow("Graph job state does not permit this result.");
    await expect(parseGraphJob(record, "alice", undefined, true)).resolves.toHaveProperty("result", null);
    expect(record).toStrictEqual(before);
  });

  it("refuses a failed graph job carrying a completed receipt", async () => {
    const record = { ...object(fixture().completed), status: "failed" };
    const before = structuredClone(record);
    await expect(parseGraphJob(record, "alice")).rejects.toThrow("Graph job state does not permit this result.");
    expect(record).toStrictEqual(before);
  });

  it.each(["absent", "duplicate", "sha", "size"])("refuses an artifact declaration that is %s", async (fault) => {
    const record = object(fixture().completed);
    const artifact: unknown = Array.isArray(record.artifacts) ? record.artifacts[0] : null;
    const item = object(artifact);
    const artifacts = fault === "absent" ? [] : fault === "duplicate" ? [item, item]
      : [{ ...item, ...(fault === "sha" ? { sha256: "0".repeat(64) } : { size_bytes: 1 }) }];
    const invalid = { ...record, artifacts };
    expect(invalid).not.toStrictEqual(record);
    const before = structuredClone(invalid);
    await expect(parseGraphJob(invalid, "alice")).rejects.toThrow("Graph result receipt does not match its declared artefact.");
    expect(invalid).toStrictEqual(before);
  });
});

describe("acknowledgement, observation and history custody", () => {
  it.each(["job_id", "status_route", "graph_sha256", "request_sha256", "projected_neuron_steps"])("rejects a changed acknowledgement %s", async (field) => {
    const sample = fixture();
    const expected = await parseGraphJobValidation(sample.validation, sample.request);
    const invalid = { ...object(sample.admission), [field]: "other" };
    expect(invalid).not.toStrictEqual(sample.admission);
    const before = structuredClone({ invalid, expected });
    await expect(parseGraphJobReceipt(invalid, "alice", expected)).rejects.toThrow("Graph acknowledgement changed the prepared input identity.");
    expect({ invalid, expected }).toStrictEqual(before);
  });

  it.each(["a null acknowledgement", "a synchronous mode", "another prepared calculation"] as const)(
    "refuses admission with %s", async (condition) => {
      const sample = fixture();
      const expected = await parseGraphJobValidation(sample.validation, sample.request);
      const invalid = condition === "a null acknowledgement" ? null : condition === "a synchronous mode"
        ? { ...object(sample.admission), execution_mode: "sync" } : sample.admission;
      const prepared = condition === "another prepared calculation" ? { ...expected, submission_sha256: "0".repeat(64) } : expected;
      const before = structuredClone({ invalid, prepared });
      const reason = prepared === expected ? "Invalid graph job acknowledgement." : "Graph acknowledgement changed the prepared input identity.";
      await expect(parseGraphJobReceipt(invalid, "alice", prepared)).rejects.toThrow(reason);
      expect({ invalid, prepared }).toStrictEqual(before);
    },
  );

  it.each([
    { field: "job_id", value: "sj_0000000000000000" }, { field: "owner", value: "bob" },
    { field: "workspace", value: "other" }, { field: "created_at_utc", value: "other" },
    { field: "request_id", value: "other" }, { field: "experiment_sha256", value: "0".repeat(64) },
  ])("refuses a changed $field during graph observation", async ({ field, value }) => {
    const job = await parseGraphJob(fixture().completed, "alice");
    const observed = { ...job, [field]: value };
    expect(observed).not.toStrictEqual(job);
    const before = structuredClone({ job, observed });
    expect(() => bindGraphJobObservation(job, observed)).toThrow("Graph observation changed the selected calculation.");
    expect({ job, observed }).toStrictEqual(before);
  });

  it.each(["graph_sha256", "request_sha256", "projected_neuron_steps"] as const)(
    "refuses a changed admission.%s during graph observation", async (field) => {
      const job = await parseGraphJob(fixture().completed, "alice");
      const changed = field === "projected_neuron_steps" ? 801 : "0".repeat(64);
      const observed = { ...job, admission: { ...job.admission, [field]: changed } };
      expect(observed).not.toStrictEqual(job);
      const before = structuredClone({ job, observed });
      expect(() => bindGraphJobObservation(job, observed)).toThrow("Graph observation changed the selected calculation.");
      expect({ job, observed }).toStrictEqual(before);
    },
  );

  it("identifies pending, running and cancelling jobs as eligible for polling", async () => {
    const sample = fixture();
    const admitted = object(object(sample.admission).job);
    for (const status of ["pending", "running", "cancelling"] as const) {
      const job = await parseGraphJob({ ...admitted, status }, "alice");
      expect(job.status).toBe(status);
      expect(job.result).toBeNull();
      expect(graphJobActive(job)).toBe(true);
    }
    expect(graphJobActive(await parseGraphJob(sample.completed, "alice"))).toBe(false);
  });

  it.each(["null", "an unsupported version", "jobs as text", "101 jobs"] as const)(
    "refuses graph history with %s", async (condition) => {
      const history = object(fixture().history);
      if (!Array.isArray(history.jobs) || history.jobs.length !== 1) throw new Error("Missing history row");
      const jobs: unknown[] = history.jobs;
      const invalid = {
        "null": null,
        "an unsupported version": { ...history, schema_version: "other" },
        "jobs as text": { ...history, jobs: "bad" },
        "101 jobs": { ...history, jobs: Array.from({ length: 101 }, () => jobs[0]) },
      }[condition];
      const before = structuredClone(invalid);
      await expect(parseGraphJobHistory(invalid, "alice")).rejects.toThrow("Invalid graph job history.");
      expect(invalid).toStrictEqual(before);
    },
  );

  it("refuses a history with the same graph job twice", async () => {
    const history = object(fixture().history);
    if (!Array.isArray(history.jobs) || history.jobs.length !== 1) throw new Error("Missing history row");
    const jobs: unknown[] = history.jobs;
    const repeated = { ...history, jobs: jobs.concat(jobs) };
    const before = structuredClone(repeated);
    await expect(parseGraphJobHistory(repeated, "alice")).rejects.toThrow("Graph history repeats a job.");
    expect(repeated).toStrictEqual(before);
  });

  it("refuses a graph history belonging to a different actor", async () => {
    const history = object(fixture().history);
    const before = structuredClone(history);
    await expect(parseGraphJobHistory(history, "bob")).rejects.toThrow("Invalid graph job record or actor.");
    expect(history).toStrictEqual(before);
  });

  it("accepts an empty graph history", async () => {
    const history = object(fixture().history);
    await expect(parseGraphJobHistory({ ...history, jobs: [] }, "alice")).resolves.toEqual([]);
  });

  it("refuses a detail receipt in a result-free graph history", async () => {
    const sample = fixture();
    const history = object(sample.history);
    const details = await parseGraphJob(sample.completed, "alice");
    expect(details.result?.result_size_bytes).toBe(9866);
    const rows = await parseGraphJobHistory(history, "alice");
    expect(rows.map(({ job_id, result }) => ({ job_id, result }))).toStrictEqual([
      { job_id: details.job_id, result: null },
    ]);
    const mixed = { ...history, jobs: [sample.completed] };
    const before = structuredClone(mixed);
    await expect(parseGraphJobHistory(mixed, "alice")).rejects.toThrow("Graph job state does not permit this result.");
    expect(mixed).toStrictEqual(before);
  });
});

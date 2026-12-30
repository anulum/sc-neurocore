// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Full native graph artifact contract and corruption controls

import { readFileSync } from "node:fs";
import { expect, it } from "vitest";
import { GRAPH_RESULT_MAX_BYTES, parseGraphJobResult } from "./graphJobResult";
import { parseGraphJob, type GraphJob } from "./graphJobs";
import { sha256Hex } from "./sha256Hex";

/** Inspect a JSON container while retaining unknown field types. */
function container(value: unknown): Record<string, unknown> {
  if (value === null || typeof value !== "object") throw new Error("Missing corpus container");
  return value as Record<string, unknown>;
}

/** Read fresh copies of the actual Python HTTP/worker artifact and its real receipt. */
async function sample(): Promise<{ text: string; bytes: Uint8Array<ArrayBuffer>; job: GraphJob }> {
  const corpus = container(JSON.parse(readFileSync(new URL("./test-data/graphJobContract.json", import.meta.url), "utf8")));
  if (typeof corpus.artifact_text !== "string") throw new Error("Missing native artifact bytes");
  return { text: corpus.artifact_text, bytes: new TextEncoder().encode(corpus.artifact_text), job: await parseGraphJob(corpus.completed, "alice") };
}

/** Rebind only byte custody so schema tests must reach the scientific contract. */
async function rebound(job: GraphJob, bytes: Uint8Array<ArrayBuffer>): Promise<GraphJob> {
  if (job.result === null) throw new Error("Missing native result receipt");
  return { ...job, result: { ...job.result, result_size_bytes: bytes.length, result_sha256: await sha256Hex(bytes) } };
}

it("reads the complete real artifact without replacing its selected backend or dropping populations", async () => {
  const native = await sample();
  const result = await parseGraphJobResult(native.bytes, native.job);
  expect(result.n_spikes).toBe(4);
  expect(result.populations.map((pop) => [pop.id, pop.n_spikes])).toEqual([["e", 4], ["i", 0], ["disconnected", 0]]);
  expect(result.execution.backend.selected).toBe("python");
  expect(result.topology.projections).toHaveLength(2);
  expect(result.spec.graph_sha256).toBe(native.job.admission.graph_sha256);
});

it.each(["failed status", "missing result"] as const)("refuses the recorded artifact with %s", async (condition) => {
  const native = await sample();
  const job: GraphJob = condition === "failed status" ? { ...native.job, status: "failed" } : { ...native.job, result: null };
  const before = structuredClone(job);
  await expect(parseGraphJobResult(native.bytes, job)).rejects.toThrow("Graph job has no complete result.");
  expect(job).toStrictEqual(before);
  expect(new TextDecoder().decode(native.bytes)).toBe(native.text);
});

it.each(["empty", "one byte over the limit", "one byte short", "different at the same length"] as const)(
  "refuses result bytes that are %s", async (condition) => {
    const { job, text, bytes } = await sample();
    const changed = condition === "empty" ? new Uint8Array()
      : condition === "one byte over the limit" ? new Uint8Array(GRAPH_RESULT_MAX_BYTES + 1)
        : condition === "one byte short" ? bytes.slice(0, -1)
          : new TextEncoder().encode(text.replace('"mean_rate_hz":100.0', '"mean_rate_hz":101.0'));
    if (condition === "different at the same length") {
      expect(changed).toHaveLength(bytes.length);
      const parsed: unknown = JSON.parse(new TextDecoder().decode(changed));
      expect(parsed).toHaveProperty("populations.0.mean_rate_hz", 101);
    }
    const digest = await sha256Hex(changed);
    expect(digest).not.toBe(job.result?.result_sha256);
    const before = structuredClone(job);
    await expect(parseGraphJobResult(changed, job)).rejects.toThrow("Graph result bytes do not match their receipt.");
    if (condition === "empty" || condition === "one byte over the limit") {
      const matching = await rebound(job, changed);
      expect(matching.result?.result_size_bytes).toBe(changed.length);
      expect(matching.result?.result_sha256).toBe(digest);
      await expect(parseGraphJobResult(changed, matching)).rejects.toThrow("Graph result bytes do not match their receipt.");
    }
    expect(await sha256Hex(changed)).toBe(digest);
    expect(job).toStrictEqual(before);
  },
);

it("still accepts the unmodified scientific fields after JSON re-encoding and a new byte receipt", async () => {
  const native = await sample();
  const original = await parseGraphJobResult(native.bytes, native.job);
  const bytes = new TextEncoder().encode(JSON.stringify(JSON.parse(native.text)));
  const job = await rebound(native.job, bytes);
  expect(job.result?.result_sha256).not.toBe(native.job.result?.result_sha256);
  expect(await parseGraphJobResult(bytes, job)).toStrictEqual(original);
});

it.each([
  { path: "success", condition: "an unsuccessful run", value: false },
  { path: "schema_version", condition: "an unknown version", value: "unknown" },
  { path: "n_steps", condition: "zero time steps", value: 0 },
  { path: "n_total", condition: "zero neurons", value: 0 },
  { path: "n_spikes", condition: "a negative count", value: -1 },
  { path: "dt", condition: "a zero time step", value: 0 },
  { path: "duration", condition: "a duration longer than the run", value: 21 },
  { path: "spec", condition: "null metadata", value: null },
  { path: "spec.schema_version", condition: "an unknown version", value: "unknown" },
  { path: "spec.request_schema_version", condition: "an unknown request version", value: "unknown" },
  { path: "spec.execution_mode", condition: "synchronous preparation", value: "synchronous" },
  { path: "spec.seed", condition: "a value one past the unsigned limit", value: 2 ** 32 },
  { path: "spec.dt", condition: "a different time step", value: 1 },
  { path: "spec.n_steps", condition: "an extra step", value: 201 },
  { path: "spec.n_neurons", condition: "an extra neuron", value: 5 },
  { path: "spec.neuron_steps", condition: "an extra neuron step", value: 801 },
  { path: "spec.duration_effective_ms", condition: "a different duration", value: 21 },
  { path: "spec.graph_sha256", condition: "a different graph digest", value: "0".repeat(64) },
  { path: "execution", condition: "an array in place of a record", value: [] },
  { path: "execution.backend", condition: "null metadata", value: null },
  { path: "execution.backend.selected", condition: "an empty backend name", value: "" },
  { path: "execution.backend.rejected", condition: "a null list", value: null },
  { path: "execution.backend.rejected.0", condition: "a null entry", value: null },
  { path: "execution.backend.rejected.0.name", condition: "an empty name", value: "" },
  { path: "execution.backend.rejected.0.reason", condition: "an empty reason", value: "" },
  { path: "execution.loop", condition: "a number instead of text", value: 3 },
  { path: "execution.projection_latency_steps", condition: "negative latency", value: -1 },
  { path: "execution.network_dt_s", condition: "a zero time step", value: 0 },
  { path: "execution.runtime", condition: "null metadata", value: null },
  { path: "execution.runtime.python", condition: "an empty version", value: "" },
  { path: "contract", condition: "an array in place of a record", value: [] },
  { path: "contract.schema_version", condition: "an unknown version", value: "unknown" },
  { path: "contract.kind", condition: "a different metric", value: "other" },
  { path: "contract.domain", condition: "partial results", value: "partial" },
  { path: "contract.definition", condition: "an empty definition", value: "" },
  { path: "contract.units", condition: "null units", value: null },
  { path: "contract.units.weight", condition: "a number instead of text", value: 0 },
  { path: "contract.applicability", condition: "null criteria", value: null },
  { path: "contract.applicability.0", condition: "a numeric criterion", value: 3 },
  { path: "contract.limitations", condition: "a null list", value: null },
  { path: "contract.limitations.0", condition: "a boolean limitation", value: false },
  { path: "contract.domain_detail", condition: "an array in place of a record", value: [] },
  { path: "spike_times", condition: "a null series", value: null },
  { path: "spike_times.0", condition: "time as text", value: "6.9" },
  { path: "spike_times.0", condition: "a negative time", value: -1 },
  { path: "spike_times.0", condition: "time at the exclusive upper bound", value: 20 },
  { path: "spike_times", condition: "an empty series with reported spikes", value: [] },
  { path: "spike_neurons", condition: "an empty series with reported spikes", value: [] },
  { path: "spike_neurons.0", condition: "a fractional index", value: 0.5 },
  { path: "spike_neurons.0", condition: "an index past the last neuron", value: 4 },
  { path: "populations", condition: "a null list", value: null },
  { path: "populations", condition: "an empty list", value: [] },
  { path: "populations.0", condition: "a null entry", value: null },
  { path: "populations.0.id", condition: "an empty identifier", value: "" },
  { path: "populations.0.count", condition: "zero neurons", value: 0 },
  { path: "populations.0.offset", condition: "a negative offset", value: -1 },
  { path: "populations.0.n_spikes", condition: "a negative count", value: -1 },
  { path: "populations.0.neuron_type", condition: "an unknown type", value: "unknown" },
  { path: "populations.0.mean_rate_hz", condition: "a negative rate", value: -1 },
  { path: "populations.0.events", condition: "null events", value: null },
  { path: "populations.0.rate", condition: "null rate metadata", value: null },
  { path: "populations.0.events.step", condition: "a null event series", value: null },
  { path: "populations.0.events.neuron", condition: "a null neuron series", value: null },
  { path: "populations.0.events.step", condition: "an empty series with reported spikes", value: [] },
  { path: "populations.0.events.neuron", condition: "an empty series with reported spikes", value: [] },
  { path: "populations.0.events.step.0", condition: "a step at the exclusive limit", value: 200 },
  { path: "populations.0.events.neuron.0", condition: "an index outside this population", value: 2 },
  { path: "populations.0.rate.bin_steps", condition: "zero steps", value: 0 },
  { path: "populations.0.rate.bin_steps", condition: "a bin longer than the run", value: 201 },
  { path: "populations.0.rate.bin_ms", condition: "zero milliseconds", value: 0 },
  { path: "populations.0.rate.covered_steps", condition: "coverage beyond the run", value: 201 },
  { path: "populations.0.rate.time_ms", condition: "a null time series", value: null },
  { path: "populations.0.rate.rate_hz", condition: "a null rate series", value: null },
  { path: "populations.0.rate.time_ms", condition: "an empty time series with nonempty rates", value: [] },
  { path: "populations.0.rate.covered_steps", condition: "coverage shorter than the reported bins", value: 199 },
  { path: "populations.0.rate.time_ms.0", condition: "a negative timestamp", value: -1 },
  { path: "populations.0.rate.rate_hz.0", condition: "a negative rate", value: -1 },
  { path: "populations.1.id", condition: "a duplicate population identifier", value: "e" },
  { path: "populations.1.count", condition: "an extra neuron", value: 2 },
  { path: "populations.1.n_spikes", condition: "a spike without events", value: 1 },
  { path: "populations.1.offset", condition: "overlap with the first population", value: 0 },
  { path: "topology", condition: "null topology", value: null },
  { path: "topology.n_synapses", condition: "a negative count", value: -1 },
  { path: "topology.connectivity_included", condition: "a text flag", value: "yes" },
  { path: "topology.connectivity_omitted_reason", condition: "a reason despite included edges", value: "unexpected" },
  { path: "topology.projections", condition: "a null list", value: null },
  { path: "graph_summary", condition: "null metadata", value: null },
  { path: "topology.projections.0", condition: "a null projection", value: null },
  { path: "topology.projections.0.id", condition: "an empty identifier", value: "" },
  { path: "topology.projections.0.seed", condition: "a negative seed", value: -1 },
  { path: "topology.projections.0.seed", condition: "a value one past the unsigned limit", value: 2 ** 32 },
  { path: "topology.projections.0.weight", condition: "null weight", value: null },
  { path: "topology.projections.0.delay_steps", condition: "a negative delay", value: -1 },
  { path: "topology.projections.0.delay_mode", condition: "an empty mode", value: "" },
  { path: "topology.projections.0.n_synapses", condition: "a negative count", value: -1 },
  { path: "topology.projections.0.autapses_removed", condition: "a negative count", value: -1 },
  { path: "topology.projections.0.csr_sha256", condition: "a numeric digest", value: 7 },
  { path: "topology.projections.0.csr_sha256", condition: "a malformed digest", value: "bad" },
  { path: "topology.projections.0.rule", condition: "an unknown connectivity rule", value: "unknown" },
  { path: "topology.projections.0.source", condition: "a missing source population", value: "absent" },
  { path: "topology.projections.0.target", condition: "a missing target population", value: "absent" },
  { path: "topology.projections.0.indptr", condition: "a null row pointer list", value: null },
  { path: "topology.projections.0.indices", condition: "a null column list", value: null },
  { path: "topology.projections.0.indptr", condition: "an empty row pointer list", value: [] },
  { path: "topology.projections.0.indptr.0", condition: "a nonzero first row pointer", value: 1 },
  { path: "topology.projections.0.indptr.2", condition: "a last pointer beyond the reported count", value: 2 },
  { path: "topology.projections.0.indices", condition: "empty columns for a nonempty projection", value: [] },
  { path: "topology.projections.0.indptr.1", condition: "decreasing row pointers", value: 2 },
  { path: "topology.projections.0.indices.0", condition: "an out of range target", value: 1 },
  { path: "topology.projections.1.id", condition: "a duplicate projection identifier", value: "ei" },
  { path: "topology.n_synapses", condition: "too many reported synapses", value: 4 },
  { path: "graph_summary.n_populations", condition: "an extra population", value: 4 },
  { path: "graph_summary.n_projections", condition: "an extra projection", value: 3 },
  { path: "graph_summary.n_neurons", condition: "an extra neuron", value: 5 },
  { path: "graph_summary.n_synapses", condition: "an extra synapse", value: 4 },
  { path: "graph_summary.n_excitatory", condition: "an extra excitatory neuron", value: 4 },
  { path: "graph_summary.n_inhibitory", condition: "an extra inhibitory neuron", value: 2 },
])("refuses $path with $condition despite a matching byte receipt", async ({ path, value }) => {
  const native = await sample();
  const artifact: unknown = JSON.parse(native.text);
  const keys = path.split(".");
  let parent = container(artifact);
  for (const key of keys.slice(0, -1)) parent = container(parent[key]);
  const key = keys.at(-1);
  if (key === undefined) throw new Error("Empty contract field path");
  expect(Object.hasOwn(parent, key)).toBe(true);
  expect(parent[key]).not.toStrictEqual(value);
  parent[key] = value;
  const text = JSON.stringify(artifact);
  const bytes = new TextEncoder().encode(text);
  const job = await rebound(native.job, bytes);
  const before = structuredClone(job);
  await expect(parseGraphJobResult(bytes, job)).rejects.toThrow("Graph result does not match its scientific contract.");
  expect(new TextDecoder().decode(bytes)).toBe(text);
  expect(job).toStrictEqual(before);
});

it.each(["n_steps", "n_total", "n_spikes", "graph_sha256"] as const)(
  "rejects a changed receipt %s despite matching artifact bytes", async (field) => {
    const native = await sample();
    const { result } = native.job;
    if (result === null) throw new Error("Missing result");
    const changed = field === "graph_sha256" ? "0".repeat(64) : result[field] + 1;
    const job = { ...native.job, result: { ...result, [field]: changed } };
    expect(changed).not.toBe(result[field]);
    const before = structuredClone(job);
    await expect(parseGraphJobResult(native.bytes, job)).rejects.toThrow("Graph result does not match its scientific contract.");
    expect(new TextDecoder().decode(native.bytes)).toBe(native.text);
    expect(job).toStrictEqual(before);
  },
);

it("accepts the inclusive unsigned 32-bit seed boundary", async () => {
  const native = await sample();
  const boundary = new TextEncoder().encode(native.text.replaceAll('"seed":123', '"seed":4294967295'));
  const decoded = await parseGraphJobResult(boundary, await rebound(native.job, boundary));
  expect(decoded.topology.projections[0]?.seed).toBe(4294967295);
});

it.each(["4294967296", "9007199254740993"])("refuses out-of-range projection seed %s", async (seed) => {
  const native = await sample();
  const text = native.text.replaceAll('"seed":123', `"seed":${seed}`);
  expect(text).not.toBe(native.text);
  const oversized = new TextEncoder().encode(text);
  const job = await rebound(native.job, oversized);
  const before = structuredClone(job);
  await expect(parseGraphJobResult(oversized, job)).rejects.toThrow("Graph result does not match its scientific contract.");
  expect(new TextDecoder().decode(oversized)).toBe(text);
  expect(job).toStrictEqual(before);
});

it.each(["explained", "unexplained", "contradicted by projection indices"] as const)(
  "checks omitted connectivity when the omission is %s", async (condition) => {
    const native = await sample();
    const value = container(JSON.parse(native.text));
    const topology = container(value.topology);
    topology.connectivity_included = false;
    topology.connectivity_omitted_reason = condition === "unexplained" ? null
      : condition === "explained" ? "Connectivity budget; digests only" : "Digests only";
    const projections = topology.projections;
    if (!Array.isArray(projections)) throw new Error("Missing projections");
    for (const item of projections) { delete container(item).indptr; delete container(item).indices; }
    if (condition === "contradicted by projection indices") container(projections[0]).indices = [];
    const text = JSON.stringify(value);
    const bytes = new TextEncoder().encode(text);
    const job = await rebound(native.job, bytes);
    const before = structuredClone(job);
    if (condition === "explained") {
      const result = await parseGraphJobResult(bytes, job);
      expect(result.topology.connectivity_included).toBe(false);
      expect(result.topology.connectivity_omitted_reason).toBe("Connectivity budget; digests only");
    } else {
      await expect(parseGraphJobResult(bytes, job)).rejects.toThrow("Graph result does not match its scientific contract.");
    }
    expect(new TextDecoder().decode(bytes)).toBe(text);
    expect(job).toStrictEqual(before);
  },
);

it("refuses invalid UTF-8 after verifying the byte digest", async () => {
  const { job } = await sample();
  const bytes = new Uint8Array([0xff]);
  await expect(parseGraphJobResult(bytes, await rebound(job, bytes))).rejects.toThrow(TypeError);
  expect(bytes).toStrictEqual(new Uint8Array([0xff]));
});

it("refuses broken JSON after verifying the byte digest", async () => {
  const { job } = await sample();
  const bytes = new TextEncoder().encode("{broken");
  await expect(parseGraphJobResult(bytes, await rebound(job, bytes))).rejects.toThrow(SyntaxError);
  expect(new TextDecoder().decode(bytes)).toBe("{broken");
});

it("refuses non-finite scientific metadata after verifying the byte digest", async () => {
  const native = await sample();
  const text = native.text.replace('"tau":10.0', '"tau":1e400');
  expect(text).not.toBe(native.text);
  const bytes = new TextEncoder().encode(text);
  await expect(parseGraphJobResult(bytes, await rebound(native.job, bytes)))
    .rejects.toThrow("Infinity is not a sealable JSON number.");
  expect(new TextDecoder().decode(bytes)).toBe(text);
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Evidence cart controller tests
import { describe, expect, it } from "vitest";

import type { SimulateResponse } from "./api/client";
import {
  emptyEvidenceCart,
  enqueueEvidenceCartArtefact,
  simulationCartDraft,
  verifyEvidenceCartExportRoundTrip,
  buildEvidenceCartExport,
} from "./evidenceCart";
import {
  decideAnalysisEnqueue,
  decideSimulationEnqueue,
  evidenceCartExportSatisfiesGuided,
  exportEvidenceCartWithVerification,
  queueSkipMessage,
  QUEUE_SKIP_REASONS,
  simulationResultIdentity,
  type QueueSkipReason,
} from "./evidenceCartController";
import { parseStudioJson } from "./studioJson";

/**
 * Build a simulation response, overridden field by field.
 *
 * @param overrides - The fields to change.
 * @returns The response.
 */
function simulateResult(overrides: Partial<SimulateResponse> = {}): SimulateResponse {
  return {
    time: [0, 0.1, 0.2],
    states: { v: [-65, -60, -55] },
    current_trace: [10, 10, 10],
    spikes: [0.2],
    spike_count: 1,
    stats: {
      rate_hz: 5,
      isi_mean_ms: null,
      isi_cv: null,
      isi_histogram: null,
    },
    dt: 0.1,
    n_steps: 3,
    model_name: "LIFNeuron",
    run_metadata: {
      dt: 0.1,
      evidence_classification: "simulation",
      input_sha256: "a".repeat(64),
      n_steps: 3,
      result_sha256: "b".repeat(64),
      sample_count: 3,
      schema_version: "studio.simulation-run.v1",
      source: "model",
      spike_count: 1,
      status: "completed",
      state_variables: ["v"],
    },
    ...overrides,
  };
}

describe("decideSimulationEnqueue", () => {
  it.each([true, false])("round-trips complete simulation evidence, raw included=%s", async (included) => {
    const result = simulateResult({
      spikes: [2], time: [0.1, 0.2, 0.3],
      initial_state: { v: -65, synapses: [0, 1] },
      final_state: { v: -55, synapses: [2, 3] },
      raw: { schema_version: "studio.raw-trace.v1", included,
        element_count: 12, element_budget: included ? 100 : 0, dt: 0.1, n_steps: 3,
        sample_time_ms: "(index + 1) * dt", drive_interval_ms: "[index * dt, (index + 1) * dt)",
        spike_indices: [2], spike_times_ms: [0.3], vector_snapshots_only: [],
        ...(included ? { states: { v: [-65, -60, -55] }, vector_states: { synapses: [[0, 1], [1, 2], [2, 3]] }, drive: [10, 10, 10] }
          : { reason: "raw element budget exceeded" }) },
      display: { schema_version: "studio.display-projection.v1", method: "identity", max_points: 3,
        bucket_count: 0, point_count: 3, sample_index: [0, 1, 2], first_sample_included: true,
        final_sample_included: true, spikes_are_raw_steps: true },
      experiment: { schema_version: "studio.experiment-spec.v2", source: "model", model: { name: "LIFNeuron" },
        numerical: { method: "euler", family: "ode", dt: 0.1, dt_source: "request", substeps: 1, time_unit: "ms" },
        steps: { n_steps: 3, duration_requested_ms: 0.3, duration_effective_ms: 0.3 },
        parameters: { tau: 10 }, initial_state: { v: -65 }, initial_state_source: "model-default",
        protocol: { kind: "constant", current: 10 },
        randomness: { kind: "none", seed: null, seed_source: "none", trial: "replay", effective_trial: "replay", generator: null },
        backend: { selected: "python", rejected: [] }, runtime: { python: "controlled" },
        experiment_sha256: "c".repeat(64), cache: { key: "controlled", cacheable: true } },
    });
    const queued = decideSimulationEnqueue(emptyEvidenceCart(), { runSucceeded: true,
      sourceMode: "model", selectedModelName: "LIFNeuron", result });
    expect(queued.action).toBe("enqueue");
    if (queued.action !== "enqueue") throw new Error("Simulation was not queued");
    const exported = await exportEvidenceCartWithVerification(queued.cart);
    expect(exported.ok).toBe(true);
    if (!exported.ok) throw new Error(exported.error);
    const wire: unknown = JSON.parse(await exported.blob.text());
    expect(wire).toMatchObject({ entries: [{ payload: { ...result, source_mode: "model" } }] });
    expect(exported.bundle.entries[0]?.payload).toEqual({ ...result, source_mode: "model" });
  });
  it("includes states and the identity of the equations, and skips a failed run", () => {
    const success = decideSimulationEnqueue(emptyEvidenceCart(), {
      runSucceeded: true,
      sourceMode: "ode",
      selectedModelName: "stale-model",
      result: simulateResult({ model_name: undefined }),
    });
    if (success.action !== "enqueue") throw new Error("Simulation was not queued");
    const item = success.cart.items[0];
    expect(item?.sourceName).toBe("ode");
    expect(item?.payload).toMatchObject({ states: { v: [-65, -60, -55] }, source_mode: "ode" });

    const cart = emptyEvidenceCart();
    const failed = decideSimulationEnqueue(cart, {
      runSucceeded: false,
      sourceMode: "model",
      selectedModelName: "LIFNeuron",
      result: simulateResult(),
    });
    expect(failed).toEqual({ action: "skip", reason: "simulation_run_failed", cart });
  });

  it("tells a run that the page dropped from one that failed", () => {
    const cart = emptyEvidenceCart();
    const run = { runSucceeded: false, sourceMode: "model", selectedModelName: "LIFNeuron", result: null } as const;
    expect(decideSimulationEnqueue(cart, { ...run, outdated: true })).toEqual({ action: "skip", reason: "simulation_outdated", cart });
    expect(decideSimulationEnqueue(cart, { ...run, outdated: false })).toEqual({ action: "skip", reason: "simulation_run_failed", cart });
  });

  it("queues a run of a model without a name as one of an unknown model", () => {
    const queued = decideSimulationEnqueue(emptyEvidenceCart(), {
      runSucceeded: true, sourceMode: "model", selectedModelName: "  ", result: simulateResult({ model_name: undefined }),
    });
    expect(queued.cart.items).toMatchObject([{ sourceName: "unknown-model", payload: { model_name: "unknown-model" } }]);
  });

  it("refuses a second copy of an entry, also when another one stands between, and takes every other result", () => {
    const run = (digest: string) => {
      const result = simulateResult();
      return { ...result, run_metadata: { ...result.run_metadata, result_sha256: digest.repeat(64) } };
    };
    let cart = emptyEvidenceCart();
    for (const digest of ["b", "c"]) {
      const queued = decideSimulationEnqueue(cart, { runSucceeded: true, sourceMode: "model", selectedModelName: "LIFNeuron", result: run(digest) });
      expect(queued.action).toBe("enqueue");
      ({ cart } = queued);
    }
    for (const digest of ["b", "c"]) {
      expect(decideSimulationEnqueue(cart, { runSucceeded: true, sourceMode: "model", selectedModelName: "LIFNeuron", result: run(digest) }))
        .toEqual({ action: "skip", reason: "simulation_in_cart", cart });
    }
    // An entry of another kind that carries the very same run is not the run's entry.
    const other = enqueueEvidenceCartArtefact(emptyEvidenceCart(), {
      kind: "other", label: "A copy", classification: "simulation", payload: run("b"),
    });
    expect(decideSimulationEnqueue(other.cart, { runSucceeded: true, sourceMode: "model", selectedModelName: "LIFNeuron", result: run("b") }).action)
      .toBe("enqueue");
  });

  it("enqueues same-shape results when result_sha256 differs (no shape-only collision)", () => {
    const shape = {
      time: [0, 0.1, 0.2],
      states: { v: [-65, -60, -55] as number[] },
      current_trace: [10, 10, 10],
      spikes: [0.2],
      spike_count: 1,
      dt: 0.1,
      n_steps: 3,
    };
    const first = simulateResult({
      ...shape,
      run_metadata: {
        dt: 0.1,
        evidence_classification: "simulation",
        input_sha256: "a".repeat(64),
        n_steps: 3,
        result_sha256: "1".repeat(64),
        sample_count: 3,
        schema_version: "studio.simulation-run.v1",
        source: "model",
        spike_count: 1,
        status: "completed",
        state_variables: ["v"],
      },
    });
    const second = simulateResult({
      ...shape,
      // Distinct values, identical counts/lengths/keys/dt.
      states: { v: [-64, -59, -50] },
      spikes: [0.15],
      run_metadata: {
        dt: 0.1,
        evidence_classification: "simulation",
        input_sha256: "c".repeat(64),
        n_steps: 3,
        result_sha256: "2".repeat(64),
        sample_count: 3,
        schema_version: "studio.simulation-run.v1",
        source: "model",
        spike_count: 1,
        status: "completed",
        state_variables: ["v"],
      },
    });
    expect(simulationResultIdentity(first)).not.toBe(simulationResultIdentity(second));
    expect(first.spike_count).toBe(second.spike_count);
    expect(first.n_steps).toBe(second.n_steps);
    expect(first.dt).toBe(second.dt);
    expect(Object.keys(first.states)).toEqual(Object.keys(second.states));

    const afterFirst = decideSimulationEnqueue(emptyEvidenceCart(), {
      runSucceeded: true,
      sourceMode: "model",
      selectedModelName: "LIFNeuron",
      result: first,
    });
    expect(afterFirst.action).toBe("enqueue");
    if (afterFirst.action !== "enqueue") {
      return;
    }
    const afterSecond = decideSimulationEnqueue(afterFirst.cart, {
      runSucceeded: true,
      sourceMode: "model",
      selectedModelName: "LIFNeuron",
      result: second,
    });
    expect(afterSecond.action).toBe("enqueue");
    if (afterSecond.action !== "enqueue") {
      return;
    }
    expect(afterSecond.cart.items).toHaveLength(2);
    expect((afterSecond.cart.items[1]?.payload as { states: { v: number[] } }).states.v)
      .toEqual([-64, -59, -50]);
  });
});

/**
 * An analysis result as far as the cart reads it.
 *
 * @param output - The digit its result digest consists of.
 * @param input - The digit its input digest consists of.
 * @returns The result.
 */
function analysed(output: string, input = "1") {
  return {
    currents: [0, 1], rates: [0, 5],
    analysis_metadata: { input_sha256: input.repeat(64), result_sha256: output.repeat(64) },
  };
}

describe("decideAnalysisEnqueue", () => {
  const finished = { runSucceeded: true, sourceMode: "model", selectedModelName: "AdExNeuron", analysisKind: "fi_curve" } as const;

  it("queues only the exact analysis result under the name of its source", () => {
    const { cart, ...decision } = decideAnalysisEnqueue(emptyEvidenceCart(), { ...finished, analysisResult: analysed("a") });
    expect(decision).toEqual({ action: "enqueue", kind: "analysis" });
    expect(cart.items.map(({ payload, sourceName }) => ({ payload, sourceName }))).toEqual([{
      sourceName: "AdExNeuron",
      payload: { analysis_kind: "fi_curve", result: analysed("a"), source_mode: "model", source_name: "AdExNeuron" },
    }]);
    const equations = decideAnalysisEnqueue(cart, { ...finished, sourceMode: "ode", selectedModelName: "", analysisKind: "heatmap", analysisResult: analysed("b") });
    expect(equations.cart.items[1]).toMatchObject({ sourceName: "ode", payload: { analysis_kind: "heatmap", source_mode: "ode" } });
    const unnamed = decideAnalysisEnqueue(cart, { ...finished, selectedModelName: "  ", analysisResult: analysed("c") });
    expect(unnamed.cart.items[1]?.sourceName).toBe("unknown-model");
  });

  it.each([
    { runSucceeded: false, analysisResult: analysed("a") }, { runSucceeded: true, analysisResult: null }, { runSucceeded: true, analysisResult: undefined },
  ])("skips an analysis that brought nothing: $runSucceeded, $analysisResult", (run) => {
    const cart = emptyEvidenceCart();
    expect(decideAnalysisEnqueue(cart, { ...finished, ...run })).toEqual({ action: "skip", reason: "analysis_run_failed", cart });
  });

  it("refuses a second copy of an entry, also when another one stands between", () => {
    let cart = emptyEvidenceCart();
    for (const digest of ["a", "b"]) {
      const queued = decideAnalysisEnqueue(cart, { ...finished, analysisResult: analysed(digest) });
      expect(queued.action).toBe("enqueue");
      ({ cart } = queued);
    }
    for (const digest of ["a", "b"]) {
      expect(decideAnalysisEnqueue(cart, { ...finished, analysisResult: analysed(digest) })).toEqual({ action: "skip", reason: "analysis_in_cart", cart });
    }
  });

  it("takes the same outcome of another input: two models that never fire have the same curve", () => {
    const { cart } = decideAnalysisEnqueue(emptyEvidenceCart(), { ...finished, analysisResult: analysed("a", "1") });
    expect(decideAnalysisEnqueue(cart, { ...finished, selectedModelName: "LIFNeuron", analysisResult: analysed("a", "2") }).action).toBe("enqueue");
  });

  it("asks the analyses of the cart alone", () => {
    const { cart } = decideSimulationEnqueue(emptyEvidenceCart(), { runSucceeded: true, sourceMode: "model", selectedModelName: "LIFNeuron", result: simulateResult() });
    const other = enqueueEvidenceCartArtefact(cart, {
      kind: "other", label: "A copy", classification: "analysis", payload: { result: analysed("b") },
    });
    expect(decideAnalysisEnqueue(other.cart, { ...finished, analysisResult: analysed("b") }).action).toBe("enqueue");
  });

  it("refuses a result that cannot be identified", () => {
    const cart = emptyEvidenceCart();
    expect(decideAnalysisEnqueue(cart, { ...finished, analysisResult: { currents: [0], rates: [1] } }))
      .toEqual({ action: "skip", reason: "analysis_result_identity_invalid", cart });
  });
});

describe("export freshness and payload round-trip", () => {
  it.each(["payload", "label", "identity"] as const)("rejects same-count cart changes: %s", async (change) => {
    const queued = enqueueEvidenceCartArtefact(emptyEvidenceCart(), simulationCartDraft("m", { values: [1, 2] }));
    if (!queued.ok) throw new Error(queued.error);
    const exported = await exportEvidenceCartWithVerification(queued.cart);
    if (!exported.ok) throw new Error(exported.error);
    const changed = { ...queued.cart, items: queued.cart.items.map((item) => ({ ...item,
      ...(change === "payload" ? { payload: { values: [1, 3] } }
        : change === "label" ? { label: "Changed label" } : { id: "ec_replacement" }),
    })) };
    expect(evidenceCartExportSatisfiesGuided(changed, exported.bundle, 1)).toBe(false);
    expect(evidenceCartExportSatisfiesGuided(queued.cart, exported.bundle, 1)).toBe(true);
  });

  it("snapshots payloads before asynchronous export hashing", async () => {
    const payload = { values: [1, 2] };
    const queued = enqueueEvidenceCartArtefact(emptyEvidenceCart(), simulationCartDraft("m", payload));
    if (!queued.ok) throw new Error(queued.error);
    const pending = exportEvidenceCartWithVerification(queued.cart);
    payload.values[1] = 3;
    const exported = await pending;
    expect(exported.ok).toBe(true);
    if (!exported.ok) throw new Error(exported.error);
    expect(exported.bundle.entries[0]?.payload).toEqual({ values: [1, 2] });
    expect(evidenceCartExportSatisfiesGuided(queued.cart, exported.bundle, 1)).toBe(false);
    // Nor does an export cover an entry that has become unfit for one since.
    payload.values[1] = NaN;
    expect(evidenceCartExportSatisfiesGuided(queued.cart, exported.bundle, 1)).toBe(false);
  });

  it("invalidates guided export satisfaction after new cart items", async () => {
    let cart = emptyEvidenceCart();
    const first = enqueueEvidenceCartArtefact(
      cart,
      simulationCartDraft("m", { a: 1 }),
      { id: "ec_1" },
    );
    expect(first.ok).toBe(true);
    if (!first.ok) {
      return;
    }
    cart = first.cart;
    const exported = await buildEvidenceCartExport(cart, {
      exportedAtUtc: "2026-07-19T12:00:00.000Z",
    });
    expect("error" in exported).toBe(false);
    if ("error" in exported) {
      return;
    }
    expect(
      evidenceCartExportSatisfiesGuided(cart, exported, cart.items.length),
    ).toBe(true);
    const second = enqueueEvidenceCartArtefact(
      cart,
      simulationCartDraft("m", { a: 2 }),
      { id: "ec_2" },
    );
    expect(second.ok).toBe(true);
    if (!second.ok) {
      return;
    }
    expect(
      evidenceCartExportSatisfiesGuided(second.cart, exported, cart.items.length),
    ).toBe(false);
  });

  it("counts an entry as exported that names no source, until it names one", async () => {
    const { sourceName, ...draft } = simulationCartDraft("m", { a: 1 });
    expect(sourceName).toBe("m");
    const queued = enqueueEvidenceCartArtefact(emptyEvidenceCart(), draft);
    if (!queued.ok) throw new Error(queued.error);
    const exported = await exportEvidenceCartWithVerification(queued.cart);
    if (!exported.ok) throw new Error(exported.error);
    expect(exported.bundle.entries[0]?.source_name).toBeNull();
    expect(evidenceCartExportSatisfiesGuided(queued.cart, exported.bundle, 1)).toBe(true);
    const named = { ...queued.cart, items: queued.cart.items.map((item) => ({ ...item, sourceName: "m" })) };
    expect(evidenceCartExportSatisfiesGuided(named, exported.bundle, 1)).toBe(false);
  });

  it("refuses to export an empty cart and does not count it as exported", async () => {
    const cart = emptyEvidenceCart();
    expect(await exportEvidenceCartWithVerification(cart))
      .toEqual({ ok: false, error: "Evidence cart is empty; queue at least one artefact" });
    expect(evidenceCartExportSatisfiesGuided(cart, null, null)).toBe(false);
  });

  it("reads back every bundle it builds, whatever numbers and texts the cart holds", async () => {
    // `exportEvidenceCartWithVerification` holds back a bundle that fails its own check. None that it has built does.
    const payload = { decimals: [0.1, 1e-7, 1.5e300, -0, 5e-324], seed: 9223372036854775807n, text: "ä\u2028\u{1f9e0}\"\\", nothing: null };
    const queued = enqueueEvidenceCartArtefact(emptyEvidenceCart(), simulationCartDraft("m\u{1f9e0}", payload));
    if (!queued.ok) throw new Error(queued.error);
    const exported = await exportEvidenceCartWithVerification(queued.cart);
    if (!exported.ok) throw new Error(exported.error);
    const read = parseStudioJson(await exported.blob.text()) as typeof exported.bundle;
    expect(await verifyEvidenceCartExportRoundTrip(read)).toEqual({ ok: true });
    expect(read.bundle_sha256).toBe(exported.bundle.bundle_sha256);
  });

  it("exports payloads and verifies digest round-trip", async () => {
    const queued = enqueueEvidenceCartArtefact(
      emptyEvidenceCart(),
      simulationCartDraft("LIF", { states: { v: [1, 2] }, spikes: [1] }),
      { id: "ec_sim" },
    );
    expect(queued.ok).toBe(true);
    if (!queued.ok) {
      return;
    }
    const result = await exportEvidenceCartWithVerification(queued.cart, {
      exportedAtUtc: "2026-07-19T12:00:00.000Z",
    });
    expect(result.ok).toBe(true);
    if (!result.ok) {
      return;
    }
    expect(result.bundle.entries[0]?.payload).toEqual({
      states: { v: [1, 2] },
      spikes: [1],
    });
    const verified = await verifyEvidenceCartExportRoundTrip(result.bundle);
    expect(verified).toEqual({ ok: true });
  });
});

/** A snake_case token such as a reason code or a field name, which a reader should never be given. */
const CODE_TOKEN = /\b[a-z0-9]+_[a-z0-9_]+\b/;

describe("why a finished run did not reach the cart", () => {
  it("names a simulation result whose digest cannot be read, rather than calling it unchanged", () => {
    const unreadable = simulateResult();
    const decision = decideSimulationEnqueue(emptyEvidenceCart(), {
      runSucceeded: true,
      sourceMode: "model",
      selectedModelName: "LIFNeuron",
      result: { ...unreadable, run_metadata: { ...unreadable.run_metadata, result_sha256: "not-a-digest" } },
    });
    expect(decision.action === "skip" && decision.reason).toBe("simulation_result_identity_invalid");
  });

  it.each([null, undefined, 12, [], {}])("reads no digest from %j, which is no result", (value) => {
    expect(simulationResultIdentity(value)).toBeNull();
  });

  it.each([
    undefined, null, [], 12, {}, { result_sha256: null }, { result_sha256: "" }, { result_sha256: "not-a-digest" },
    { result_sha256: "a".repeat(63) }, { result_sha256: "g".repeat(64) }, { result_sha256: "A".repeat(64) },
  ])("reads no digest from the metadata %j of a simulation result", (metadata) => {
    expect(simulationResultIdentity({ ...simulateResult(), run_metadata: metadata })).toBeNull();
  });

  it("carries the cart's own refusal of an entry as its detail under one reason", () => {
    const decision = decideSimulationEnqueue(emptyEvidenceCart(), {
      runSucceeded: true,
      sourceMode: "model",
      selectedModelName: "LIFNeuron",
      result: simulateResult({ stats: { rate_hz: Number.NaN, isi_mean_ms: null, isi_cv: null, isi_histogram: null } }),
    });
    expect(decision).toMatchObject({
      action: "skip", reason: "entry_refused", detail: "Evidence cart payload must be JSON-serialisable",
    });
  });

  it("gives every reason a sentence, or silence for a failed run, and never a code", () => {
    const silent = new Set<QueueSkipReason>(["simulation_run_failed", "analysis_run_failed"]);
    expect(QUEUE_SKIP_REASONS).toHaveLength(8);
    for (const reason of QUEUE_SKIP_REASONS) {
      const message = queueSkipMessage({ reason, detail: "Evidence cart label must not be empty" });
      if (silent.has(reason)) {
        expect(message, reason).toBeNull();
        continue;
      }
      expect(message, reason).toMatch(/^[A-Z].*\.$/);
      expect(message, reason).not.toMatch(CODE_TOKEN);
    }
    expect(queueSkipMessage({ reason: "analysis_result_identity_invalid" })).toBe(
      "The analysis finished, but its result carries no readable digest, so it was not added to the "
      + "evidence cart: an entry the cart cannot identify could not be verified.",
    );
    expect(queueSkipMessage({ reason: "simulation_result_identity_invalid" })).toBe(
      "The run finished, but its result carries no readable digest, so it was not added to the "
      + "evidence cart: an entry the cart cannot identify could not be verified.",
    );
    expect(queueSkipMessage({ reason: "simulation_outdated" })).toBe(
      "The settings changed during the run, so its result was not added to the evidence cart. "
      + "Start it again for the settings now on the page.",
    );
    expect(queueSkipMessage({ reason: "analysis_in_cart" })).toBe(
      "The analysis finished. The evidence cart holds its result already, so it was not added again.",
    );
    expect(queueSkipMessage({ reason: "simulation_in_cart" })).toBe(
      "The run finished. The evidence cart holds its result already, so it was not added again.",
    );
    expect(queueSkipMessage({ reason: "entry_refused", detail: "Evidence cart label must not be empty" })).toBe(
      "The result was not added to the evidence cart. Evidence cart label must not be empty.",
    );
    // A refusal that already ends its sentence keeps one full stop; one without words still says what happened.
    expect(queueSkipMessage({ reason: "entry_refused", detail: "Its payload holds a value JSON cannot." })).toBe(
      "The result was not added to the evidence cart. Its payload holds a value JSON cannot.",
    );
    expect(queueSkipMessage({ reason: "entry_refused" })).toBe("The result was not added to the evidence cart.");
  });

  it("carries the cart's refusal of an analysis entry the same way", () => {
    const decision = decideAnalysisEnqueue(emptyEvidenceCart(), {
      runSucceeded: true,
      sourceMode: "model",
      selectedModelName: "AdExNeuron",
      analysisKind: "fi_curve",
      analysisResult: { ...analysed("c"), rates: [Number.NaN, 2] },
    });
    expect(decision).toMatchObject({
      action: "skip", reason: "entry_refused", detail: "Evidence cart payload must be JSON-serialisable",
    });
  });
});

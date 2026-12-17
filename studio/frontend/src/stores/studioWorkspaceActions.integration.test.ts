// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The experiment workspace's templates, libraries and presets against the live service
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { STUDIO_AUTO_SIMULATE_DELAY_MS } from "../studioAutoSimulation";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { parseStudioJson } from "../studioJson";
import { useStudioStore } from "./studio";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, interceptor: settings.interceptor };
const initial = useStudioStore.getState();
const get = useStudioStore.getState;
let server: CandidateTestServer | undefined;
let origin = "";

/** Every request the page starts, as method and path, with the body of each POST; recorded as it leaves. */
const requests: { line: string; body: string | null }[] = [];

beforeAll(async () => {
  server = await startCandidateTestServer();
  origin = server.origin;
  dom.happyDOM.setURL(origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
  settings.interceptor = {
    beforeAsyncRequest: async ({ request }) => {
      const line = `${request.method} ${new URL(request.url).pathname}`;
      requests.push({ line, body: request.method === "POST" ? await request.clone().text() : null });
    },
  };
}, 90_000);

beforeEach(() => { requests.length = 0; dom.happyDOM.setURL(origin); });
afterEach(async () => {
  // An edit near the end of the case may have scheduled its own run; let it start before waiting for the Studio.
  await new Promise((resolve) => { setTimeout(resolve, STUDIO_AUTO_SIMULATE_DELAY_MS); });
  // A simulation queued during the case would otherwise run in the next one.
  await expect.poll(() => get().isSimulating || get().simulationQueued, { timeout: 60_000, interval: 50 }).toBe(false);
  useStudioStore.setState(initial, true);
}, 90_000);

afterAll(async () => {
  settings.requestHeaders = original.headers;
  settings.interceptor = original.interceptor;
  await server?.stop();
});

/**
 * A preset exactly as the service sends it.
 *
 * @param id - The preset.
 * @returns Its fields.
 */
async function servicePreset(id: string): Promise<Record<string, unknown>> {
  const response = await fetch(`/api/presets/${id}`);
  expect(response.ok).toBe(true);
  const body = parseStudioJson(await response.text());
  if (typeof body !== "object" || body === null || Array.isArray(body)) throw new Error(`Preset ${id} is not an object.`);
  return Object.fromEntries(Object.entries(body));
}

/**
 * The page's POST bodies to a route so far.
 *
 * @param path - The route.
 * @returns The parsed bodies.
 */
const posted = (path: string) => requests.filter((request) => request.line === `POST ${path}`).map((request) => parseStudioJson(request.body ?? "null"));

describe("the libraries", () => {
  it("takes the service's templates into the store", async () => {
    await get().loadTemplates();
    const response = await fetch("/api/templates");
    expect(get().templates).toEqual(parseStudioJson(await response.text()));
  }, 60_000);

  it("reports a model library and a preset library that cannot reach a service that is gone", async () => {
    const gone = await startCandidateTestServer();
    await gone.stop();
    dom.happyDOM.setURL(gone.origin);
    const refusal = async (path: string) => {
      try { await fetch(path); } catch (error: unknown) { if (error instanceof Error) return error.message; }
      throw new Error(`A stopped service answered ${path}.`);
    };
    await get().loadModels();
    expect(get().modelsError).toBe(await refusal("/api/models"));
    await get().loadPresets();
    expect(get().presetsError).toBe(await refusal("/api/presets"));
  }, 120_000);
});

describe("loading a preset", () => {
  it("chooses a model preset's model, applies its run settings, then runs the f-I curve it suggests", async () => {
    const preset = await servicePreset("type1_vs_type2");
    expect(preset).toMatchObject({ mode: "model", suggested_view: "fi-curve" });
    expect([typeof preset.current, typeof preset.duration, typeof preset.protocol]).toEqual(["number", "number", "string"]);
    await get().loadPreset("type1_vs_type2");
    expect(get().modelDetail?.name).toBe(preset.model_name);
    expect(get()).toMatchObject({ current: preset.current, duration: preset.duration, protocol: preset.protocol });
    await expect.poll(() => posted("/api/analysis/jobs").length, { timeout: 30_000, interval: 50 }).toBe(1);
    expect(posted("/api/analysis/jobs")[0]).toMatchObject({ analysis: "fi_curve", payload: { model_name: preset.model_name } });
  }, 120_000);

  it("sets an equation preset's equations, then runs the precision comparison it suggests", async () => {
    const preset = await servicePreset("fpga_precision");
    expect(preset).toMatchObject({ mode: "ode", suggested_view: "precision" });
    await get().loadPreset("fpga_precision");
    expect(get().sourceMode).toBe("ode");
    expect(get().equations).toEqual(preset.equations);
    await expect.poll(() => posted("/api/precision").length, { timeout: 30_000, interval: 50 }).toBe(1);
    expect(posted("/api/precision")[0]).toMatchObject({ equations: preset.equations });
    expect(posted("/api/analysis/jobs")).toStrictEqual([]);
  }, 120_000);

  it("sets an equation preset's equations, then opens the view it names and runs it", async () => {
    const preset = await servicePreset("fitzhugh_oscillator");
    expect(preset).toMatchObject({ mode: "ode", suggested_view: "phase" });
    expect(get().activeTab).not.toBe("phase");
    await get().loadPreset("fitzhugh_oscillator");
    expect(get().sourceMode).toBe("ode");
    expect(get().equations).toEqual(preset.equations);
    expect(get().activeTab).toBe("phase");
    await expect.poll(() => posted("/api/simulate").length, { timeout: 30_000, interval: 50 }).toBeGreaterThanOrEqual(1);
    expect(posted("/api/simulate").at(-1)).toMatchObject({ equations: preset.equations });
    expect(posted("/api/precision")).toStrictEqual([]);
  }, 120_000);
});

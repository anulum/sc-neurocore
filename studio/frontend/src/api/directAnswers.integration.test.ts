// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Requests answered at once, where the page itself submits a job
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { afterAll, beforeAll, expect, it } from "vitest";

import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { replayFit, runFit, type FitRequestBody } from "./fitsApi";
import { fetchModels, fetchModelScan } from "./modelsApi";
import { fetchCellTypes } from "./trainingApi";

const dom = window as unknown as Window;
const settings = dom.happyDOM.settings.fetch;
const original = { headers: settings.requestHeaders, url: dom.location.href };
let server: CandidateTestServer | undefined;

beforeAll(async () => {
  server = await startCandidateTestServer();
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{ url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/, headers: { "sec-fetch-site": "same-origin" } }];
});

afterAll(async () => {
  settings.requestHeaders = original.headers;
  dom.happyDOM.setURL(original.url);
  await server?.stop();
});

it("fits a model to recordings and runs the exported fit again to the same digest", async () => {
  const resting = (name: string, steps: number) => (
    { name, current: Array<number>(steps).fill(0), observed: Array<number>(steps).fill(-70) }
  );
  const problem: FitRequestBody = {
    catalogue_model: "AdExNeuron", observable: "v", fixed: {},
    domains: [{ name: "v_rest", low: -80, high: -50, scale: "linear" }],
    train: [resting("rest", 20)], holdout: [resting("rest again", 10)], seed: 2, generations: 3, population: 5,
  };
  const fit = await runFit(problem);
  expect(fit.fitted.v_rest).toBeGreaterThanOrEqual(-80);
  expect(fit.fitted.v_rest).toBeLessThanOrEqual(-50);
  expect(fit.holdout.map(({ recording }) => recording)).toEqual(["rest again"]);
  expect(await replayFit(fit)).toMatchObject({
    reproduced: true, exported_sha256: fit.result_sha256, replayed_sha256: fit.result_sha256,
  });
  await expect(runFit({ ...problem, holdout: [] })).rejects.toThrow("at least one training and one hold-out recording");
});

it("lists the cells that a trained network can have, and whether this service can train them", async () => {
  const cells = await fetchCellTypes();
  expect(cells.map(({ name }) => name)).toContain("LIFCell");
  for (const { available } of cells) expect(typeof available).toBe("boolean");
});

it("scans the behaviour of the catalogue under the names the catalogue lists", async () => {
  const scan = await fetchModelScan();
  expect(scan.schema_version).toBe("studio.model-scan.v1");
  const listed = new Set((await fetchModels()).map(({ name }) => name));
  expect(scan.models.length).toBeGreaterThan(0);
  expect(scan.models.filter(({ name }) => !listed.has(name))).toEqual([]);
});

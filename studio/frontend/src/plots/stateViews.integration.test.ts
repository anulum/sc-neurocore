// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The picture of a characterisation from the running Studio service
// @vitest-environment node

import { afterAll, beforeAll, expect, it } from "vitest";

import type { CharacterizeResponse, ModelDetail } from "../api/types";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { plotFrame } from "./plotFrame";
import { plotCanvas } from "./plotTestSupport";
import { drawCharacterizeView } from "./stateViews";

let studio: CandidateTestServer | undefined;
beforeAll(async () => { studio = await startCandidateTestServer(); }, 90_000);
afterAll(async () => { await studio?.stop(); }, 10_000);

/**
 * Ask the service.
 *
 * @param path - What to ask.
 * @param body - What to send, or nothing to read.
 * @returns The answer.
 */
async function ask(path: string, body?: object): Promise<unknown> {
  if (studio === undefined) throw new Error("Studio did not start.");
  const response = await fetch(`${studio.origin}/api/${path}`, body === undefined ? {} : {
    method: "POST", headers: { "content-type": "application/json", "sec-fetch-site": "none" }, body: JSON.stringify(body),
  });
  const answer: unknown = await response.json();
  expect(response.status, JSON.stringify(answer)).toBe(200);
  return answer;
}

it("names the parameters of a real model that change its rate the most", async () => {
  const name = "WangBuzsakiNeuron";
  const model = await ask(`models/${name}`) as ModelDetail;
  const result = await ask("characterize", {
    model_name: name, params: Object.fromEntries(model.params.map((param) => [param.name, param.default])),
    duration: 200, dt: model.dt, current: 10,
  }) as CharacterizeResponse;
  const tried = result.sensitivity ?? [];
  expect(tried.length).toBeGreaterThan(5);

  const canvas = plotCanvas(900, 600);
  drawCharacterizeView(canvas.ctx, plotFrame(900, 600), result);
  const written = canvas.drawn().texts.map(({ text }) => text);
  const from = written.indexOf("Parameter sensitivity") + 1;

  // The service ranks the five largest changes too, apart from the list of all it tried.
  const largest = result.top_sensitivities.map(({ param }) => param);
  expect(written.slice(from, from + 5).map((line) => line.split(":")[0])).toEqual(largest);
  expect(written[from + 5]).toBe(`the first 5 of ${String(tried.length)} tried; all are in the data table`);
  // The model declares others first.
  expect(tried.slice(0, 5).map(({ param }) => param)).not.toEqual(largest);
}, 90_000);

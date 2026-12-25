// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Physical timestep from the catalogue to the balanced network
// @vitest-environment happy-dom

import { Window } from "happy-dom";
import { afterAll, beforeAll, expect, it } from "vitest";
import { fetchModelDetail } from "../src/api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../src/candidateTestServer";
import { modelDetailLoadedState } from "../src/modelSelectionStoreState";
import { useStudioStore } from "../src/stores/studio";
import { studioInitialData } from "../src/stores/studioInitialState";

let server: CandidateTestServer | undefined;
beforeAll(async () => {
  server = await startCandidateTestServer();
  const dom = window as unknown as Window;
  dom.happyDOM.setURL(server.origin);
  dom.happyDOM.settings.fetch.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/,
    headers: { "sec-fetch-site": "same-origin" },
  }];
}, 90_000);
afterAll(async () => { await server?.stop(); });

it("converts an adjustable second clock before running the millisecond network", async () => {
  const detail = await fetchModelDetail("JansenRitUnit");
  expect(detail.clock?.unit).toBe("s");
  useStudioStore.setState({
    ...studioInitialData, ...modelDetailLoadedState(detail), selectedModelName: detail.name,
    duration: 10, dt: 0.0002,
  });
  await useStudioStore.getState().runNetwork();
  const { error, networkResult, dt } = useStudioStore.getState();
  expect(error).toBeNull();
  expect(dt).toBe(0.0002);
  expect(networkResult?.dt).toBe(0.2);
  expect(networkResult?.rate_time).toEqual(Array.from({ length: 50 }, (_, i) => i * 0.2));
}, 60_000);

it("keeps custom millisecond steps after leaving a seconds-based model", async () => {
  const detail = await fetchModelDetail("JansenRitUnit");
  useStudioStore.setState({
    ...studioInitialData, ...modelDetailLoadedState(detail), sourceMode: "ode",
    duration: 10, dt: 0.25,
  });
  await useStudioStore.getState().runNetwork();
  const { error, networkResult } = useStudioStore.getState();
  expect(error).toBeNull();
  expect(networkResult?.dt).toBe(0.25);
  expect(networkResult?.rate_time).toEqual(Array.from({ length: 40 }, (_, i) => i * 0.25));
}, 60_000);

it("loses no step when the seconds of the model become milliseconds", async () => {
  const detail = await fetchModelDetail("AstrocyteModel");
  useStudioStore.setState({
    ...studioInitialData, ...modelDetailLoadedState(detail), selectedModelName: detail.name,
    duration: 82, dt: 0.0041,
  });
  await useStudioStore.getState().runNetwork();
  const { error, networkResult } = useStudioStore.getState();
  expect(error).toBeNull();
  // 0.0041 * 1000 is a little more than 4.1, and 82 ms would then hold nineteen steps.
  expect(networkResult?.dt).toBe(4.1);
  expect(networkResult?.rate_time).toHaveLength(20);
}, 60_000);

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The pictures of unstable runs that come close to the largest finite number
// @vitest-environment node

import { afterAll, beforeAll, expect, it } from "vitest";

import type { SimulateResponse } from "../api/types";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { plotFrame } from "./plotFrame";
import { plotCanvas, type Drawing } from "./plotTestSupport";
import { drawPhasePortraitView } from "./stateViews";
import { drawTraceView } from "./traceView";

const FRAME = plotFrame(400, 300);
const BLUE = "#4fc3f7";

let studio: CandidateTestServer | undefined;
beforeAll(async () => { studio = await startCandidateTestServer(); });
afterAll(async () => { await studio?.stop(); });

/**
 * Run equations as long as their values are finite.
 *
 * The service refuses a run that goes on after that, and says at which step its values ended.
 *
 * @param equations - The equations.
 * @param init - Where their variables begin.
 * @returns The run.
 */
async function longestRun(equations: string[], init: Record<string, number>): Promise<SimulateResponse> {
  if (studio === undefined) throw new Error("Studio did not start.");
  const ask = (duration: number) => fetch(`${String(studio?.origin)}/api/simulate`, {
    method: "POST", headers: { "content-type": "application/json", "sec-fetch-site": "none" },
    body: JSON.stringify({ equations, init, dt: 1, duration, current: 0 }),
  });
  const refused = await ask(2000);
  expect(refused.status).toBe(422);
  const { detail } = await refused.json() as { detail: { step: number } };
  const answer = await ask(detail.step);
  expect(answer.status).toBe(200);
  return await answer.json() as SimulateResponse;
}

/** The numbers of the vertical axes, from the bottom upwards. */
const verticalNumbers = ({ texts }: Drawing): string[] =>
  texts.filter(({ text, at: [x], upwards }) => !upwards && x < FRAME.left - 4 && /^-?[0-9.e+]+$/.test(text)).map(({ text }) => text);

it("draws and numbers a run that grows up to the largest number", async () => {
  const result = await longestRun(["dv/dt = v"], { v: 1.95 });
  const [last] = result.states.v?.slice(-1) ?? [];
  expect(last).toBeGreaterThan(1.7e308);

  const { ctx, drawn } = plotCanvas(FRAME.width, FRAME.height);
  drawTraceView(ctx, FRAME, result, { crosshair: null, importedTrace: null, zoom: { xMax: NaN, xMin: NaN } });
  const drawing = drawn();

  expect(verticalNumbers(drawing).slice(0, 4)).toEqual(["0", "5e+307", "1e+308", "1.5e+308"]);
  const [line] = drawing.lines.filter(({ colour }) => colour === BLUE);
  // The panel of the state is 198 high and begins at 22; its axis ends at the largest number.
  const below = 0.06 * Number(last);
  expect(line?.parts.flat().at(-1)?.[1]).toBeCloseTo(22 + 198 * (1 - (Number(last) / 2 + below / 2) / (Number.MAX_VALUE / 2 + below / 2)), 2);
});

it("draws the orbit of a run that spirals outwards to both ends of all numbers", async () => {
  const result = await longestRun(["dv/dt = -0.5*v - w", "dw/dt = v - 0.5*w"], { v: 1e300, w: 0 });
  const { v = [], w = [] } = result.states;
  // Farther apart than the largest number.
  for (const state of [v, w]) expect(Math.max(...state) - Math.min(...state)).toBe(Infinity);

  const { ctx, drawn } = plotCanvas(FRAME.width, FRAME.height);
  drawPhasePortraitView(ctx, FRAME, result, null);
  const drawing = drawn();

  expect(verticalNumbers(drawing)).toEqual(["-1e+308", "0", "1e+308"]);
  const orbit = drawing.lines.filter(({ colour }) => colour === BLUE);
  const place = (step: number): number[] => [
    FRAME.left + FRAME.plotWidth * (0.5 + Number(v.at(step)) / Number.MAX_VALUE / 2),
    FRAME.top + (FRAME.height - FRAME.top - FRAME.bottom) * (0.5 - Number(w.at(step)) / Number.MAX_VALUE / 2),
  ];
  const [from, to] = orbit.at(-1)?.parts.flat() ?? [];
  for (const [point, step] of [[from, -2], [to, -1]] as const) {
    place(step).forEach((value, axis) => { expect(point?.[axis]).toBeCloseTo(value, 2); });
  }
});

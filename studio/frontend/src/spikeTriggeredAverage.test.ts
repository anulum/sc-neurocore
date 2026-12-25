// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio tests of the average around spikes

import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { averageAroundSpikes, averagedSpikesText, noAverageText, windowText } from "./spikeTriggeredAverage";

/** Numbers as they are, or those of an even row: `first + step * i`. */
type CommonNumbers = number[] | { first: number; step: number; count: number };

/** One run of the table that the Python function is tested with too. */
interface CommonCase {
  name: string;
  dt: number;
  samples: CommonNumbers;
  spikes: number[];
  steps: number;
  used: number;
  left_out: number;
  average?: CommonNumbers;
}

const table = JSON.parse(readFileSync(
  join(import.meta.dirname, "../../../tests/fixtures/studio_sta_cases.json"), "utf8")) as CommonCase[];

/**
 * Write out the numbers of a row.
 *
 * @param given - The numbers, or their rule.
 * @returns The numbers.
 */
function numbers(given: CommonNumbers): number[] {
  return Array.isArray(given) ? given : Array.from({ length: given.count }, (_, i) => given.first + given.step * i);
}

describe("the average around spikes is the one of the Python function", () => {
  it.each(table.map((row) => [row.name, row] as const))("%s", (_, row) => {
    const found = averageAroundSpikes(numbers(row.samples), row.spikes, row.dt);
    expect(found).toMatchObject({ n_spikes: row.used, left_out: row.left_out });
    expect(found.half_window_ms).toBeCloseTo(row.steps * row.dt, 9);
    const wanted = numbers(row.average ?? []);
    expect(found.average).toHaveLength(wanted.length);
    expect(found.time_ms).toHaveLength(wanted.length);
    found.average.forEach((value, i) => { expect(Math.abs(value / (wanted[i] ?? NaN) - 1) < 1e-9 || value === wanted[i]).toBe(true); });
    found.time_ms.forEach((time, i) => { expect(time).toBeCloseTo((i - row.steps) * row.dt, 9); });
  });

  it("gives one run the same average at two lengths of its step", () => {
    const [fine, coarse] = [0.01, 0.05].map((dt) => {
      const count = Math.round(100 / dt), at = (ms: number) => Math.round(ms / dt);
      return averageAroundSpikes(Array.from({ length: count }, (_, i) => Math.sin(i * dt)), [at(20), at(50), at(95)], dt);
    });
    expect([fine?.half_window_ms, coarse?.half_window_ms]).toEqual([10, 10]);
    expect([fine?.n_spikes, coarse?.n_spikes, fine?.left_out, coarse?.left_out]).toEqual([2, 2, 1, 1]);
    coarse?.average.forEach((value, i) => { expect(value).toBeCloseTo(fine?.average[5 * i] ?? NaN, 9); });
  });

  it("counts no spike whose step is no whole number", () => {
    expect(averageAroundSpikes([1, 2, 3, 4, 5, 6, 7, 8], [2, 4.5, 6], 5)).toMatchObject({ n_spikes: 2, left_out: 1 });
  });
});

describe("the words about an average", () => {
  it("names the spikes and the window that were used, and the usual ones where they differ", () => {
    expect(averagedSpikesText({ n_spikes: 7, left_out: 0 })).toBe("7 spikes");
    expect(averagedSpikesText({ n_spikes: 3, left_out: 2 })).toBe("3 of 5 spikes");
    expect(windowText(10)).toBe("±10 ms");
    // 33 steps of 0.3 ms are 9.899999999999999 ms in the arithmetic of the machine.
    expect(windowText(33 * 0.3)).toBe("±9.9 ms instead of ±10 ms");
  });

  it("says why there is none", () => {
    expect(noAverageText(averageAroundSpikes([0, 1, 0], [1], 5)))
      .toBe("The run is too short for a spike-triggered average: it needs four steps at least.");
    expect(noAverageText(averageAroundSpikes([0, 0, 1, 0, 0, 0, 0, 1], [2, 7], 2)))
      .toBe("A spike-triggered average needs 2 spikes whose window of ±4 ms instead of ±10 ms lies inside the run. " +
        "Spikes of this run with such a window: 1 of 2.");
  });
});

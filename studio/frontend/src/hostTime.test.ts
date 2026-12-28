// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the time limits that follow the host

import { availableParallelism } from "node:os";
import { describe, expect, it } from "vitest";

import { CEILING_MS, hostTime, serviceJobSeconds, thisHost } from "./hostTime";

describe("a time limit", () => {
  it.each([1, 2, 4, 24, 96])("is the reference on a host with a free processor, of %i", (processors) => {
    for (const load of [0, processors / 2, processors]) expect(hostTime(30_000, { processors, load })).toBe(30_000);
  });

  it.each([[12, 60, 150_000], [4, 6, 45_000], [3, 10, 100_000]])("on %i processors with a load of %i is %i ms", (processors, load, limit) => {
    expect(hostTime(30_000, { processors, load })).toBe(limit);
  });

  it("never goes beyond four hours", () => {
    expect(CEILING_MS).toBe(14_400_000);
    expect(hostTime(30_000, { processors: 1, load: 1000 })).toBe(CEILING_MS);
    expect(hostTime(CEILING_MS, { processors: 1, load: 0 })).toBe(CEILING_MS);
  });

  it.each([0, -1, Number.NaN, Number.POSITIVE_INFINITY, CEILING_MS + 1])("refuses to start from %d", (reference) => {
    expect(() => hostTime(reference)).toThrow(RangeError);
  });

  it("reads this host when none is named", () => {
    const host = thisHost();
    expect(host.processors).toBe(availableParallelism());
    expect(host.load).toBeGreaterThanOrEqual(0);
    expect(hostTime(30_000)).toBeGreaterThanOrEqual(30_000);
  });

  it("gives a job of the service from one to four hours, in seconds", () => {
    expect(serviceJobSeconds()).toBeGreaterThanOrEqual(3_600);
    expect(serviceJobSeconds() % 1).toBe(0);
    expect(serviceJobSeconds()).toBeLessThanOrEqual(CEILING_MS / 1_000);
  });
});

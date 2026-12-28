// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the lines of projections that share their populations

import { getBezierPath, Position } from "@xyflow/react";
import { describe, expect, it } from "vitest";

import { projectionCurve, projectionLanes, type ProjectionCurve } from "./projectionLines";

/** Two populations as the toolbar places them: the second to the right of the first and below it. */
const FORTH = { sourceX: 240, sourceY: 132, targetX: 300, targetY: 332 };
const BACK = { sourceX: 440, sourceY: 332, targetX: 100, targetY: 132 };

/** The point halfway along a cubic curve, worked out from its path. */
function middleOf({ path }: ProjectionCurve): { x: number; y: number } {
  const [x0, y0, x1, y1, x2, y2, x3, y3] = (path.match(/-?[\d.]+/g) ?? []).map(Number);
  const half = (a = Number.NaN, b = Number.NaN, c = Number.NaN, d = Number.NaN) => (a + 3 * b + 3 * c + d) / 8;
  return { x: half(x0, x1, x2, x3), y: half(y0, y1, y2, y3) };
}

describe("projectionLanes", () => {
  it("leaves a projection that is alone between its populations as it is", () => {
    expect(projectionLanes([
      { id: "ab", source: "a", target: "b" },
      { id: "bc", source: "b", target: "c" },
      { id: "ca", source: "c", target: "a" },
    ])).toEqual(new Map());
  });

  it("puts the two directions on either side of the straight way", () => {
    const lanes = projectionLanes([
      { id: "ab", source: "a", target: "b" },
      { id: "bc", source: "b", target: "c" },
      { id: "ba", source: "b", target: "a" },
    ]);
    expect(lanes).toEqual(new Map([["ab", { loop: false, shift: -14 }], ["ba", { loop: false, shift: 14 }]]));
  });

  it("spaces any number of projections evenly, whatever their directions", () => {
    const lanes = projectionLanes([
      { id: "first", source: "a", target: "b" },
      { id: "second", source: "a", target: "b" },
      { id: "third", source: "b", target: "a" },
    ]);
    expect([...lanes.values()].map(({ shift }) => shift)).toEqual([-28, 0, 28]);
  });

  it("stacks projections of a population to itself above it, apart from its other ones", () => {
    const lanes = projectionLanes([
      { id: "aa", source: "a", target: "a" },
      { id: "ab", source: "a", target: "b" },
      { id: "again", source: "a", target: "a" },
    ]);
    expect(lanes).toEqual(new Map([["aa", { loop: true, shift: -14 }], ["again", { loop: true, shift: -42 }]]));
  });
});

describe("projectionCurve", () => {
  it.each([["to the right", FORTH], ["to the left", BACK]])("is the canvas's own line without a shift: %s", (_way, ends) => {
    const [path, labelX, labelY] = getBezierPath({ ...ends, sourcePosition: Position.Right, targetPosition: Position.Left });
    const curve = projectionCurve(ends, 0);
    expect(curve.path).toBe(path);
    expect(curve.labelX).toBeCloseTo(labelX, 9);
    expect(curve.labelY).toBeCloseTo(labelY, 9);
  });

  it("sets two labels apart that had one place, each on the middle of its own line", () => {
    const own = [FORTH, BACK].map((ends) => projectionCurve(ends, 0));
    expect(own.map(({ labelX, labelY }) => [labelX, labelY])).toEqual([[270, 232], [270, 232]]);

    const forth = projectionCurve(FORTH, -14), back = projectionCurve(BACK, 14);
    expect([forth.labelX, forth.labelY, back.labelX, back.labelY]).toEqual([270, 218, 270, 246]);
    for (const curve of [forth, back]) {
      expect(middleOf(curve).x).toBeCloseTo(curve.labelX, 9);
      expect(middleOf(curve).y).toBeCloseTo(curve.labelY, 9);
    }
  });

  it("begins and ends where it did", () => {
    expect(projectionCurve(FORTH, -14).path).toMatch(/^M240,132 C.* 300,332$/);
    expect(projectionCurve(BACK, 14).path).toMatch(/^M440,332 C.* 100,132$/);
  });
});

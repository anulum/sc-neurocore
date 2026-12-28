// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for where the lines and the labels of projections are drawn

import { getBezierPath, Position } from "@xyflow/react";
import { describe, expect, it } from "vitest";

import {
  projectionCurve, projectionLabelPlaces, projectionLanes, type CanvasBox, type ProjectionCurve,
} from "./projectionLines";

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
  it("gives a projection that is alone between its populations the straight way", () => {
    const straight = { loop: false, shift: 0 };
    expect(projectionLanes([
      { id: "ab", source: "a", target: "b" },
      { id: "bc", source: "b", target: "c" },
      { id: "ca", source: "c", target: "a" },
    ])).toEqual(new Map([["ab", straight], ["bc", straight], ["ca", straight]]));
  });

  it("puts the two directions on either side of the straight way", () => {
    const lanes = projectionLanes([
      { id: "ab", source: "a", target: "b" },
      { id: "bc", source: "b", target: "c" },
      { id: "ba", source: "b", target: "a" },
    ]);
    expect(lanes).toEqual(new Map([
      ["ab", { loop: false, shift: -14 }], ["bc", { loop: false, shift: 0 }], ["ba", { loop: false, shift: 14 }],
    ]));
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
    expect(lanes).toEqual(new Map([
      ["aa", { loop: true, shift: -14 }], ["ab", { loop: false, shift: 0 }], ["again", { loop: true, shift: -42 }],
    ]));
  });
});

describe("projectionCurve", () => {
  it.each([["to the right", FORTH], ["to the left", BACK]])("is the canvas's own line without a shift: %s", (_way, ends) => {
    const [path, labelX, labelY] = getBezierPath({ ...ends, sourcePosition: Position.Right, targetPosition: Position.Left });
    const curve = projectionCurve(ends, 0);
    expect(curve.path).toBe(path);
    expect(curve.at(0.5).x).toBeCloseTo(labelX, 9);
    expect(curve.at(0.5).y).toBeCloseTo(labelY, 9);
  });

  it("sets two lines apart that had one middle, by their shifts", () => {
    for (const ends of [FORTH, BACK]) {
      expect(projectionCurve(ends, 0).at(0.5)).toEqual({ x: 270, y: 232 });
      for (const shift of [-14, 14]) {
        const curve = projectionCurve(ends, shift), { x, y } = curve.at(0.5);
        expect([x, y]).toEqual([270, 232 + shift]);
        expect(middleOf(curve).x).toBeCloseTo(x, 9);
        expect(middleOf(curve).y).toBeCloseTo(y, 9);
      }
    }
  });

  it("begins and ends where it did", () => {
    const forth = projectionCurve(FORTH, -14), back = projectionCurve(BACK, 14);
    expect(forth.path).toMatch(/^M240,132 C.* 300,332$/);
    expect([forth.at(0), forth.at(1)]).toEqual([{ x: 240, y: 132 }, { x: 300, y: 332 }]);
    expect(back.path).toMatch(/^M440,332 C.* 100,132$/);
    expect([back.at(0), back.at(1)]).toEqual([{ x: 440, y: 332 }, { x: 100, y: 132 }]);
  });
});

/** A population of the usual size. */
const at = (x: number, y: number): CanvasBox => ({ x, y, width: 140, height: 64 });

/**
 * Place the labels of a network whose projections all say the same.
 *
 * @param populations - Its populations by name.
 * @param pairs - Its projections, each written as the names of its two populations.
 * @returns What each label covers, 74 by 23 pixels, by its projection.
 */
function labelBoxes(populations: Record<string, CanvasBox>, pairs: readonly string[]): Map<string, CanvasBox> {
  const projections = pairs.map((id) => ({ id, source: id.charAt(0), target: id.charAt(1) }));
  const lanes = projectionLanes(projections);
  const labelled = projections.flatMap((ends) => {
    const lane = lanes.get(ends.id);
    return lane === undefined ? [] : [{ ...ends, lane, text: "w=0.5 p=0.1" }];
  });
  const places = projectionLabelPlaces(labelled, new Map(Object.entries(populations)));
  return new Map([...places].map(([id, { x, y }]) => [id, { x: x - 37, y: y - 11.5, width: 74, height: 23 }]));
}

/** The populations by name, each with the points on its sides where projections begin and end, which reach out of it. */
const withPoints = (populations: Record<string, CanvasBox>): [string, CanvasBox][] =>
  Object.entries(populations).map(([name, box]) => [name, { ...box, x: box.x - 4, width: box.width + 8 }]);

/** Every two of the boxes that cover a place together, by their names. */
function covered(boxes: ReadonlyMap<string, CanvasBox>): string[] {
  const all = [...boxes];
  return all.flatMap(([name, a], i) => all.slice(i + 1).filter(([, b]) =>
    a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height,
  ).map(([other]) => `${name} and ${other}`));
}

describe("projectionLabelPlaces", () => {
  it("writes a label in the middle of its line when nothing is there", () => {
    expect(labelBoxes({ a: at(0, 0), b: at(400, 200) }, ["ab"]))
      .toEqual(new Map([["ab", { x: 233, y: 120.5, width: 74, height: 23 }]]));
  });

  it("moves the label of the later projection along its line when two lines cross", () => {
    const populations = { a: at(0, 0), b: at(400, 200), c: at(0, 200), d: at(400, 0) };
    const alone = labelBoxes(populations, ["ab"]), both = labelBoxes(populations, ["ab", "cd"]);
    expect(covered(both)).toEqual([]);
    expect(both.get("ab")).toEqual(alone.get("ab"));
    expect(both.get("cd")).not.toEqual(alone.get("ab"));
  });

  it("keeps a label out from behind a population that stands on its line", () => {
    const populations = { a: at(0, 0), b: at(220, 0), c: at(440, 0) };
    expect(covered(new Map([...withPoints(populations), ...labelBoxes(populations, ["ac"])]))).toEqual([]);
  });

  it("leaves the line when no part of it is free, to whichever side is", () => {
    // Below the line stands a second population, so the free place is above it.
    const populations = { a: at(0, 0), b: at(150, 0), c: at(300, 0), d: at(150, 66) };
    const label = labelBoxes(populations, ["ac"]);
    expect(covered(new Map([...withPoints(populations), ...label]))).toEqual([]);
    expect(label.get("ac")?.y).toBeLessThan(0);
  });

  it("finds a place of its own for every label, wherever the populations stand", () => {
    const pairs = ["ab", "ba", "aa", "bc", "ca", "cd", "da", "bd", "db", "dd"];
    for (let layout = 0; layout < 200; layout += 1) {
      // Populations 160 px apart at least, in an order that differs from one layout to the next.
      const place = (i: number) => at(((layout * 7 + i * 5) % 11) * 160, ((layout * 3 + i * i) % 7) * 80);
      const populations = { a: place(0), b: place(1), c: place(2), d: place(3) };
      const labels = labelBoxes(populations, pairs);
      expect([...labels.keys()]).toEqual(pairs);
      expect(covered(new Map([...withPoints(populations), ...labels]))).toEqual([]);
    }
  });

  it("gives no place to a projection whose population is not on the canvas", () => {
    expect(labelBoxes({ a: at(0, 0), b: at(400, 200) }, ["ac", "ca", "ab"]).size).toBe(1);
  });
});

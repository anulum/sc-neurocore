// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Where the lines and the labels of projections are drawn

/**
 * Where the lines of the projections run on the canvas, and where their labels stand.
 *
 * Projections between the same two populations, in either direction, have the
 * same middle, and a projection of a population to itself has its middle behind
 * that population. Each of these gets a lane of its own. Lines of different
 * populations can still meet where their labels would be, such as those that
 * cross, or run behind a third population. A label therefore takes the nearest
 * place to the middle of its line that is free.
 */

import type { ProjectionEdge } from "./api/client";

/** From the middle of one lane to that of the next, more than the height of a label. */
const LANE_GAP = 28;
/** What a label is given at the canvas's own scale, in pixels: a little more than its text of 11 px takes. */
const LABEL_HEIGHT = 24, LABEL_MARGINS = 4, LABEL_CHARACTER = 7;
/** How far from the sides of a population a label stays, so that it leaves the points free where projections begin and end. */
const LABEL_CLEARANCE = 8;
/** How far along its line a label may stand: in the middle, and else as near to it as it can. */
const LABEL_STOPS = [0.5, 0.44, 0.56, 0.38, 0.62, 0.32, 0.68, 0.26, 0.74, 0.2, 0.8];

/** The lane of one projection. */
export interface ProjectionLane {
  /** How far below the straight way its middle is, in canvas pixels; above it when negative. */
  shift: number;
  /** Whether it leads back to its own population, whose upper edge the shift then counts from. */
  loop: boolean;
}

/** Where a line begins and ends, in canvas pixels. */
export interface ProjectionEnds {
  sourceX: number;
  sourceY: number;
  targetX: number;
  targetY: number;
}

/** A point on the canvas, in canvas pixels. */
export interface CanvasPoint {
  x: number;
  y: number;
}

/** What something on the canvas covers, from its upper left corner, in canvas pixels. */
export interface CanvasBox extends CanvasPoint {
  width: number;
  height: number;
}

/** A line on the canvas. */
export interface ProjectionCurve {
  /** The line, as an SVG path. */
  path: string;
  /** The point that is the given part of the way along it, from 0 to 1. */
  at: (part: number) => CanvasPoint;
}

/** A projection with its lane and what its label says. */
export interface LabelledProjection {
  id: string;
  source: string;
  target: string;
  lane: ProjectionLane;
  text: string;
}

/**
 * Give every projection a lane, so that none shares its place with another of the same populations.
 *
 * @param projections - The projections of the network, in its own order.
 * @returns The lanes by projection, from top to bottom in the order given. A projection that is alone between its two
 *   populations has the straight way.
 */
export function projectionLanes(
  projections: readonly Pick<ProjectionEdge, "id" | "source" | "target">[],
): Map<string, ProjectionLane> {
  const bundles = new Map<string, { loop: boolean; ids: string[] }>();
  for (const { id, source, target } of projections) {
    const ends = JSON.stringify([source, target].sort());
    const bundle = bundles.get(ends) ?? { loop: source === target, ids: [] };
    bundle.ids.push(id);
    bundles.set(ends, bundle);
  }
  const lanes = new Map<string, ProjectionLane>();
  for (const { loop, ids } of bundles.values()) {
    ids.forEach((id, i) => {
      lanes.set(id, { loop, shift: LANE_GAP * (loop ? -(i + 0.5) : i - (ids.length - 1) / 2) });
    });
  }
  return lanes;
}

/**
 * Draw a line from the right side of one population to the left side of another, through a middle that is moved.
 *
 * Without a shift it is the line the canvas draws by itself.
 *
 * @param ends - Where it begins and ends.
 * @param shift - How far down its middle is moved.
 * @returns The line and its points.
 */
export function projectionCurve(ends: ProjectionEnds, shift: number): ProjectionCurve {
  const { sourceX, sourceY, targetX, targetY } = ends;
  const across = targetX - sourceX;
  // The canvas's own rule for how far a line leaves a population before it turns.
  const reach = across >= 0 ? across / 2 : 6.25 * Math.sqrt(-across);
  // The middle of the curve goes three quarters of the way that both control points go.
  const bend = shift / 0.75;
  return {
    path: `M${sourceX},${sourceY} C${sourceX + reach},${sourceY + bend} `
      + `${targetX - reach},${targetY + bend} ${targetX},${targetY}`,
    at: (part) => {
      const rest = 1 - part;
      const [a, b, c, d] = [rest ** 3, 3 * rest ** 2 * part, 3 * rest * part ** 2, part ** 3] as const;
      return {
        x: a * sourceX + b * (sourceX + reach) + c * (targetX - reach) + d * targetX,
        y: a * sourceY + b * (sourceY + bend) + c * (targetY + bend) + d * targetY,
      };
    },
  };
}

/**
 * Tell whether two boxes cover a place together.
 *
 * @param one - A box.
 * @param other - Another one.
 * @returns Whether they do; boxes that only touch do not.
 */
function overlap(one: CanvasBox, other: CanvasBox): boolean {
  return one.x < other.x + other.width && other.x < one.x + one.width
    && one.y < other.y + other.height && other.y < one.y + one.height;
}

/**
 * Find a place for the label of every projection where it covers no other label and no population covers it.
 *
 * A label stands in the middle of its line if it can. Else it moves along the
 * line, and away from it only when no part of the line is free. An earlier
 * projection chooses first, so a later one moves no label before it, unless it
 * joins the same two populations and so shares their lanes.
 *
 * @param projections - The projections in the network's order.
 * @param populations - What each population covers. A projection of one that is not among them gets no place.
 * @returns The middle of each label.
 */
export function projectionLabelPlaces(
  projections: readonly LabelledProjection[], populations: ReadonlyMap<string, CanvasBox>,
): Map<string, CanvasPoint> {
  const taken = [...populations.values()].map((box) =>
    ({ ...box, x: box.x - LABEL_CLEARANCE, width: box.width + 2 * LABEL_CLEARANCE }));
  const places = new Map<string, CanvasPoint>();
  for (const { id, source, target, lane, text } of projections) {
    const from = populations.get(source), to = populations.get(target);
    if (from === undefined || to === undefined) continue;
    const width = LABEL_MARGINS + LABEL_CHARACTER * text.length;
    const boxAt = ({ x, y }: CanvasPoint) => ({ x: x - width / 2, y: y - LABEL_HEIGHT / 2, width, height: LABEL_HEIGHT });
    const free = (place: CanvasPoint) => !taken.some((box) => overlap(box, boxAt(place)));
    const { at } = projectionCurve({
      sourceX: from.x + from.width, sourceY: from.y + from.height / 2, targetX: to.x, targetY: to.y + to.height / 2,
    }, lane.loop ? lane.shift - from.height / 2 : lane.shift);
    let place = LABEL_STOPS.map(at).find(free);
    const { x, y } = at(0.5);
    // Everything that is in the way ends somewhere above and below, so this ends too.
    for (let away = LABEL_HEIGHT; place === undefined; away += LABEL_HEIGHT) {
      place = [{ x, y: y - away }, { x, y: y + away }].find(free);
    }
    places.set(id, place);
    taken.push(boxAt(place));
  }
  return places;
}

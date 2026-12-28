// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Where the lines of projections run that share their populations

/**
 * Where a projection's line runs when it cannot have the straight way.
 *
 * Projections between the same two populations, in either direction, have the
 * same middle, and there the canvas writes their labels: one covered the other.
 * A projection of a population to itself has its middle behind that population.
 * Each of these gets a lane of its own.
 */

import type { ProjectionEdge } from "./api/client";

/** From the middle of one lane to that of the next: a label is 21 px high at the canvas's own scale. */
const LANE_GAP = 28;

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

/** A line and the place of its label. */
export interface ProjectionCurve {
  /** The line, as an SVG path. */
  path: string;
  labelX: number;
  labelY: number;
}

/**
 * Give a lane to every projection that would share its place with something else.
 *
 * @param projections - The projections of the network, in its own order.
 * @returns The lanes by projection, from top to bottom in the order given. A projection that is alone between its two
 *   populations has none.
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
    if (ids.length === 1 && !loop) continue;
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
 * @returns The line, and its middle as the place of the label.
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
    labelX: (sourceX + targetX) / 2,
    labelY: (sourceY + targetY) / 2 + shift,
  };
}

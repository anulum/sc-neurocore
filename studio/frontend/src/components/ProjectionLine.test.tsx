// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests for the line and the label of a projection that has a lane of its own

// @vitest-environment happy-dom

import { applyEdgeChanges, Position, ReactFlow, type Edge, type Node } from "@xyflow/react";
import { useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it } from "vitest";

import { hostTime } from "../hostTime";
import { projectionLanes } from "../projectionLines";
import ProjectionLine from "./ProjectionLine";

const edgeTypes = { projection: ProjectionLine };
let host: HTMLElement;
let root: Root;

/**
 * A population as the toolbar places it. A page without a layout measures nothing, so its size is given.
 *
 * @param id - Its identifier.
 * @param x - Its left edge.
 * @param y - Its upper edge.
 * @param height - Its height, unless it is not known yet.
 * @returns The node, with projections entering halfway up its left side and leaving on its right.
 */
function population(id: string, x: number, y: number, height?: number): Node {
  return {
    id, position: { x, y }, data: {}, measured: { width: 140, height },
    handles: [
      { type: "target", position: Position.Left, x: 0, y: 32, width: 0, height: 0 },
      { type: "source", position: Position.Right, x: 140, y: 32, width: 0, height: 0 },
    ],
  };
}

const NODES = [population("a", 100, 100, 64), population("b", 300, 300, 64)];
const PROJECTIONS = [
  { id: "forth", source: "a", target: "b" }, { id: "back", source: "b", target: "a" }, { id: "own", source: "a", target: "a" },
];

/**
 * A canvas with a projection each way and one of a population to itself.
 *
 * @param props - The populations.
 * @returns The canvas.
 */
function Canvas({ nodes }: { nodes: Node[] }) {
  const [edges, setEdges] = useState<Edge[]>(() => {
    const lanes = projectionLanes(PROJECTIONS);
    return PROJECTIONS.map((ends) => ({
      ...ends, type: "projection", label: `w of ${ends.id}`, data: { ...lanes.get(ends.id), name: `Projection ${ends.id}` },
    }));
  });
  return (
    <ReactFlow nodes={nodes} edges={edges} edgeTypes={edgeTypes}
      onEdgesChange={(changes) => { setEdges((now) => applyEdgeChanges(changes, now)); }} />
  );
}

/** The labels on the canvas. */
const labels = () => [...host.querySelectorAll<HTMLElement>(".react-flow__edgelabel-renderer > div")];

/**
 * Show a canvas and wait for its labels.
 *
 * @param nodes - The populations.
 */
async function show(nodes: Node[]): Promise<void> {
  root.render(<Canvas nodes={nodes} />);
  await expect.poll(() => labels().length, { timeout: hostTime(120_000), interval: 20 }).toBe(PROJECTIONS.length);
}

/** Where each label is written, by its text. */
const places = () => new Map(labels().map(({ textContent, style }) => [textContent, style.transform]));

beforeEach(async () => {
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
  await show(NODES);
});

afterEach(() => {
  root.unmount();
  host.remove();
});

it("writes each label at the middle of its own line, and that of a loop above its population", () => {
  expect(places()).toEqual(new Map([
    ["Projection forth: w of forth", "translate(-50%, -50%) translate(270px, 218px)"],
    ["Projection back: w of back", "translate(-50%, -50%) translate(270px, 246px)"],
    // The population's upper edge is at 100.
    ["Projection own: w of own", "translate(-50%, -50%) translate(170px, 86px)"],
  ]));
});

it("writes the label of a loop above the ends of its line while the height of its population is not known", async () => {
  await show([population("a", 100, 100), population("b", 300, 300, 64)]);
  // The ends of the line are at 132.
  await expect.poll(() => places().get("Projection own: w of own"), { timeout: hostTime(120_000), interval: 20 })
    .toBe("translate(-50%, -50%) translate(170px, 118px)");
});

it("chooses the projection whose label is clicked", async () => {
  for (const { id } of PROJECTIONS) {
    labels().find(({ textContent }) => textContent.endsWith(`w of ${id}`))?.click();
    await expect.poll(
      () => [...host.querySelectorAll(".react-flow__edge.selected")].map((edge) => edge.getAttribute("data-id")),
      { timeout: hostTime(120_000), interval: 20 },
    ).toEqual([id]);
  }
});

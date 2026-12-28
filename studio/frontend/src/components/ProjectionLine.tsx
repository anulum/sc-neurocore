// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The line and the label of a projection on the network canvas

import { useCallback } from "react";
import {
  BaseEdge, EdgeLabelRenderer, useEdges, useInternalNode, useNodesStore, type Edge, type EdgeProps, type NodesStore,
} from "@xyflow/react";

import { projectionCurve, projectionLabelPlaces, type CanvasBox, type CanvasPoint, type ProjectionLane } from "../projectionLines";

/** What the canvas tells this line besides its ends. */
export interface ProjectionLineData extends ProjectionLane, Record<string, unknown> {
  /** The projection, named by its populations. */
  name: string;
  /** What its label says. */
  text: string;
}

/** A projection as the canvas holds it. */
type DrawnProjection = Edge<ProjectionLineData> & { data: ProjectionLineData };

/** The places of all labels, for each state of the populations and each list of projections: every line asks for the same. */
const known = new WeakMap<NodesStore, WeakMap<readonly DrawnProjection[], Map<string, CanvasPoint>>>();

/**
 * Give the places of all labels on the canvas.
 *
 * @param state - What the canvas knows of its populations.
 * @param edges - Its projections, in the network's order.
 * @returns The places by projection.
 */
function labelPlaces(state: NodesStore, edges: readonly DrawnProjection[]): Map<string, CanvasPoint> {
  const ofState = known.get(state) ?? new WeakMap<readonly DrawnProjection[], Map<string, CanvasPoint>>();
  known.set(state, ofState);
  const before = ofState.get(edges);
  if (before !== undefined) return before;
  const populations = new Map<string, CanvasBox>();
  for (const [id, { measured: { width, height }, internals }] of state.nodeLookup) {
    // The canvas hides a population until it has measured it.
    if (width !== undefined && height !== undefined) populations.set(id, { ...internals.positionAbsolute, width, height });
  }
  const places = projectionLabelPlaces(
    edges.map(({ id, source, target, data }) => ({ id, source, target, lane: data, text: data.text })), populations,
  );
  ofState.set(edges, places);
  return places;
}

/**
 * A projection's line, with its label in the layer above all lines.
 *
 * Lines cross each other's labels. Were the label part of its line, as it is
 * for the library's own, a line drawn later would strike it through and take
 * its clicks. A click on it still reaches the projection: React passes it on to
 * the line that the label belongs to.
 *
 * @param props - The projection as ReactFlow carries it, with its lane, its name and its text.
 * @returns The line, and its label once the canvas has measured both populations.
 */
export default function ProjectionLine({
  id, source, sourceX, sourceY, targetX, targetY, markerEnd, data,
}: EdgeProps & { data: ProjectionLineData }) {
  const height = useInternalNode(source)?.measured.height ?? 0;
  const edges = useEdges<DrawnProjection>();
  const place = useNodesStore(useCallback((state: NodesStore) => {
    const point = labelPlaces(state, edges).get(id);
    // As text, so that only a label that moves is drawn again.
    return point && `translate(${point.x}px, ${point.y}px)`;
  }, [edges, id]));
  // The ends of a loop are halfway up its population.
  const { path } = projectionCurve({ sourceX, sourceY, targetX, targetY }, data.loop ? data.shift - height / 2 : data.shift);
  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd} />
      {place !== undefined && <EdgeLabelRenderer>
        <div className="nopan" style={{
          position: "absolute", transform: `translate(-50%, -50%) ${place}`,
          padding: "4px 2px", borderRadius: 2, background: "var(--bg-secondary)", color: "var(--text-secondary)",
          fontSize: "var(--fs-meta)", lineHeight: "normal", whiteSpace: "nowrap", cursor: "pointer", pointerEvents: "all",
        }}>
          {/* Here the label stands outside its projection, whose name a screen reader would otherwise not say. */}
          <span className="visually-hidden">{data.name}: </span>{data.text}
        </div>
      </EdgeLabelRenderer>}
    </>
  );
}

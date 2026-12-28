// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The line and the label of a projection that has a lane of its own

import { BaseEdge, EdgeLabelRenderer, useInternalNode, type EdgeProps } from "@xyflow/react";

import { projectionCurve, type ProjectionLane } from "../projectionLines";

/** What the canvas tells this line besides its ends. */
export interface ProjectionLineData extends ProjectionLane, Record<string, unknown> {
  /** The projection, named by its populations. */
  name: string;
}

/**
 * A projection's line, with its label in the layer above all lines.
 *
 * The lines of a bundle cross each other's labels. Were the label part of its
 * line, as it is for a projection alone, a line drawn later would strike it
 * through and take its clicks. A click on it still reaches the projection:
 * React passes it on to the line that the label belongs to.
 *
 * @param props - The projection as ReactFlow carries it, with its lane and its name.
 * @returns The line and its label.
 */
export default function ProjectionLine({
  source, sourceX, sourceY, targetX, targetY, label, markerEnd, data,
}: EdgeProps & { data: ProjectionLineData }) {
  const height = useInternalNode(source)?.measured.height ?? 0;
  // The ends of a loop are halfway up its population.
  const shift = data.loop ? data.shift - height / 2 : data.shift;
  const { path, labelX, labelY } = projectionCurve({ sourceX, sourceY, targetX, targetY }, shift);
  return (
    <>
      <BaseEdge path={path} markerEnd={markerEnd} />
      <EdgeLabelRenderer>
        <div className="nopan" style={{
          position: "absolute", transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
          padding: "4px 2px", borderRadius: 2, background: "var(--bg-secondary)", color: "var(--text-secondary)",
          fontSize: "var(--fs-meta)", lineHeight: "normal", whiteSpace: "nowrap", cursor: "pointer", pointerEvents: "all",
        }}>
          {/* Here the label stands outside its projection, whose name a screen reader would otherwise not say. */}
          <span className="visually-hidden">{data.name}: </span>{label}
        </div>
      </EdgeLabelRenderer>
    </>
  );
}

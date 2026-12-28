// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Editing a network of populations on a canvas

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  type Node,
  type Edge,
  type OnBeforeDelete,
  type OnEdgesChange,
  type OnNodesChange,
  type OnConnect,
  type OnDelete,
  Handle,
  MarkerType,
  Position,
  useReactFlow,
  useViewportStore,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { formatReading } from "../plotAccessibility";
import { countText } from "../countText";
import { useStudioStore } from "../stores/studio";
import { capabilityById } from "../capabilityShell";
import {
  buildPipelineEvidenceModel,
  pipelineCosimSummary,
  pipelineFailureReason,
  type PipelineEvidenceModel,
} from "../pipelineEvidence";
import { CANVAS_TINTS } from "../paletteContrast";
import {
  studioChosenProjection,
  studioNodeMoves,
  studioPopulationDriveLabel,
  studioProjectionLabel,
} from "../studioGraphRequests";
import { studioProjectionEnds } from "../studioProjectionEditor";
import { projectionLanes } from "../projectionLines";
import type { GraphSimResult } from "../api/client";
import { saturatedPopulations, saturationWarning } from "../networkSaturation";
import { markRender } from "../renderTiming";
import { consumeGraphHistoryShortcut, hasOpenModal } from "../workbenchKeyboard";
import EvidenceSummaryStrip from "./EvidenceSummaryStrip";
import NetworkGraphConnect from "./NetworkGraphConnect";
import NetworkGraphTable from "./NetworkGraphTable";
import PopulationEditor from "./PopulationEditor";
import ProjectionEditor from "./ProjectionEditor";
import ProjectionLine from "./ProjectionLine";
import GraphJobsPanel from "./GraphJobsPanel";

/**
 * How the canvas frames its populations: never closer than 1:1.
 *
 * Fitting a single node zoomed to twice its size, and the next population
 * was then placed outside the view: "+ Inh" appeared to do nothing. A share of
 * the canvas stays free on each side; a bare number would be pixels.
 */
const CANVAS_FIT = { maxZoom: 1, padding: "8%" } as const;

/**
 * The keys that delete what is chosen on the canvas.
 *
 * The canvas tells a screen reader to press delete, and the library itself
 * hears only Backspace, which is what that key is called on a Mac alone.
 */
const DELETE_KEYS = ["Backspace", "Delete"];

/**
 * Frame every population again whenever one is added or removed.
 *
 * ReactFlow fits the view once, when it first has nodes; later additions
 * land wherever their position puts them, visible or not.
 *
 * @param props - How many populations the graph holds. The view is also
 *   fitted again when the canvas is resized, as it is when the run summary
 *   appears below it (a view fitted before that cut the lowest node).
 * @returns Nothing; it only moves the view.
 */
function FitOnPopulationCount({ count }: { count: number }) {
  const { fitView } = useReactFlow();
  // The size ReactFlow has measured, not the size the page last laid out:
  // a fit requested when the run summary appeared used the old height.
  const width = useViewportStore((state) => state.width);
  const height = useViewportStore((state) => state.height);
  useEffect(() => {
    if (count === 0 || width === 0 || height === 0) return undefined;
    // One frame later: a node added in this render is not yet measured, and
    // a fit requested now leaves it out. (useNodesInitialized was tried as
    // the gate and stayed false through every addition.)
    const frame = requestAnimationFrame(() => { void fitView(CANVAS_FIT); });
    return () => { cancelAnimationFrame(frame); };
  }, [count, width, height, fitView]);
  return null;
}

/** What the canvas says while a pipeline run is in flight. */
export const PIPELINE_RUNNING_MESSAGE =
  "Running the pipeline: simulate, lower to hardware, co-simulate the RTL, synthesise. " +
  "Synthesis alone can take a minute or more.";

/**
 * What one population node shows on the canvas.
 *
 * A custom node draws its own connection points. Without them ReactFlow has
 * nowhere to attach an edge: no projection was ever drawn (warning #008 per
 * projection per render) and "drag to connect" had nothing to drag from.
 * Projections enter on the left and leave on the right.
 *
 * @param props - The node's data, as ReactFlow carries it.
 * @returns The node's contents.
 */
export function PopulationNodeContent({ data }: { data: Record<string, unknown> }) {
  const isExc = data.neuron_type === "excitatory";
  return (
    <div style={{
      padding: "8px 12px", borderRadius: isExc ? 8 : 4,
      background: isExc ? CANVAS_TINTS.excitatoryNode : CANVAS_TINTS.inhibitoryNode,
      border: `2px solid ${isExc ? "#4fc3f7" : "#ff5252"}`,
      minWidth: 100, textAlign: "center",
    }}>
      <div style={{ fontSize: "var(--fs-body)", fontWeight: 600, color: isExc ? "#4fc3f7" : "#ff5252" }}>
        {data.label as string}
      </div>
      <div style={{ fontSize: "var(--fs-meta)", color: "var(--text-muted)", marginTop: 2 }}>
        {data.model as string} × {data.count as number}
      </div>
      <div style={{ fontSize: "var(--fs-meta)", color: "var(--text-muted)" }}>
        {isExc ? "excitatory" : "inhibitory"} · {data.drive as string}
      </div>
      <Handle type="target" position={Position.Left} aria-label={`Projections into ${data.label as string}`} />
      <Handle type="source" position={Position.Right} aria-label={`Drag a projection from ${data.label as string}`} />
    </div>
  );
}

/**
 * What a graph run produced, per population.
 *
 * @param props - The run.
 * @returns The summary.
 */
export function GraphResultSummary({ result }: { result: GraphSimResult }) {
  const populations = result.populations ?? [];
  const rejected = result.execution?.backend.rejected ?? [];
  const warning = saturationWarning(saturatedPopulations(populations, result.dt ?? 0));
  return (
    <>
    {warning !== null && (
      <p role="status" className="panel-note" data-testid="graph-saturation-warning" style={{
        margin: 0, padding: "6px 12px", color: "var(--warning)", borderTop: "1px solid var(--border)",
      }}>{warning}</p>
    )}
    <div style={{
      padding: "6px 12px", borderTop: "1px solid var(--border)",
      fontSize: "var(--fs-body)", fontFamily: "var(--font-mono)", color: "var(--text-secondary)",
      display: "flex", gap: 16, flexWrap: "wrap",
    }}>
      <span>Neurons: {result.n_total}</span>
      <span>Synapses: {result.topology?.n_synapses ?? 0}</span>
      <span>Spikes: {result.n_spikes}</span>
      <span>Steps: {result.n_steps} × {result.dt} ms</span>
      {populations.map((population) => (
        <span key={population.id}>
          {population.label}: {countText(population.n_spikes, "spike")}, {formatReading(population.mean_rate_hz)} Hz
        </span>
      ))}
      <span>backend: {result.execution?.backend.selected ?? "?"}
        {rejected.length > 0 ? ` (rejected: ${rejected.map((r) => r.name).join(", ")})` : ""}</span>
      {result.spec?.graph_sha256 && <span>graph {result.spec.graph_sha256.slice(0, 12)}</span>}
    </div>
    </>
  );
}

const nodeTypes = { population: PopulationNodeContent };
const edgeTypes = { projection: ProjectionLine };

/**
 * What a pipeline run is, stated beside its outcome.
 *
 * @param props - The run's evidence model.
 * @returns The strip.
 */
export function PipelineEvidenceStrip({ evidence }: { evidence: PipelineEvidenceModel }) {
  return (
    <EvidenceSummaryStrip
      variant="grid"
      items={[
        { label: "class", value: evidence.classification },
        { label: "action", value: evidence.actionKind },
        { label: "status", value: evidence.status },
        { label: "target", value: evidence.target },
        { label: "step", value: evidence.step },
        { label: "replay", value: evidence.replayRoute },
        { label: "artifacts", value: `${evidence.resultArtifact} / ${evidence.evidenceArtifact}` },
      ]}
    />
  );
}

/**
 * The network graph: a canvas, an equivalent table, and the editors.
 *
 * @returns The panel.
 */
export default function NetworkCanvas() {
  const {
    graphPopulations, graphProjections, graphSimResult, graphErrors, graphIssues, pipelineResult, pipelineRunning,
    selectedProjectionId, selectProjection, updateProjection, validateGraphAction,
    selectedPopulationId, selectPopulation, populationModelContract, graphModels,
    selectedPopulationIds, selectPopulations, duplicateSelection, graphNotice,
    addPopulation, updatePopulation, removePopulation,
    addProjection, removeProjection, removeFromNetwork,
    undoGraphEdit, redoGraphEdit, graphHistory,
    simulateGraphAction, exportGraphNIR, exportGraphNotebook, importGraphNIR, loadGraphModels, runPipelineAction,
    isSimulating, synthTarget, capabilities,
  } = useStudioStore();

  const nir = capabilityById(capabilities, "studio.nir");
  const nirUnavailable = nir !== null && (!nir.healthy || nir.status === "unavailable");
  const nirGuidance = nirUnavailable
    ? (nir.requirements.find((requirement) => !requirement.available)?.detail ?? nir.message)
    : null;
  const [tableView, setTableView] = useState(false);
  const nirFileInput = useRef<HTMLInputElement>(null);
  const editorPanel = useRef<HTMLDivElement>(null);
  // Set by the table's Edit controls: the editor they open takes the focus, so
  // a keyboard user lands in it instead of hunting for it after the table.
  const [focusEditor, setFocusEditor] = useState(false);

  useEffect(() => { void loadGraphModels(); }, [loadGraphModels]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const action = consumeGraphHistoryShortcut(event, document);
      if (action === "undo") undoGraphEdit();
      if (action === "redo") redoGraphEdit();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => { window.removeEventListener("keydown", onKeyDown); };
  }, [redoGraphEdit, undoGraphEdit]);

  const selected = useMemo(() => new Set(selectedPopulationIds), [selectedPopulationIds]);
  const nodes: Node[] = useMemo(() =>
    graphPopulations.map((p) => ({
      id: p.id,
      selected: selected.has(p.id),
      type: "population",
      position: p.position,
      // Without a name a screen reader reads the instructions for a node, and not which one it is on.
      ariaLabel: `Population ${p.label}`,
      data: {
        label: p.label, model: p.model, count: p.count, neuron_type: p.neuron_type,
        drive: studioPopulationDriveLabel(p.drive),
      },
    })),
    [graphPopulations, selected],
  );

  // As text, so that a moved population does not build every projection again.
  const populationLabels = JSON.stringify(graphPopulations.map(({ id, label }) => [id, label]));
  const edges: Edge[] = useMemo(() => {
    const labels = new Map(JSON.parse(populationLabels) as [string, string][]);
    const lanes = projectionLanes(graphProjections);
    return graphProjections.map((e) => {
      const lane = lanes.get(e.id);
      const name = `Projection ${studioProjectionEnds(e, labels)}`;
      return {
        id: e.id,
        // The name of its editor. The library would say the internal identifiers of both populations.
        ariaLabel: name,
        selected: e.id === selectedProjectionId,
        source: e.source,
        target: e.target,
        label: studioProjectionLabel(e),
        // The line itself is coloured in the style sheet, which knows the focus.
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: e.id === selectedProjectionId ? "var(--accent)" : "var(--text-muted)",
        },
        labelStyle: { fontSize: "var(--fs-meta)", fill: "var(--text-secondary)" },
        // The default label plate is white, which left the muted label text
        // unreadable on it.
        labelBgStyle: { fill: "var(--bg-secondary)" },
        // Alone between its populations it is the library's own line.
        ...(lane !== undefined && { type: "projection", data: { ...lane, name } }),
      };
    });
  }, [graphProjections, populationLabels, selectedProjectionId]);

  // The render timing spec reads this mark: the network view, as canvas or as
  // table, drew the graph's current populations and projections.
  useEffect(() => {
    if (nodes.length === 0) return;
    markRender("network-drawn");
  }, [nodes, edges, tableView]);

  const onNodesChange: OnNodesChange = useCallback((changes) => {
    const next = changes.applyTo(nodes);
    // In a controlled flow selection must be written back along with positions.
    // Keep the single-object editor separate from the group being duplicated.
    if (changes.getByType("select").length > 0) {
      selectPopulations(next.filter(node => node.selected).map(node => node.id));
    }
    for (const move of studioNodeMoves(changes.toArray(), next, graphPopulations)) {
      updatePopulation(move.id, { position: move.position });
    }
  }, [nodes, graphPopulations, updatePopulation, selectPopulations]);

  // Enter and Escape on a projection reach the canvas only as such a change.
  const framing = useRef(false);
  const onEdgesChange: OnEdgesChange = useCallback((changes) => {
    const chosen = studioChosenProjection(changes.toArray(), selectedProjectionId, framing.current);
    if (chosen !== selectedProjectionId) selectProjection(chosen);
  }, [selectProjection, selectedProjectionId]);

  // The library hears the delete key on the whole page. What it deletes is what
  // the canvas shows as chosen, so a key pressed in a dialogue, or in the table,
  // where no choice is shown, takes nothing out of the network behind it.
  const onBeforeDelete: OnBeforeDelete = useCallback(
    () => Promise.resolve(!tableView && !hasOpenModal(document)), [tableView],
  );

  // One deletion reaches the canvas as a batch of edge changes, a batch of node
  // changes and, last, this report of everything that went. Only the report is
  // acted on: a store edit per batch or per object made each a step of its own
  // for undo, and the first step back returned a population without its
  // projections.
  const onDelete: OnDelete = useCallback((deleted) => {
    removeFromNetwork(deleted.nodes.map((node) => node.id), deleted.edges.map((edge) => edge.id));
  }, [removeFromNetwork]);

  // A click on an edge opens the editor for it; a click on the empty canvas
  // closes it, because an editor for nothing is a panel with stale numbers.
  const onEdgeClick = useCallback(
    (_event: unknown, edge: { id: string }) => { selectProjection(edge.id); },
    [selectProjection],
  );
  const onNodeClick = useCallback(
    (_event: unknown, node: { id: string }) => { selectPopulation(node.id); },
    [selectPopulation],
  );
  const onPaneClick = useCallback(() => {
    selectProjection(null);
    selectPopulation(null);
  }, [selectPopulation, selectProjection]);

  const selectedProjection = graphProjections.find(
    (projection) => projection.id === selectedProjectionId,
  );
  const selectedPopulation = graphPopulations.find(
    (population) => population.id === selectedPopulationId,
  );

  useEffect(() => {
    if (!focusEditor) return;
    editorPanel.current?.querySelector<HTMLElement>("input, select, textarea")?.focus();
    setFocusEditor(false);
  }, [focusEditor, selectedPopulationId, selectedProjectionId]);

  const editPopulationFromTable = useCallback((id: string) => {
    selectPopulation(id);
    setFocusEditor(true);
  }, [selectPopulation]);

  const editProjectionFromTable = useCallback((id: string) => {
    selectProjection(id);
    setFocusEditor(true);
  }, [selectProjection]);

  const onConnect: OnConnect = useCallback((conn) => {
    if (conn.source && conn.target) {
      void addProjection(conn.source, conn.target);
    }
  }, [addProjection]);

  return (
    <div style={{ flex: 1, display: "flex", flexDirection: "column" }}>
      {/* Toolbar */}
      <div style={{
        padding: "6px 12px", background: "var(--bg-secondary)",
        borderBottom: "1px solid var(--border)",
        display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap",
      }}>
        <h2 className="panel-header" style={{ margin: 0 }}>Network canvas</h2>
        <button onClick={() => { void addPopulation("excitatory"); }} style={{
          background: CANVAS_TINTS.excitatoryButton, color: "#4fc3f7", border: "1px solid #4fc3f7",
          padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
        }}>+ Exc</button>
        <button onClick={() => { void addPopulation("inhibitory"); }} style={{
          background: CANVAS_TINTS.inhibitoryButton, color: "#ff5252", border: "1px solid #ff5252",
          padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
        }}>+ Inh</button>
        <button
          onClick={undoGraphEdit}
          disabled={graphHistory.past.length === 0}
          aria-label="Undo the last graph edit"
          title="Undo the last graph edit (Ctrl+Z). Moving a node is not an edit."
          style={{
            background: "transparent", color: "var(--text-muted)", border: "1px solid var(--control-border)",
            padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
          }}
        >Undo</button>
        <button
          onClick={redoGraphEdit}
          disabled={graphHistory.future.length === 0}
          aria-label="Redo the last undone graph edit"
          title="Redo the last undone graph edit (Ctrl+Shift+Z)"
          style={{
            background: "transparent", color: "var(--text-muted)", border: "1px solid var(--control-border)",
            padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
          }}
        >Redo</button>
        <button
          onClick={() => void duplicateSelection()}
          disabled={selectedPopulationIds.length === 0}
          aria-label={
            selectedPopulationIds.length === 1
              ? "Duplicate the selected population"
              : `Duplicate the ${selectedPopulationIds.length} selected populations and the projections between them`
          }
          title="Copy the selection, with the projections whose both ends are inside it. A projection leaving the selection is not copied."
          style={{
            background: "transparent", color: "var(--text-muted)", border: "1px solid var(--control-border)",
            padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
          }}
        >Duplicate</button>
        <button onClick={() => { void simulateGraphAction(); }} disabled={isSimulating || graphPopulations.length === 0} style={{
          background: "#81c784", color: "#0d1117", border: "none",
          padding: "3px 10px", fontSize: "var(--fs-body)", cursor: "pointer",
        }}>
          {isSimulating && !pipelineRunning ? "Simulating…" : "Simulate"}
        </button>
        <button onClick={() => { void runPipelineAction(); }} disabled={isSimulating || graphPopulations.length === 0} style={{
          background: "#a5d6a7", color: "#0d1117", border: "none",
          padding: "3px 10px", fontSize: "var(--fs-body)", cursor: "pointer",
        }}>
          Pipeline → {synthTarget.toUpperCase()}
        </button>
        <button
          onClick={() => { setTableView((shown) => !shown); }}
          aria-pressed={tableView}
          title="Everything the canvas shows, as a table a screen reader can read"
          style={{
            background: tableView ? "var(--border)" : "transparent",
            color: tableView ? "var(--text)" : "var(--text-muted)",
            border: "1px solid var(--control-border)",
            padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
          }}
        >Table view</button>
        <button onClick={() => { void exportGraphNIR(); }}
          disabled={nirUnavailable || graphPopulations.length === 0} title={nirGuidance ?? undefined} style={{
          background: "transparent", color: "var(--text-muted)", border: "1px solid var(--control-border)",
          padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
        }}>Export NIR</button>
        <button
          onClick={() => { void exportGraphNotebook(); }}
          disabled={graphPopulations.length === 0}
          title="A notebook that builds this network with the public API, one step at a time, and checks its spikes against this run"
          data-testid="export-network-notebook"
          style={{
            background: "transparent", color: "var(--text-muted)", border: "1px solid var(--control-border)",
            padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
          }}
        >Notebook</button>
        <button
          onClick={() => { nirFileInput.current?.click(); }}
          disabled={nirUnavailable}
          title={nirGuidance ?? "Replace the canvas with the network in a NIR file, or in a graph envelope saved as .json"}
          style={{
            background: "transparent", color: "var(--text-muted)", border: "1px solid var(--control-border)",
            padding: "2px 8px", fontSize: "var(--fs-body)", cursor: "pointer", borderRadius: 3,
          }}
        >Import NIR</button>
        <input
          ref={nirFileInput}
          accept=".nir,.h5,.hdf5,application/x-hdf5,.json,application/json"
          aria-label="Import NIR network file"
          disabled={nirUnavailable}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (!file) return;
            void importGraphNIR(file);
            event.target.value = "";
          }}
          style={{ display: "none" }}
          type="file"
        />
        <span style={{ fontSize: "var(--fs-meta)", color: "var(--text-muted)" }}>
          {/* The counts are a status, so adding or removing a population or a
              projection is announced; the unchanging hint stays outside it. */}
          <span role="status">{graphPopulations.length} pop · {graphProjections.length} proj</span>
          {" · drag to connect"}
        </span>
      </div>

      {nirGuidance !== null && <p className="panel-note" role="status">{nirGuidance}</p>}
      <GraphJobsPanel />

      {graphNotice !== null && (
        <div role="status" style={{
          padding: "4px 12px", borderTop: "1px solid var(--border)",
          fontSize: "var(--fs-body)", color: "var(--text-secondary)",
        }}>
          {graphNotice}
        </div>
      )}

      {/* Errors */}
      {graphErrors.length > 0 && (
        <div style={{
          padding: "4px 12px", background: CANVAS_TINTS.errorStrip, fontSize: "var(--fs-body)", color: "#ff5252",
        }}>
          {graphErrors.map((e, i) => <div key={i}>{e}</div>)}
        </div>
      )}

      {/* The table or the canvas, and beside either the selected object's editor */}
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
      {tableView && (
        <div style={{ flex: 1, overflow: "auto", padding: "8px 12px" }}>
          <NetworkGraphTable
            populations={graphPopulations}
            projections={graphProjections}
            issues={graphIssues}
            onRemovePopulation={removePopulation}
            onEditPopulation={editPopulationFromTable}
            onEditProjection={editProjectionFromTable}
            onRemoveProjection={removeProjection}
          />
          <NetworkGraphConnect
            populations={graphPopulations}
            onConnect={(sourceId, targetId) => { void addProjection(sourceId, targetId); }}
          />
        </div>
      )}
      <div style={{ display: tableView ? "none" : "block", flex: 1, position: "relative" }}>
        {graphPopulations.length === 0 ? (
          <div style={{
            position: "absolute", inset: 0, display: "flex", alignItems: "center",
            justifyContent: "center", color: "var(--text-muted)", fontSize: "var(--fs-body)",
          }}>
            Add excitatory and inhibitory populations, then drag between nodes to connect
          </div>
        ) : (
          <ReactFlow
            nodes={nodes}
            edges={edges}
            onNodesChange={onNodesChange}
            onEdgesChange={onEdgesChange}
            onSelectionStart={() => { framing.current = true; }}
            onSelectionEnd={() => { framing.current = false; }}
            deleteKeyCode={DELETE_KEYS}
            onBeforeDelete={onBeforeDelete}
            onDelete={onDelete}
            onConnect={onConnect}
            onEdgeClick={onEdgeClick}
            onNodeClick={onNodeClick}
            onPaneClick={onPaneClick}
            nodeTypes={nodeTypes}
            edgeTypes={edgeTypes}
            fitView
            fitViewOptions={CANVAS_FIT}
            // The page has one palette, so the canvas must not follow the computer's.
            forceColorMode="dark"
            // A chosen projection is marked by its line and stays below the populations.
            elevateEdgesOnSelect={false}
            style={{ background: "var(--bg-primary)" }}
          >
            <FitOnPopulationCount count={graphPopulations.length} />
            <Background color="var(--border)" gap={24} />
            <Controls position="bottom-right" fitViewOptions={CANVAS_FIT} />
          </ReactFlow>
        )}
      </div>
      <div ref={editorPanel} style={{ display: "contents" }}>
      {selectedPopulation !== undefined && (
        <PopulationEditor
          population={selectedPopulation}
          models={graphModels}
          contract={populationModelContract}
          issues={graphIssues}
          onChange={updatePopulation}
          onValidate={() => void validateGraphAction()}
        />
      )}
      {selectedProjection !== undefined && (
        <ProjectionEditor
          projection={selectedProjection}
          populations={graphPopulations}
          issues={graphIssues}
          onChange={updateProjection}
          onValidate={() => void validateGraphAction()}
        />
      )}
      </div>
      </div>

      {pipelineRunning && (
        <p role="status" className="panel-note" data-testid="pipeline-running" style={{ margin: 0, padding: "6px 12px" }}>
          {PIPELINE_RUNNING_MESSAGE}
        </p>
      )}
      {/* Pipeline result */}
      {pipelineResult && (
        <div style={{
          padding: "6px 12px", borderTop: "1px solid var(--border)",
          fontSize: "var(--fs-body)", color: pipelineResult.success ? "var(--text-secondary)" : "#ff5252",
          background: pipelineResult.success ? CANVAS_TINTS.pipelineSucceeded : CANVAS_TINTS.pipelineFailed,
        }}>
          {pipelineResult.success
            ? `Pipeline complete: ${pipelineResult.pipeline} → ${pipelineResult.target.toUpperCase()}`
            : `Pipeline failed at ${pipelineResult.step}: ${pipelineFailureReason(pipelineResult)}`}
          {pipelineCosimSummary(pipelineResult) !== null && (
            <div style={{ marginTop: 2 }}>{pipelineCosimSummary(pipelineResult)}</div>
          )}
          <PipelineEvidenceStrip evidence={buildPipelineEvidenceModel(pipelineResult)} />
        </div>
      )}

      {/* Sim results summary */}
      {graphSimResult?.success && <GraphResultSummary result={graphSimResult} />}
    </div>
  );
}

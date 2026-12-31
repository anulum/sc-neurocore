// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The plot of the current run or analysis

import { selectStudioHeatmapPoint } from "../studioHeatmapSelection";
import { useRef, useEffect, useCallback, useState, type CSSProperties } from "react";
import { useStudioStore } from "../stores/studio";
import type {
  AnalysisResultMetadata,
  BifurcationResponse,
  CompareResponse,
  FICurveResponse,
  FreqResponse,
  HeatmapResponse,
  NullclineResponse,
  PrecisionResponse,
  SensitivityResponse,
} from "../api/client";
import { buildAnalysisEvidenceItems, buildSimulationEvidenceItems } from "../plotEvidence";
import { at } from "../arrayAt";
import { measuredText, sampleTimeText } from "../measuredText";
import { displayPositionAtTime, rawStepAtTime } from "../simulationRaw";
import { PLOT_AXIS as AXIS } from "../simulationPlotCanvas";
import {
  drawBifurcationView,
  drawFICurveView,
  drawFrequencyResponseView,
  drawHeatmapView,
  drawIsiHistogramView,
  drawSensitivityView,
  drawSpikeTriggeredAverageView,
  heatmapArea,
} from "../plots/analysisViews";
import {
  drawCompareView,
  drawMultiModelView,
  drawPrecisionView,
} from "../plots/comparisonViews";
import { PLOT_LEFT, PLOT_RIGHT, plotFrame, preparePlotCanvas } from "../plots/plotFrame";
import {
  drawCharacterizeView,
  drawNetworkView,
  drawPhasePortraitView,
} from "../plots/stateViews";
import { drawTraceView } from "../plots/traceView";
import { panelTitle } from "../capabilityShell";
import { emptyViewDescription, emptyViewGuidance } from "../viewEmptyState";
import type { EmptyViewAction } from "../viewEmptyState";
import { plotDescription } from "../plotAccessibility";
import { describeView, remarkedDescription } from "../viewDescriptions";
import { OUTDATED_RESULT, studioViewIsOutdated } from "../studioResultInputs";
import { markRender } from "../renderTiming";
import EvidenceSummaryStrip from "./EvidenceSummaryStrip";
import OutdatedResultNotice from "./OutdatedResultNotice";
import MetricContractNote from "./MetricContractNote";
import { viewContract } from "../metricContract";

/** Whichever analysis result the active tab is showing, if any. */
type AnalysisResult =
  | BifurcationResponse
  | CompareResponse
  | FICurveResponse
  | FreqResponse
  | HeatmapResponse
  | NullclineResponse
  | PrecisionResponse
  | SensitivityResponse
  | null;

/**
 * Read an analysis result's metadata, whichever kind it is.
 *
 * @param result - The active tab's result, or `null`.
 * @returns Its metadata, or `null` when there is no result.
 */
function resultMetadata(result: AnalysisResult): AnalysisResultMetadata | null {
  return result?.analysis_metadata ?? null;
}

/**
 * Place a reading beside the pointer, on the sides where the plot has more room.
 *
 * It then breaks into rows where it needs them and never leaves the plot.
 *
 * @param x - Where the pointer is, from the left edge of the plot.
 * @param y - The same from its upper edge.
 * @param width - The width of the plot.
 * @param height - Its height.
 * @returns The two edges the reading is held by.
 */
function besidePointer(x: number, y: number, width: number, height: number): CSSProperties {
  return {
    ...(x > width / 2 ? { right: width - x + 10 } : { left: x + 10 }),
    ...(y > height / 2 ? { bottom: height - y + 10 } : { top: y + 10 }),
  };
}

/**
 * The plot panel: one canvas, and whichever view the active tab calls for.
 *
 * The drawing lives in `../plots`; this owns the canvas, the interaction state
 * (zoom, drag, crosshair, tooltip) and the choice of view. Splitting it that
 * way is what let the views acquire cases: they are functions taking a context
 * and data, where they used to be branches reachable only through a mounted
 * component and a populated store.
 *
 * @returns The panel.
 */
export default function SimulationPlot() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const zoomRef = useRef({ xMin: NaN, xMax: NaN, yMin: NaN, yMax: NaN });
  const dragRef = useRef<{ startX: number; origXMin: number; origXMax: number } | null>(null);
  const [tooltip, setTooltip] = useState<{ place: CSSProperties; text: string } | null>(null);
  const [traceShown, setTraceShown] = useState(false);
  const [dataTableShown, setDataTableShown] = useState(false);
  const crosshairRef = useRef<number | null>(null);
  // The result whose trace was last marked as drawn, so redrawing the same
  // trace (a crosshair, a zoom, a resize) adds no mark.
  const markedResultRef = useRef<object | null>(null);
  const store = useStudioStore();
  const {
    result, activeTab, fiResult, bifResult, sensResult, precResult,
    heatmapResult, compareResult, freqResult, staResult,
    charResult, multiResults, importedTrace, networkResult,
  } = store;
  // Match the plotted trace even when the editor has already moved on.
  const nullclineResult = store.resultExperimentKey !== null &&
    store.resultExperimentKey === store.nullclineExperimentKey ? store.nullclineResult : null;
  const analysisMetadata =
    activeTab === "fi-curve" ? resultMetadata(fiResult) :
    activeTab === "bifurcation" ? resultMetadata(bifResult) :
    activeTab === "sensitivity" ? resultMetadata(sensResult) :
    activeTab === "precision" ? resultMetadata(precResult) :
    activeTab === "heatmap" ? resultMetadata(heatmapResult) :
    activeTab === "compare" ? resultMetadata(compareResult) :
    activeTab === "freq" ? resultMetadata(freqResult) :
    activeTab === "phase" ? resultMetadata(nullclineResult) :
    null;
  const contract = viewContract(activeTab, { bifResult, charResult, fiResult, freqResult, heatmapResult, nullclineResult, precResult, sensResult });
  const simulationMetadata = activeTab === "trace" ? result?.run_metadata ?? null : null;
  const emptyGuidance = emptyViewGuidance(activeTab, {
    hasRun: result !== null,
    stateCount: result ? Object.keys(result.states).length : 0,
    hasIsiHistogram: result?.stats.isi_histogram != null,
    spikeCount: result?.spikes.length ?? 0,
    sweepX: store.sweepParam,
    sweepY: store.sweepParamY,
    hasFi: fiResult !== null,
    hasBifurcation: bifResult !== null,
    hasHeatmap: heatmapResult !== null,
    hasSensitivity: sensResult !== null,
    hasPrecision: precResult !== null,
    precisionFormat: store.modelQFormat,
    hasCompare: compareResult !== null,
    hasFrequency: freqResult !== null,
    hasSta: staResult !== null && staResult.time_ms.length > 0,
    hasCharacterization: charResult !== null,
    hasMulti: multiResults !== null && multiResults.length > 0,
    hasNetwork: networkResult !== null,
  });
  // What the view draws, in words and as a table: the canvas's accessible
  // name and the Data table both read it, so neither describes the trace
  // while the canvas shows something else.
  const described = emptyGuidance !== null ? null : describeView(activeTab, {
    result, fiResult, bifResult, heatmapResult, sensResult, staResult, freqResult, charResult,
    compareResult, networkResult, nullclineResult, precResult, multiResults,
  }, traceShown);
  const outdated = described !== null && studioViewIsOutdated(store);
  const viewDescription = outdated ? remarkedDescription(described, OUTDATED_RESULT) : described;
  const emptyActions: Record<EmptyViewAction, () => void> = {
    characterize: () => { store.runCharacterize(); },
    freq: () => { void store.runFreqResponse(); },
    sta: () => { store.computeSTA(); },
    network: () => { void store.runNetwork(); },
    precision: () => { void store.runPrecision(); },
  };

  /**
   * On the heatmap, adopt the parameters under the pointer and re-run.
   *
   * @param e - The click.
   */
  function handleCanvasClick(e: React.MouseEvent<HTMLCanvasElement>) {
    if (activeTab !== "heatmap" || !heatmapResult) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const map = heatmapArea(plotFrame(rect.width, rect.height));
    const { x_values, y_values } = heatmapResult;
    const xi = Math.floor(((e.clientX - rect.left - map.left) / map.width) * x_values.length);
    const yi = y_values.length - 1 - Math.floor(((e.clientY - rect.top - map.top) / map.height) * y_values.length);
    if (xi >= 0 && xi < x_values.length && yi >= 0 && yi < y_values.length) {
      void selectStudioHeatmapPoint(heatmapResult, xi, yi,
        useStudioStore.getState, useStudioStore.setState);
    }
  }

  /**
   * Begin a pan, but only when the view is already zoomed.
   *
   * @param e - The press.
   */
  function handleMouseDown(e: React.MouseEvent) {
    if (activeTab !== "trace" || !result) return;
    const z = zoomRef.current;
    if (isNaN(z.xMin)) return;
    dragRef.current = { startX: e.clientX, origXMin: z.xMin, origXMax: z.xMax };
  }

  /**
   * Pan a zoomed trace, or move the crosshair and its tooltip.
   *
   * @param e - The movement.
   */
  function handleMouseMove(e: React.MouseEvent<HTMLCanvasElement>) {
    if (activeTab !== "trace" || !result) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const width = rect.width - PLOT_LEFT - PLOT_RIGHT;
    if (width <= 0) return;
    const d = dragRef.current;
    if (d) {
      const dx = (e.clientX - d.startX) / width;
      crosshairRef.current = null;
      const xRange = d.origXMax - d.origXMin;
      zoomRef.current.xMin = d.origXMin - dx * xRange;
      zoomRef.current.xMax = d.origXMax - dx * xRange;
      setTooltip(null);
      draw();
      return;
    }
    const fracX = (e.clientX - rect.left - PLOT_LEFT) / width;
    if (fracX < 0 || fracX > 1) {
      clearInteractionAndDraw();
      return;
    }
    const z = zoomRef.current;
    const first = result.time[0];
    const last = result.time.at(-1);
    if (first === undefined || last === undefined) return;
    const t0 = isNaN(z.xMin) ? first : z.xMin;
    const t1 = isNaN(z.xMax) ? last : z.xMax;
    const tAt = t0 + fracX * (t1 - t0);
    if (tAt < first || tAt > last) {
      clearInteractionAndDraw();
      return;
    }
    // Use the selected display sample for both the raw step and all values.
    const position = displayPositionAtTime(result, tAt);
    const sampleTime = at(result.time, position);
    const step = rawStepAtTime(result, sampleTime);
    const vals = Object.entries(result.states).map(([name, values]) =>
      `${name}=${position in values ? measuredText(at(values, position), 2) : "unavailable"}`,
    ).join(" ");
    crosshairRef.current = e.clientX - rect.left;
    setTooltip({
      place: besidePointer(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height),
      text: `t=${sampleTimeText(sampleTime, result.dt)} step=${step} ${vals}`,
    });
    draw();
  }

  /** End a pan. */
  function handleMouseUp() { dragRef.current = null; }
  /** Discard pointer state whenever its coordinate system changes. */
  const clearInteraction = useCallback(() => {
    dragRef.current = null;
    crosshairRef.current = null;
    setTooltip(null);
  }, []);

  /** Remove the old reading from both the DOM and canvas. */
  function clearInteractionAndDraw() {
    clearInteraction();
    draw();
  }

  /** Return the trace to the whole run. */
  function resetZoom() {
    zoomRef.current = { xMin: NaN, xMax: NaN, yMin: NaN, yMax: NaN };
    clearInteractionAndDraw();
  }

  // Reset zoom when result changes
  useEffect(() => {
    zoomRef.current = { xMin: NaN, xMax: NaN, yMin: NaN, yMax: NaN };
  }, [result]);

  useEffect(clearInteraction, [clearInteraction, result, activeTab]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;
    const rect = container.getBoundingClientRect();
    const prepared = preparePlotCanvas(
      canvas,
      Math.floor(rect.width),
      Math.floor(rect.height),
      window.devicePixelRatio || 1,
    );
    // Which view is drawn decides what the canvas says to a screen reader.
    const drewTrace = ((): boolean => {
    if (prepared === null) {
      // An old bitmap would still expose the previous time axis in the smaller panel.
      canvas.width = 0;
      canvas.height = 0;
      canvas.style.width = "100%";
      canvas.style.height = "100%";
      return false;
    }
    const { ctx, frame } = prepared;

    // Each view is a function in `../plots`; this chooses one. A view with no
    // result of its own draws nothing and shows its empty state instead: it
    // used to fall through to the trace, so a selected bifurcation, STA or
    // network tab showed the membrane trace as if it were its result.
    if (emptyGuidance !== null) return false;
    if (activeTab === "fi-curve" && fiResult) {
      drawFICurveView(ctx, frame, fiResult);
      return false;
    }

    if (activeTab === "bifurcation" && bifResult) {
      drawBifurcationView(ctx, frame, bifResult);
      return false;
    }
    if (activeTab === "heatmap" && heatmapResult) {
      drawHeatmapView(ctx, frame, heatmapResult);
      return false;
    }
    if (activeTab === "sensitivity" && sensResult) {
      drawSensitivityView(ctx, frame, sensResult);
      return false;
    }
    if (activeTab === "precision" && precResult) {
      drawPrecisionView(ctx, frame, precResult);
      return false;
    }
    if (activeTab === "compare" && compareResult) {
      drawCompareView(ctx, frame, compareResult);
      return false;
    }
    if (activeTab === "freq" && freqResult) {
      drawFrequencyResponseView(ctx, frame, freqResult);
      return false;
    }
    if (activeTab === "sta" && staResult && staResult.time_ms.length > 0) {
      drawSpikeTriggeredAverageView(ctx, frame, staResult);
      return false;
    }
    if (activeTab === "characterize" && charResult) {
      drawCharacterizeView(ctx, frame, charResult);
      return false;
    }
    if (activeTab === "multi" && multiResults && multiResults.length > 0) {
      drawMultiModelView(ctx, frame, multiResults);
      return false;
    }
    if (activeTab === "network" && networkResult) {
      drawNetworkView(ctx, frame, networkResult);
      return false;
    }

    // Only phase, ISI and the trace itself need a single-cell simulation.
    if (!result) {
      ctx.fillStyle = AXIS;
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Select a model and adjust parameters", frame.width / 2, frame.height / 2);
      return false;
    }

    if (activeTab === "phase" && Object.keys(result.states).length >= 2) {
      drawPhasePortraitView(ctx, frame, result, nullclineResult);
      return false;
    }
    if (activeTab === "isi" && result.stats.isi_histogram) {
      drawIsiHistogramView(ctx, frame, result);
      return false;
    }
    return drawTraceView(ctx, frame, result, {
      crosshair: crosshairRef.current,
      importedTrace,
      zoom: zoomRef.current,
    });
    })();
    // Hit testing follows the drawing, including the space its legend and spike raster need.
    // Leave wheel events to the scroll container until there is a time axis again.
    const inactive = prepared === null || (activeTab === "trace" && !drewTrace);
    canvas.style.pointerEvents = inactive ? "none" : "";
    if (inactive) clearInteraction();
    setTraceShown((shown) => (shown === drewTrace ? shown : drewTrace));
    // The render timing spec reads this mark: a new result's trace was drawn.
    if (drewTrace && markedResultRef.current !== result) {
      markedResultRef.current = result;
      markRender("trace-drawn");
    }
  }, [clearInteraction, result, activeTab, emptyGuidance, fiResult, bifResult, sensResult, precResult, heatmapResult, compareResult, nullclineResult, freqResult, staResult, charResult, multiResults, importedTrace, networkResult]);

  useEffect(draw, [draw]);

  /**
   * Listen on the canvas itself so that an accepted zoom can cancel the browser scroll.
   *
   * @param canvas - The drawing surface just mounted for these controls.
   * @returns Cleanup for this canvas and this run.
   */
  const watchCanvas = useCallback((canvas: HTMLCanvasElement) => {
    canvasRef.current = canvas;
    /**
     * Zoom the trace's time axis about the pointer.
     *
     * @param e - The wheel event.
     */
    function handleWheel(e: WheelEvent) {
      if (activeTab !== "trace" || !result || !e.deltaY) return;
      const rect = canvas.getBoundingClientRect();
      const width = rect.width - PLOT_LEFT - PLOT_RIGHT;
      const offset = e.clientX - rect.left - PLOT_LEFT;
      if (width <= 0 || offset < 0 || offset > width) return;
      const z = zoomRef.current;
      const time = result.time;
      const left = isNaN(z.xMin) ? time[0] : z.xMin;
      const right = isNaN(z.xMax) ? time.at(-1) : z.xMax;
      if (left === undefined || right === undefined || right <= left) return;
      const anchor = left + (right - left) * (offset / width);
      const factor = e.deltaY > 0 ? 1.2 : 0.8;
      const min = anchor + (left - anchor) * factor;
      const max = anchor + (right - anchor) * factor;
      if (!Number.isFinite(max - min) || max - min < result.dt) return;
      e.preventDefault();
      z.xMin = min;
      z.xMax = max;
      clearInteraction();
      draw();
    }
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => {
      canvas.removeEventListener("wheel", handleWheel);
      canvasRef.current = null;
    };
  }, [activeTab, clearInteraction, draw, result]);

  const resizedRef = useRef(draw);
  useEffect(() => {
    resizedRef.current = () => {
      clearInteraction();
      draw();
    };
  }, [clearInteraction, draw]);

  // The panel changes its size with the window, and with every notice that comes or goes above the workspace.
  const watchPanel = useCallback((panel: HTMLDivElement) => {
    containerRef.current = panel;
    const onResize = () => { resizedRef.current(); };
    const watch = new ResizeObserver(onResize);
    watch.observe(panel);
    window.addEventListener("resize", onResize);
    return () => {
      watch.disconnect();
      window.removeEventListener("resize", onResize);
    };
  }, []);

  return (
    <div style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column" }}>
      <h2 className="visually-hidden">{panelTitle(activeTab)}</h2>
      {emptyGuidance === null && (
        <div style={{ display: "flex", alignItems: "flex-start", gap: 10, padding: "4px 8px", borderBottom: "1px solid var(--border)" }}>
          <EvidenceSummaryStrip variant="row" items={[
            ...(analysisMetadata ? buildAnalysisEvidenceItems(analysisMetadata) : []),
            ...(simulationMetadata ? buildSimulationEvidenceItems(simulationMetadata) : []),
          ]} />
          <button
            type="button"
            aria-pressed={dataTableShown}
            onClick={() => { setDataTableShown((shown) => !shown); }}
            style={{
              fontSize: "var(--fs-body)", whiteSpace: "nowrap",
              background: "var(--bg-secondary)", color: "var(--text-secondary)",
              border: "1px solid var(--control-border)", borderRadius: 3, padding: "2px 8px", cursor: "pointer",
            }}
          >Data table</button>
        </div>
      )}
      {outdated && <OutdatedResultNotice key={activeTab} />}
      <div ref={watchPanel} style={{ flex: 1, minHeight: 0, position: "relative", overflow: "hidden" }}>
        {emptyGuidance !== null && (
          <div className="view-empty" role="status">
            <h3>{emptyGuidance.title}</h3>
            <p>{emptyGuidance.detail}</p>
            {emptyGuidance.action !== null && emptyGuidance.actionLabel !== null && (
              <button type="button" className="btn-simulate btn btn--primary"
                disabled={store.isSimulating}
                onClick={emptyActions[emptyGuidance.action]}>
                {emptyGuidance.actionLabel}
              </button>
            )}
          </div>
        )}
        {tooltip && (
          <div style={{
            position: "absolute", ...tooltip.place, zIndex: 1,
            background: "rgba(22,27,34,0.95)", color: "#e6edf3",
            padding: "2px 6px", borderRadius: 3, fontSize: "var(--fs-body)",
            fontFamily: "var(--font-mono)", pointerEvents: "none",
            border: "1px solid var(--border)",
          }}>{tooltip.text}</div>
        )}
        {emptyGuidance === null && dataTableShown && (
          <div style={{
            position: "absolute", right: 8, top: 8, zIndex: 2, maxWidth: "calc(100% - 16px)", maxHeight: "60%", overflow: "auto",
            background: "var(--bg-secondary)", border: "1px solid var(--border)", padding: 6, fontSize: "var(--fs-body)",
          }}>
            {viewDescription === null ? (
              <p style={{ margin: 0 }}>Nothing has run yet.</p>
            ) : (
              <table style={{ borderCollapse: "collapse" }}>
                <caption style={{ captionSide: "top", textAlign: "left" }}>{viewDescription.table.caption}</caption>
                <thead>
                  <tr>
                    {viewDescription.table.columns.map((column) => (
                      <th key={column} scope="col" style={{ textAlign: "left", padding: "1px 6px" }}>{column}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {viewDescription.table.rows.map((row, rowIndex) => (
                    <tr key={rowIndex}>
                      {row.map((value, columnIndex) => columnIndex === 0
                        ? <th key={columnIndex} scope="row" style={{ textAlign: "left", padding: "1px 6px" }}>{value}</th>
                        : <td key={columnIndex} style={{ padding: "1px 6px" }}>{value}</td>)}
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
            {contract !== null && <MetricContractNote contract={contract} />}
          </div>
        )}
        <canvas ref={watchCanvas}
          role="img"
          aria-label={emptyGuidance !== null
            ? emptyViewDescription(activeTab, emptyGuidance)
            : plotDescription(panelTitle(activeTab), result, traceShown, viewDescription?.sentence ?? null)}
          onClick={handleCanvasClick}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={clearInteractionAndDraw}
          onDoubleClick={resetZoom}
          style={{
            position: "absolute", top: 0, left: 0, width: "100%", height: "100%",
            cursor: activeTab === "heatmap" ? "crosshair" :
                    activeTab === "trace" ? "grab" : "default",
          }} />
      </div>
    </div>
  );
}

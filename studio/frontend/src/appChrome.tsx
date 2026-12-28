// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Small shared widgets of the Studio shell

/**
 * The small shared widgets the Studio shell is built from.
 *
 * They live here so the composition root owns layout and nothing else. Each is
 * presentational: none reads the store, and every one of them is told what to
 * show and what to do when clicked.
 */

import { useId } from "react";
import type { SimulateResponse } from "./api/types";
import { fullStateNames, fullTraceUnavailableReason } from "./simulationRaw";
import type { PanelCapabilityState } from "./capabilityShell";
import { publishedDocsUrl } from "./studioDocs";

/**
 * One action button, in one of three weights.
 *
 * The primary weight (filled with the accent) is for the one action a view is
 * built around, such as running the simulation; the outline weight is for the
 * other actions that compute something; the ghost weight is for import,
 * export and reset. The header used to paint every action its own colour,
 * which made eleven equally loud buttons with no order among them.
 *
 * @param props - The button's label, what to do when it is clicked, its
 *   weight (`outline` or `ghost`, primary otherwise), and its optional title,
 *   disabled state, description and test handle.
 * @returns The button.
 */
export function Btn({
  label,
  onClick,
  disabled,
  outline,
  ghost,
  title,
  describedBy,
  testId,
}: {
  label: string;
  onClick: () => void;
  disabled?: boolean;
  outline?: boolean;
  ghost?: boolean;
  title?: string;
  /** Identifier of a description shown beside the button. */
  describedBy?: string;
  /** Stable handle for browser tests; several buttons share a label. */
  testId?: string;
}) {
  const weight = ghost === true ? "btn--ghost" : outline === true ? "btn--outline" : "btn--primary";
  return (
    <button
      type="button"
      className={`btn-simulate btn ${weight}`}
      onClick={onClick}
      disabled={disabled}
      title={title}
      aria-describedby={describedBy}
      data-testid={testId}
    >
      {label}
    </button>
  );
}

/** The two data files offered by the current view. */
interface DataDownloadsProps {
  /** Simulation the files describe, absent for an old result or a frequency response. */
  run: SimulateResponse | null;
  /** Whether the current view has to wait for a result before saving. */
  disabled: boolean;
  /** Identify the source when an analysis occupies the plot. */
  showTraceSource: boolean;
  /** Download the response with its metadata. */
  saveJson: () => void;
  /** Download the numeric samples. */
  saveCsv: () => void;
  /** What JSON holds in this view. */
  jsonTitle: string;
  /** What CSV holds in this view. */
  csvTitle: string;
}

/**
 * Distinguish an unavailable file from a usable table that leaves out state.
 *
 * @param run - The simulation to save, if any.
 * @param omission - The service's reason for withholding full-resolution samples.
 * @returns Guidance for the current download, empty when there is no known limitation.
 */
function traceDownloadNote(run: SimulateResponse | null, omission: string | null): string {
  if (omission !== null) {
    return "CSV needs full-resolution samples. Choose CSV to see why the service omitted them, or save JSON.";
  }
  if (run?.state_layout?.complete === false) {
    const columns = fullStateNames(run).length === 0
      ? "CSV contains only time and input current."
      : "CSV includes the recorded scalar traces.";
    const detail = run.raw?.vector_snapshots_only.length
      ? "JSON keeps only the initial and final snapshots for some vectors. Try a shorter run."
      : "See JSON for details.";
    return `The state record is incomplete. ${columns} ${detail}`;
  }
  if (Object.keys(run?.raw?.vector_states ?? {}).length > 0) {
    return "Download JSON to keep the vector traces. CSV includes only scalar columns.";
  }
  return "";
}

/**
 * Explain the limits of the files before the reader chooses a format.
 *
 * @param props - The data controls for this view and the run behind them.
 * @returns Both buttons and their shared live description.
 */
export function DataDownloads({ run, disabled, showTraceSource, saveJson, saveCsv, jsonTitle, csvTitle }: DataDownloadsProps) {
  const id = useId();
  const omission = run === null ? null : fullTraceUnavailableReason(run);
  // The visible description takes precedence over the tooltip for a screen reader.
  const limits = traceDownloadNote(run, omission);
  const note = limits && showTraceSource ? `These controls refer to the run on the Trace tab. ${limits}` : limits;
  const describedBy = note ? id : undefined;
  return (
    <>
      <Btn label="JSON" onClick={saveJson} disabled={disabled} ghost title={jsonTitle} describedBy={describedBy} />
      <Btn label="CSV" onClick={saveCsv} disabled={disabled} ghost
        title={omission ?? csvTitle} describedBy={describedBy} />
      <span id={id} role="status" aria-atomic="true" style={note ? {
        order: 1, flexBasis: "100%", paddingLeft: 8, borderLeft: "2px solid var(--warning)",
        color: "var(--text-primary)", fontSize: "var(--fs-body)",
      } : { position: "absolute" }}>{note}</span>
    </>
  );
}

/**
 * What a panel shows instead of itself when its capability is unavailable.
 *
 * It names the capability, its status, the server's message and the
 * requirements that were not met -- rather than an empty panel, which reads as
 * a broken build rather than a deployment that is missing something.
 *
 * @param props - The panel's capability state.
 * @returns The blocked panel.
 */
export function CapabilityUnavailable({ state }: { state: PanelCapabilityState }) {
  return (
    <div className="capability-blocked-panel">
      <div className="capability-blocked-title">{state.title}</div>
      <div className="capability-blocked-status">{state.status}</div>
      <p>{state.message}</p>
      {state.requirements.length > 0 && (
        <ul>
          {state.requirements.map((requirement) => (
            <li key={requirement}>{requirement}</li>
          ))}
        </ul>
      )}
      <div className="capability-blocked-meta">
        {state.evidence.length > 0 && <span>Evidence: {state.evidence.join(", ")}</span>}
        {state.docsPath && (
          <a href={publishedDocsUrl(state.docsPath)} target="_blank" rel="noreferrer">
            {state.title} documentation (opens in a new tab)
          </a>
        )}
      </div>
    </div>
  );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio guided default-flow panel
import { useState } from "react";

import type { GuidedRunController } from "../guidedRunController";
import type { GuidedFlowState, GuidedFlowStepStatus } from "../guidedFlowState";

/** The guided flow's controller and the state it is in. */
export interface GuidedFlowPanelProps {
  controller?: GuidedRunController;
  state: GuidedFlowState;
  workspaceBusy?: boolean;
}

const STATUS_LABEL: Record<GuidedFlowStepStatus, string> = {
  completed: "done",
  skipped: "skipped",
  not_applicable: "not applicable",
  unsupported: "unsupported",
  failed: "failed",
  current: "next",
  available: "ready",
  blocked: "blocked",
};

const STATUS_COLOR: Record<GuidedFlowStepStatus, string> = {
  completed: "#7bc67b",
  skipped: "var(--text-muted)",
  not_applicable: "var(--text-muted)",
  unsupported: "#c98a8a",
  failed: "#e0a060",
  current: "#7bb4ff",
  available: "var(--text-secondary)",
  blocked: "#c98a8a",
};

/**
 * What a step's status column says.
 *
 * @param status - The step's status.
 * @param reason - Why, when the status has a reason.
 * @returns The label, followed by the reason when there is one.
 */
function statusText(status: GuidedFlowStepStatus, reason: string | null): string {
  return reason === null ? STATUS_LABEL[status] : `${STATUS_LABEL[status]}: ${reason}`;
}

/**
 * The guided operator run, one step at a time.
 *
 * @param props - The controller and the current state.
 * @returns The panel.
 */
export default function GuidedFlowPanel({ controller, state, workspaceBusy = false }: GuidedFlowPanelProps) {
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionRunning, setActionRunning] = useState(false);
  const actionDisabled = controller === undefined
    || actionRunning
    || workspaceBusy
    || controller.nextActionKey === "blocked"
    || controller.nextActionKey === "complete";
  const completedEvidence = controller?.completedEvidence ?? [];
  const runNextStep = async () => {
    if (controller === undefined || actionDisabled) return;
    setActionRunning(true);
    setActionError(null);
    const result = await controller.runNextStep();
    setActionRunning(false);
    if (!result.ok) {
      setActionError(result.error ?? "Guided run action failed");
    }
  };

  return (
    <div
      className="guided-flow-panel"
      aria-label="Guided flow"
      style={{
        padding: 8,
        background: "var(--bg-secondary)",
        borderRadius: 4,
        fontSize: "var(--fs-body)",
        color: "var(--text-secondary)",
      }}
    >
      <div
        className="guided-flow-header"
        style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}
      >
        <span>Guided flow</span>
        <span aria-label="Guided flow progress">
          {state.completedCount}/{state.totalCount}
          {state.skippedCount > 0 ? ` (${state.skippedCount} skipped)` : ""}
        </span>
      </div>
      {controller !== undefined && (
        <div className="guided-run-controller" style={{ marginBottom: 8 }}>
          <button
            aria-label="Run next guided step"
            aria-busy={actionRunning || workspaceBusy}
            disabled={actionDisabled}
            onClick={() => { void runNextStep(); }}
            style={{
              background: actionDisabled ? "var(--bg-tertiary)" : "var(--accent)",
              border: "1px solid var(--control-border)",
              color: actionDisabled ? "var(--text-muted)" : "var(--bg-primary)",
              cursor: actionDisabled ? "not-allowed" : "pointer",
              fontSize: "var(--fs-body)",
              padding: "2px 6px",
              width: "100%",
            }}
            type="button"
          >
            {actionRunning ? "Running" : `Run next step: ${controller.nextActionLabel}`}
          </button>
          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4 }}>
            <span>{controller.exportReady ? "Evidence ready" : "Evidence pending"}</span>
            <span>{completedEvidence.length} completed</span>
          </div>
          {completedEvidence.length > 0 && (
            <div title={completedEvidence.join(", ")}>
              Completed evidence: {completedEvidence.join(", ")}
            </div>
          )}
          {controller.blockerReason !== null && (
            <div style={{ color: "#c98a8a" }}>{controller.blockerReason}</div>
          )}
          {actionError !== null && <div style={{ color: "#c98a8a" }}>{actionError}</div>}
        </div>
      )}
      <ol style={{ listStyle: "none", margin: 0, padding: 0 }}>
        {state.steps.map((step) => (
          <li
            key={step.key}
            data-step={step.key}
            data-status={step.status}
            aria-current={step.key === state.currentStepKey ? "step" : undefined}
            style={{
              display: "flex",
              justifyContent: "space-between",
              gap: 8,
              padding: "2px 0",
              fontWeight: step.key === state.currentStepKey ? 600 : 400,
            }}
          >
            <span>
              {step.title}
              {step.optional ? " (optional)" : ""}
            </span>
            <span style={{ color: STATUS_COLOR[step.status] }} title={step.reason ?? ""}>
              {statusText(step.status, step.reason)}
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio operator workbench state

/**
 * The operator's cards: what the Studio thinks needs doing next.
 *
 * Each card is derived from the store rather than stored, so the workbench
 * cannot disagree with the panels it summarises. A card's status is taken from
 * the guided flow's own step where there is one, which is what keeps the
 * workbench and the guided run from telling the reader different things.
 */
import { formatReading } from "./plotAccessibility";
import { countText } from "./countText";
import type { SimulateResponse, StudioOperatorStatus } from "./api/client";
import type { GuidedFlowState, GuidedFlowStepKey, GuidedFlowStepStatus } from "./guidedFlowState";

/** Which card. */
export type OperatorWorkbenchCardKey =
  | "workspace"
  | "model"
  | "simulation"
  | "evidence"
  | "compile"
  | "export";

/** What a card is asking of the reader. */
export type OperatorWorkbenchCardStatus = "ready" | "active" | "warning" | "blocked";
/** Which surface an evidence export is about. */
export type OperatorWorkbenchEvidenceTarget = "project" | "compile" | "synthesis";

/** Everything the cards are derived from. */
export interface OperatorWorkbenchInputs {
  sourceMode: "model" | "ode";
  selectedModelName: string;
  modelCount: number;
  projectName: string | null;
  serverProjectCount: number;
  savedSessionCount: number;
  simulationResult: SimulateResponse | null;
  isSimulating: boolean;
  /** What the current run is; see the store's `busyWith`. */
  busyWith: string;
  progressMessage: string;
  operatorStatus: StudioOperatorStatus | null;
  guidedFlow: GuidedFlowState;
  compileComplete: boolean;
  compileEvidenceAvailable: boolean;
  compileBundleExported: boolean;
  synthesisComplete: boolean;
  synthesisBundleExported: boolean;
  projectBundleExported: boolean;
}

/** One card: what it is, where it stands, and what its button does. */
export interface OperatorWorkbenchCard {
  action: string;
  detail: string;
  key: OperatorWorkbenchCardKey;
  status: OperatorWorkbenchCardStatus;
  title: string;
  value: string;
}

/** The whole workbench, derived from the store. */
export interface OperatorWorkbenchState {
  cards: OperatorWorkbenchCard[];
  evidenceActionEnabled: boolean;
  evidenceExportTarget: OperatorWorkbenchEvidenceTarget | null;
  headline: string;
  subhead: string;
}

/** The word shown for each guided-flow step status. */
const STEP_STATUS_LABELS: Record<GuidedFlowStepStatus, string> = {
  available: "ready",
  blocked: "blocked",
  completed: "done",
  current: "next",
  failed: "failed",
  not_applicable: "not applicable",
  skipped: "skipped",
  unsupported: "unsupported",
};

/**
 * Build the first-screen operator summary from existing Studio state.
 *
 * The workbench does not introduce new authority or hidden checks. It only
 * aggregates already-loaded store values, operator status, and guided-flow
 * evidence into compact cards that can be rendered before the detailed panels.
 *
 * @param inputs - The store values the cards are derived from.
 * @returns The workbench.
 */
export function buildOperatorWorkbenchState(
  inputs: OperatorWorkbenchInputs,
): OperatorWorkbenchState {
  const currentStep = currentGuidedStep(inputs.guidedFlow);
  const exportTarget = selectedEvidenceTarget(inputs);
  return {
    cards: [
      workspaceCard(inputs),
      modelCard(inputs),
      simulationCard(inputs),
      evidenceCard(inputs),
      compileCard(inputs),
      exportCard(inputs),
    ],
    evidenceActionEnabled: exportTarget !== null,
    evidenceExportTarget: exportTarget,
    headline: guidedHeadline(inputs.guidedFlow, currentStep),
    subhead: `${inputs.guidedFlow.completedCount}/${inputs.guidedFlow.totalCount} lifecycle steps complete`
      + (inputs.guidedFlow.skippedCount > 0 ? `, ${inputs.guidedFlow.skippedCount} skipped` : ""),
  };
}

/**
 * The workspace card: whether there is somewhere to save work.
 *
 * @param inputs - What the cards are derived from.
 * @returns The card.
 */
function workspaceCard(inputs: OperatorWorkbenchInputs): OperatorWorkbenchCard {
  const projectName = inputs.projectName;
  const hasProject = projectName !== null;
  return {
    action: hasProject ? "Open projects" : "Save project",
    detail: `${inputs.serverProjectCount} server projects, ${inputs.savedSessionCount} local sessions`,
    key: "workspace",
    status: hasProject ? "ready" : "warning",
    title: "Workspace",
    value: hasProject ? projectName : "Unsaved",
  };
}

/**
 * The model card: whether something has been chosen to run.
 *
 * @param inputs - What the cards are derived from.
 * @returns The card.
 */
function modelCard(inputs: OperatorWorkbenchInputs): OperatorWorkbenchCard {
  if (inputs.sourceMode === "ode") {
    return {
      action: "Edit equations",
      detail: `${inputs.modelCount} catalogue models remain available`,
      key: "model",
      status: "ready",
      title: "Design source",
      value: "ODE mode",
    };
  }
  return {
    action: "Browse models",
    detail: `${inputs.modelCount} catalogue models loaded`,
    key: "model",
    status: inputs.selectedModelName.length > 0 ? "ready" : "blocked",
    title: "Design source",
    value: inputs.selectedModelName.length > 0 ? inputs.selectedModelName : "No model selected",
  };
}

/**
 * The simulation card: whether a run has produced anything.
 *
 * @param inputs - What the cards are derived from.
 * @returns The card.
 */
function simulationCard(inputs: OperatorWorkbenchInputs): OperatorWorkbenchCard {
  if (inputs.isSimulating && inputs.busyWith === "Simulation") {
    return {
      action: "Inspect progress",
      detail: inputs.progressMessage.length > 0 ? inputs.progressMessage : "Simulation is running",
      key: "simulation",
      status: "active",
      title: "Simulation",
      value: "Running",
    };
  }
  if (inputs.isSimulating) {
    // Another run holds the Studio: a pipeline or an analysis is not a
    // simulation, and the card said "Simulation is running" for all of them.
    const running = inputs.busyWith.length > 0 ? inputs.busyWith : "Another run";
    return {
      action: "Inspect progress",
      detail: `${running} is running; a simulation can start when it ends`,
      key: "simulation",
      status: "warning",
      title: "Simulation",
      value: "Waiting",
    };
  }
  if (inputs.simulationResult === null) {
    return {
      action: "Run simulation",
      detail: "No path-free simulation metadata is loaded",
      key: "simulation",
      status: "blocked",
      title: "Simulation",
      value: "Not run",
    };
  }
  return {
    action: "Inspect trace",
    detail: `${countText(inputs.simulationResult.spike_count, "spike")}, ${formatReading(inputs.simulationResult.stats.rate_hz)} Hz`,
    key: "simulation",
    status: "ready",
    title: "Simulation",
    value: inputs.simulationResult.run_metadata.status,
  };
}

/**
 * The evidence card: what is gathered and what it is about.
 *
 * @param inputs - What the cards are derived from.
 * @returns The card.
 */
function evidenceCard(inputs: OperatorWorkbenchInputs): OperatorWorkbenchCard {
  if (inputs.operatorStatus === null) {
    return {
      action: "Load status",
      detail: "Operator status has not loaded yet",
      key: "evidence",
      status: "warning",
      title: "Evidence health",
      value: "Unknown",
    };
  }
  if (!inputs.operatorStatus.audit.healthy || inputs.operatorStatus.capabilities.unavailable_count > 0) {
    return {
      action: "Open admin",
      detail: `${inputs.operatorStatus.capabilities.unavailable_count} unavailable capabilities, audit healthy=${inputs.operatorStatus.audit.healthy}`,
      key: "evidence",
      status: "warning",
      title: "Evidence health",
      value: inputs.operatorStatus.deployment_profile,
    };
  }
  return {
    action: "Open admin",
    detail: `${inputs.operatorStatus.capabilities.healthy_count}/${inputs.operatorStatus.capabilities.total_count} capabilities healthy`,
    key: "evidence",
    status: "ready",
    title: "Evidence health",
    value: inputs.operatorStatus.deployment_profile,
  };
}

/**
 * The compile card: whether the design has reached RTL.
 *
 * @param inputs - What the cards are derived from.
 * @returns The card.
 */
function compileCard(inputs: OperatorWorkbenchInputs): OperatorWorkbenchCard {
  const compileStep = guidedStep(inputs.guidedFlow, "compile");
  const synthStep = guidedStep(inputs.guidedFlow, "synthesise");
  if (inputs.synthesisComplete) {
    return {
      action: "Open synthesis",
      detail: "Compile and synthesis evidence are available",
      key: "compile",
      status: "ready",
      title: "Hardware path",
      value: "Synthesised",
    };
  }
  if (inputs.compileComplete) {
    return {
      action: "Open synthesis",
      detail: stepDetail(synthStep),
      key: "compile",
      status: statusFromStep(synthStep),
      title: "Hardware path",
      value: "Compiled",
    };
  }
  return {
    action: "Open compiler",
    detail: stepDetail(compileStep),
    key: "compile",
    status: statusFromStep(compileStep),
    title: "Hardware path",
    value: STEP_STATUS_LABELS[compileStep?.status ?? "blocked"],
  };
}

/**
 * The export card: whether the evidence has been sealed.
 *
 * @param inputs - What the cards are derived from.
 * @returns The card.
 */
function exportCard(inputs: OperatorWorkbenchInputs): OperatorWorkbenchCard {
  const exportTarget = selectedEvidenceTarget(inputs);
  if (exportTarget === null) {
    return {
      action: "Save project first",
      detail: "Save a project before exporting project evidence",
      key: "export",
      status: "blocked",
      title: "Export",
      value: "Not available",
    };
  }
  const exported = bundleExported(inputs, exportTarget);
  const label = evidenceTargetLabel(exportTarget);
  if (exported) {
    return {
      action: `Open ${label} bundle`,
      detail: `${label} evidence bundle is ready for artefact download`,
      key: "export",
      status: "ready",
      title: "Export",
      value: "Bundle ready",
    };
  }
  return {
    action: `Export ${label} bundle`,
    detail: evidenceTargetDetail(exportTarget, guidedStep(inputs.guidedFlow, "export")),
    key: "export",
    status: "ready",
    title: "Export",
    value: `${label} scope`,
  };
}

/**
 * Which surface the evidence card is about.
 *
 * @param inputs - What the cards are derived from.
 * @returns The target.
 */
function selectedEvidenceTarget(
  inputs: OperatorWorkbenchInputs,
): OperatorWorkbenchEvidenceTarget | null {
  if (inputs.synthesisComplete) {
    return "synthesis";
  }
  if (inputs.compileEvidenceAvailable) {
    return "compile";
  }
  if (inputs.projectName !== null) {
    return "project";
  }
  return null;
}

/**
 * Whether a bundle has been exported for one surface.
 *
 * @param inputs - What the cards are derived from.
 * @param target - The surface.
 * @returns Whether it has.
 */
function bundleExported(
  inputs: OperatorWorkbenchInputs,
  target: OperatorWorkbenchEvidenceTarget,
): boolean {
  switch (target) {
    case "compile":
      return inputs.compileBundleExported;
    case "project":
      return inputs.projectBundleExported;
    case "synthesis":
      return inputs.synthesisBundleExported;
  }
}

/**
 * The word shown for an evidence target.
 *
 * @param target - The surface.
 * @returns The label.
 */
function evidenceTargetLabel(target: OperatorWorkbenchEvidenceTarget): string {
  switch (target) {
    case "compile":
      return "compile";
    case "project":
      return "project";
    case "synthesis":
      return "synthesis";
  }
}

/**
 * The sentence shown under the evidence card.
 *
 * @param target - The surface.
 * @param exportStep - The guided step for exporting, if there is one.
 * @returns The sentence.
 */
function evidenceTargetDetail(
  target: OperatorWorkbenchEvidenceTarget,
  exportStep: GuidedFlowState["steps"][number] | null,
): string {
  switch (target) {
    case "compile":
      return "Bundle compiler replay information and an audit excerpt";
    case "project":
      return stepDetail(exportStep);
    case "synthesis":
      return "Bundle the latest synthesis job, audit excerpt, and hardware artefacts";
  }
}

/**
 * The guided step to act on next, if there is one.
 *
 * @param state - The guided flow's state.
 * @returns The step, including a failed one offered as a retry, or `null`.
 */
function currentGuidedStep(
  state: GuidedFlowState,
): { key: GuidedFlowStepKey; status: GuidedFlowStepStatus; title: string } | null {
  const step = state.steps.find((candidate) => candidate.key === state.currentStepKey);
  return step === undefined ? null : { key: step.key, status: step.status, title: step.title };
}

/**
 * The workbench headline: what to do next, or why nothing can be done.
 *
 * With nothing to act on, either a step this deployment cannot perform is
 * holding the workflow -- saying "complete" would then be false -- or every
 * step that applies is done or was skipped: the first step that is neither
 * would otherwise be current or failed.
 *
 * @param state - The guided flow's state.
 * @param currentStep - The step to act on next, if any.
 * @returns The headline.
 */
function guidedHeadline(
  state: GuidedFlowState,
  currentStep: ReturnType<typeof currentGuidedStep>,
): string {
  if (currentStep !== null) {
    return currentStep.status === "failed"
      ? `Retry: ${currentStep.title}`
      : `Next: ${currentStep.title}`;
  }
  const unsupported = state.steps.find((step) => step.status === "unsupported");
  return unsupported === undefined
    ? "Workflow complete"
    : `Blocked: ${unsupported.title} is unsupported here`;
}

/**
 * One guided step by name, if the flow has it.
 *
 * @param state - The guided flow's state.
 * @param key - The step's name.
 * @returns The step, or `null`.
 */
function guidedStep(
  state: GuidedFlowState,
  key: GuidedFlowStepKey,
): GuidedFlowState["steps"][number] | null {
  return state.steps.find((candidate) => candidate.key === key) ?? null;
}

/**
 * A card's status, taken from its guided step.
 *
 * Deriving it keeps the workbench and the guided run from telling the reader
 * different things about the same work.
 *
 * @param step - The step, if there is one.
 * @returns The status.
 */
function statusFromStep(
  step: GuidedFlowState["steps"][number] | null,
): OperatorWorkbenchCardStatus {
  if (step === null) {
    return "blocked";
  }
  switch (step.status) {
    case "completed":
    case "available":
    case "current":
    case "skipped":
    case "not_applicable":
      return "ready";
    case "failed":
      return "warning";
    case "blocked":
    case "unsupported":
      return "blocked";
  }
}

/**
 * The sentence shown for a guided step.
 *
 * @param step - The step, if there is one.
 * @returns The sentence.
 */
function stepDetail(step: GuidedFlowState["steps"][number] | null): string {
  if (step === null) {
    return "Workflow step is not registered";
  }
  return step.reason ?? `${step.title} is ${STEP_STATUS_LABELS[step.status]}`;
}

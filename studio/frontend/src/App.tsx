// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

import { precisionFormat } from "./studioSimulationConfig";
import { studioExperimentKey } from "./studioExperimentKey";
import { studioSimulationConfigInput } from "./studioSimulationConfigInput";
import { hasCosimParity } from "./cosimVerdict";
import RefusedProjectEdit from "./components/RefusedProjectEdit";
import { useEffect, useState } from "react";
import { currentStudioBundle, studioBundleIsCurrent } from "./studioBundleContext";
import { compileEvidenceRequest } from "./compileEvidenceRequest";
import { applyStudioPanelAnalysisPatch } from "./studioPanelAnalysisPatch";
import { useStudioStore } from "./stores/studio";
import type { ViewTab } from "./stores/studio";
import { panelCapabilityState } from "./capabilityShell";
import type { PanelKey } from "./capabilityShell";
import type { AnalysisJobKind } from "./api/client";
import { useStudioAnalysisJobIntegration } from "./useStudioAnalysisJobIntegration";
import AnalysisJobControl from "./components/AnalysisJobControl";
import { useEvidenceCartSession } from "./useEvidenceCartSession";
import EvidenceCartStrip from "./components/EvidenceCartStrip";
import DevelopmentPreviewBanner from "./components/DevelopmentPreviewBanner";
import TemplateLibrary from "./components/TemplateLibrary";
import CandidatePanel from "./components/CandidatePanel";
import EquationEditor from "./components/EquationEditor";
import FitPanel from "./components/FitPanel";
import ReviewPanel from "./components/ReviewPanel";
import ParameterSliders from "./components/ParameterSliders";
import SimulationPlot from "./components/SimulationPlot";
import ModelInfo from "./components/ModelInfo";
import ModelDocViewer from "./components/ModelDocViewer";
import BackendMatrix from "./components/BackendMatrix";
import DclsPanel from "./components/DclsPanel";
import SpikeStats from "./components/SpikeStats";
import ModelBrowser from "./components/ModelBrowser";
import VerilogPreview from "./components/VerilogPreview";
import MultiModelPicker from "./components/MultiModelPicker";
import ModelComparison from "./components/ModelComparison";
import NetworkControls from "./components/NetworkControls";
import ComparePanel from "./components/ComparePanel";
import KeyboardHelp from "./components/KeyboardHelp";
import StatusBar from "./components/StatusBar";
import CompilerInspector from "./components/CompilerInspector";
import SynthesisDashboard from "./components/SynthesisDashboard";
import TrainingMonitor from "./components/TrainingMonitor";
import RecordingsPanel from "./components/RecordingsPanel";
import NetworkCanvas from "./components/NetworkCanvas";
import OnboardingOverlay, { STUDIO_TITLE_ID } from "./components/OnboardingOverlay";
import CapabilityStrip from "./components/CapabilityStrip";
import AdminPanel from "./components/AdminPanel";
import AuthControl from "./components/AuthControl";
import ProjectEvidenceStrip from "./components/ProjectEvidenceStrip";
import GuidedFlowPanel from "./components/GuidedFlowPanel";
import OperatorWorkbenchPanel from "./components/OperatorWorkbenchPanel";
import StudioReadinessPanel from "./components/StudioReadinessPanel";
import { buildProjectEvidenceModel } from "./projectEvidence";
import { computeGuidedFlowState } from "./guidedFlowState";
import type { GuidedFlowCapabilityMap, GuidedFlowInputs } from "./guidedFlowState";
import { buildGuidedRunController } from "./guidedRunController";
import { currentStudioStageFailure } from "./stores/studioStageFailure";
import { buildOperatorWorkbenchState } from "./operatorWorkbenchState";
import type { OperatorWorkbenchEvidenceTarget } from "./operatorWorkbenchState";
import { buildStudioReadinessModel } from "./studioReadiness";
import {
  studioGuidedFlowInputs,
  studioSynthesisComplete,
} from "./studioGuidedFlowInputs";
import { Btn, CapabilityUnavailable } from "./appChrome";
import ViewTabs from "./components/ViewTabs";
import TextPromptDialog from "./components/TextPromptDialog";
import HardwareCatalogueDialog from "./components/HardwareCatalogueDialog";
import {
  allowsCharacterShortcut, consumeSimulationShortcut, hasOpenModal, isWorkbenchShortcutTarget,
} from "./workbenchKeyboard";
import SessionStorageStatus from "./components/SessionStorageStatus";
import type { TextPromptRequest } from "./components/TextPromptDialog";
import { viewTabGroups, viewTabId, VIEW_PANEL_ID } from "./viewTabs";

/** A project-list control drawn as the text it replaced, but a real button. */
const projectListControl = {
  background: "transparent", border: "none", color: "var(--text-secondary)",
  cursor: "pointer", fontSize: "var(--fs-body)", padding: 0, textAlign: "left" as const,
};

/**
 * The Studio itself: every panel, the toolbar above them, and the wiring that
 * connects them to the store.
 *
 * This is a composition root. It reads the store, decides which panel is
 * showing and whether each is available, and hands every panel what it needs.
 * The decisions it makes are its own -- which tab is active, whether a control
 * is disabled -- and everything else is delegated: state to the store, policy
 * to the modules that own it, presentation to the components.
 *
 * A promise-returning action passed to `onClick` is wrapped rather than passed
 * directly. React ignores what a handler returns, so an unwrapped one would
 * make a rejected action an unhandled rejection with nothing naming which
 * button caused it.
 *
 * @returns The Studio.
 */
export default function App() {
  const [guidedTrainingSkipped, setGuidedTrainingSkipped] = useState(false);
  const [textPrompt, setTextPrompt] = useState<TextPromptRequest | null>(null);
  const [textPromptKey, setTextPromptKey] = useState(0);
  const [hardwareCatalogueOpen, setHardwareCatalogueOpen] = useState(false);
  const [recordingsOpen, setRecordingsOpen] = useState(false);
  const evidenceSession = useEvidenceCartSession();
  const s = useStudioStore();
  const frequencyView = s.activeTab === "freq";
  const characterisationView = s.activeTab === "characterize";
  const canExportSvg = !frequencyView && (characterisationView
    ? s.charResult !== null && !s.isSimulating
    : s.result !== null);
  const canExportData = frequencyView ? s.freqResult !== null : s.result !== null;
  const { loadCapabilities, loadAuditStatus, loadAuthSession, loadOperatorStatus, loadPresets } = s;
  const { applyShareLink } = s;
  const modelCount = s.models.length;
  const vars = s.result ? Object.keys(s.result.states) : [];
  const hasPhase = vars.length >= 2;
  const hasISI = s.result?.stats.isi_histogram != null;
  const paramKeys = Object.keys(s.sourceMode === "model" ? s.modelParams : s.odeParams);
  const pattern = s.result?.pattern;
  const panelState = (panelKey: PanelKey) => panelCapabilityState(s.capabilities, panelKey);
  const standaloneRecordings = window.self === window.top;
  const activePanelState = panelState(s.activeTab);
  const panelUnavailable = (panelKey: PanelKey) => !panelState(panelKey).available;
  const analysisKind: AnalysisJobKind = s.activeTab === "bifurcation" ? "bifurcation" : s.activeTab === "heatmap" ? "heatmap" : s.activeTab === "sensitivity" ? "sensitivity" : "fi_curve";
  const analysisPanel: PanelKey = analysisKind === "fi_curve" ? "fi-curve" : analysisKind;
  const simulation = studioSimulationConfigInput(s);
  const showCode = s.activeTab === "code" && s.codeExperimentKey === studioExperimentKey(simulation);
  const analysisJob = useStudioAnalysisJobIntegration({
    simulation, analysis: analysisKind, sweepParam: s.sweepParam, sweepParamY: s.sweepParamY,
  }, { disabled: s.isSimulating, capabilityEnabled: !panelUnavailable(analysisPanel),
    applyPatch: (patch) => { applyStudioPanelAnalysisPatch(patch, useStudioStore.getState, useStudioStore.setState); } });

  const synthesisComplete = studioSynthesisComplete(s);
  const guidedFlowInputs: GuidedFlowInputs = studioGuidedFlowInputs(s, {
    evidenceExportSatisfied: evidenceSession.exportSatisfiesGuided,
    trainingSkipped: guidedTrainingSkipped,
  });
  const selectedCosimConfigured = s.sourceMode === "model"
    && (s.modelDetail?.compile_configuration?.cosim_integrators ?? [])
      .includes(s.modelIntegrator);
  const guidedFlowCapabilities: GuidedFlowCapabilityMap = {
    design: true,
    simulate: !panelUnavailable("trace"),
    analyse: !panelUnavailable("fi-curve"),
    train: !panelUnavailable("train"),
    compile: !panelUnavailable("verilog"),
    cosim: !panelUnavailable("verilog") && selectedCosimConfigured,
    synthesise: !panelUnavailable("synth"),
    export: true,
  };
  const guidedCapabilityMessages = {
    analyse: panelState("fi-curve").message,
    compile: panelState("verilog").message,
    cosim: selectedCosimConfigured
      ? panelState("verilog").message
      : "Bit-exact co-simulation is available only for euler or map integrators.",
    simulate: panelState("trace").message,
    synthesise: panelState("synth").message,
    train: panelState("train").message,
  };
  const guidedFlow = computeGuidedFlowState(
    guidedFlowInputs,
    guidedFlowCapabilities,
    guidedCapabilityMessages,
  );
  const studioReadiness = buildStudioReadinessModel(s.operatorStatus);
  const compileBundleExported = studioBundleIsCurrent("compile", s);
  const projectEvidenceBundle = currentStudioBundle("project", s);
  const projectBundleExported = projectEvidenceBundle !== null;
  const synthesisBundleExported = studioBundleIsCurrent("synthesis", s);
  const operatorWorkbench = buildOperatorWorkbenchState({
    compileBundleExported,
    compileComplete: s.compileTraceability !== null,
    compileEvidenceAvailable: compileEvidenceRequest(s) !== null,
    guidedFlow,
    isSimulating: s.isSimulating,
    busyWith: s.busyWith,
    modelCount: s.models.length,
    operatorStatus: s.operatorStatus,
    progressMessage: s.progressMsg,
    projectBundleExported,
    projectName: s.projectSaveResult?.name ?? null,
    savedSessionCount: s.savedSessions.length,
    selectedModelName: s.selectedModelName,
    serverProjectCount: s.serverProjects.length,
    simulationResult: s.result,
    sourceMode: s.sourceMode,
    synthesisBundleExported,
    synthesisComplete,
  });
  const activatePanel = (panelKey: ViewTab) => {
    const capabilityState = panelState(panelKey);
    if (!capabilityState.available) return;
    setRecordingsOpen(false);
    s.setActiveTab(panelKey);
  };
  const exportProjectEvidenceBundle = () => {
    if (s.projectSaveResult === null) {
      return;
    }
    void s.createEvidenceBundleForSurface("project", {
      audit_limit: 100,
      analysis_results: [],
      command_replay: {
        method: "POST",
        note: `project ${s.projectSaveResult.name}`,
        request_sha256: s.projectSaveResult.project_sha256,
        route: "/api/project/save",
      },
      default_flow_attestations: [],
      default_flow_runs: [],
      include_audit: true,
      job_ids: [],
      model_scan_results: [],
      project_name: s.projectSaveResult.name,
      project_revision: s.projectSaveResult.revision,
      simulation_results: [],
      weight_restore_results: [],
      weight_restore_attach_results: [],
    });
  };
  const exportSynthesisEvidenceBundle = () => {
    const activeJobId = s.multiTargetResult === null
      ? s.latestSynthesisJobId
      : s.latestMultiTargetSynthesisJobId;
    if (activeJobId === null) {
      return;
    }
    void s.createEvidenceBundleForSurface("synthesis", {
      audit_limit: 100,
      analysis_results: [],
      command_replay: null,
      default_flow_attestations: [],
      default_flow_runs: [],
      include_audit: true,
      job_ids: [activeJobId],
      model_scan_results: [],
      project_name: null,
      simulation_results: [],
      weight_restore_results: [],
      weight_restore_attach_results: [],
    });
  };
  const operateWorkbenchEvidenceBundle = (target: OperatorWorkbenchEvidenceTarget) => {
    switch (target) {
      case "compile":
        if (compileBundleExported) {
          activatePanel(s.irResult === null ? "verilog" : "ir");
        } else {
          void s.exportCompileEvidenceBundle();
        }
        return;
      case "project":
        if (projectBundleExported) {
          activatePanel(s.sourceMode === "model" ? "trace" : "ir");
          return;
        }
        exportProjectEvidenceBundle();
        return;
      case "synthesis":
        if (synthesisBundleExported) {
          activatePanel("synth");
          return;
        }
        exportSynthesisEvidenceBundle();
        return;
    }
  };
  const guidedRun = buildGuidedRunController({
    capabilityMessages: guidedCapabilityMessages,
    exportReady: operatorWorkbench.evidenceActionEnabled || evidenceSession.cart.items.length > 0,
    flow: guidedFlow,
    compileConfigured: s.sourceMode === "ode" || s.modelDetail?.compile_configuration != null,
    cosimConfigured: selectedCosimConfigured,
    sourceMode: s.sourceMode,
  }, {
    exportEvidence: async () => {
      if (evidenceSession.cart.items.length > 0) {
        await evidenceSession.exportSessionCart();
        return;
      }
      if (operatorWorkbench.evidenceExportTarget === null) {
        throw new Error("No evidence export target is available.");
      }
      operateWorkbenchEvidenceBundle(operatorWorkbench.evidenceExportTarget);
    },
    runAnalysis: evidenceSession.runAnalysisIntoCart,
    runCompile: async () => {
      await s.runCompile();
      const failure = currentStudioStageFailure(useStudioStore.getState());
      if (failure?.stage === "compile") throw new Error(failure.message);
    },
    runCosim: async () => {
      await s.runCosim();
      const latest = useStudioStore.getState();
      if (!hasCosimParity(latest.cosimResult)) {
        throw new Error(latest.error ?? "RTL co-simulation did not produce bit-exact parity.");
      }
      if (latest.cosimResult.rtl.source_sha256 !== latest.compileTraceability?.output.rtl_sha256) {
        throw new Error("RTL co-simulation source does not match the current compiled artifact.");
      }
    },
    recordOutcome: (stage, failure) => {
      // A discarded reply leaves no result. Its absence must not become a
      // new failure on the replacement design when the controller settles.
      const current = useStudioStore.getState();
      if ((stage === "cosim" || stage === "synthesise") && s.compileTraceability !== current.compileTraceability) return;
      if (stage === "cosim" && s.current !== current.current) return;
      if (stage === "synthesise" && (s.cosimResult !== current.cosimResult || s.synthTarget !== current.synthTarget
        || s.synthTargetRevision !== current.synthTargetRevision)) return;
      s.recordStageOutcome(stage, failure);
    },
    runSimulation: evidenceSession.runSimulationIntoCart,
    runSynthesis: async () => {
      await s.runSynthesis();
      const latest = useStudioStore.getState();
      if (latest.sourceMode === "model") {
        const terminal = latest.synthResult?.silicon_terminal;
        if (terminal?.success !== true) {
          throw new Error(
            terminal?.place_and_route?.error
              ?? latest.error
              ?? "Selected RTL synthesis/PnR terminal did not complete.",
          );
        }
      } else if (latest.synthResult?.success !== true) {
        throw new Error(latest.synthResult?.error ?? latest.error ?? "Synthesis did not complete.");
      }
    },
    skipTraining: () => {
      setGuidedTrainingSkipped(true);
      // The controller awaits this step; there is nothing to await here, so the
      // promise is made explicitly rather than by marking the function `async`
      // and never using it.
      return Promise.resolve();
    },
  });
  /**
   * Open the text prompt for one request; each request starts with an empty field.
   *
   * @param request - What to ask for and what to do with the answer.
   */
  const askText = (request: TextPromptRequest) => {
    setTextPromptKey((key) => key + 1);
    setTextPrompt(request);
  };
  const promptSaveProject = () => {
    askText({
      title: "Save project", label: "Project name", confirmLabel: "Save",
      onSubmit: (name) => { void s.saveProjectToServer(name); },
    });
  };
  /**
   * Bring a left-panel section into view and put the keyboard there.
   *
   * @param id - The element to show and focus.
   */
  const focusSection = (id: string) => {
    const target = document.getElementById(id);
    target?.scrollIntoView({ block: "nearest" });
    target?.focus();
  };
  const refreshStudioReadiness = () => {
    void loadCapabilities();
    void loadOperatorStatus();
  };

  useEffect(() => {
    void loadCapabilities();
    void loadAuthSession().then(() => {
      void loadAuditStatus();
      void loadOperatorStatus();
    });
    void loadPresets();
  }, [loadAuditStatus, loadAuthSession, loadCapabilities, loadOperatorStatus, loadPresets]);

  // A share link is applied after the catalogue has loaded, because the link
  // names a model and the store has to be able to say whether this catalogue
  // holds it. Before this the Share button produced links that nothing read.
  useEffect(() => {
    if (modelCount === 0) return;
    void applyShareLink();
  }, [applyShareLink, modelCount]);

  // Keyboard shortcuts
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.defaultPrevented || hasOpenModal(document) || !isWorkbenchShortcutTarget(e.target)) return;
      if (!allowsCharacterShortcut(e)) return;
      if (consumeSimulationShortcut(e)) {
        if (!panelUnavailable("trace")) void s.runSimulation();
      }
      if (e.key === "1") activatePanel("trace");
      if (e.key === "2" && hasPhase) activatePanel("phase");
      if (e.key === "3") activatePanel("fi-curve");
      if (e.key === "4") activatePanel("bifurcation");
      if (e.key === "5") activatePanel("sensitivity");
    };
    window.addEventListener("keydown", handler);
    return () => { window.removeEventListener("keydown", handler); };
  });

  return (
    <div className="studio">
      <DevelopmentPreviewBanner
        deploymentProfile={s.operatorStatus?.deployment_profile ?? "development"}
      />
      <header className="header">
        <div className="header-row">
          <div className="header-logo">
            <div className="dot" aria-hidden="true" />
            {/* The first-run tour hands the keyboard here when it ends. */}
            <h1 id={STUDIO_TITLE_ID} tabIndex={-1}>SC-NeuroCore Studio</h1>
          </div>
          <CapabilityStrip />
          <div className="segmented" role="group" aria-label="Experiment source">
            <button type="button" className="segmented-option" aria-pressed={s.sourceMode === "model"}
              onClick={() => { s.setSourceMode("model"); }}>Models</button>
            <button type="button" className="segmented-option" aria-pressed={s.sourceMode === "ode"}
              onClick={() => { s.setSourceMode("ode"); }}>ODE</button>
          </div>
          {s.sourceMode === "ode" && <TemplateLibrary />}
          <div className="header-spacer" />
          {pattern && (
            <span className="header-stats" data-pattern={pattern.pattern}>
              {pattern.pattern}{s.result ? ` · ${s.result.stats.rate_hz} Hz` : ""}
            </span>
          )}
          <AuthControl />
          <button type="button" className="btn btn--ghost" onClick={() => { setHardwareCatalogueOpen(true); }}>
            Hardware catalogue
          </button>
        </div>

        <div className="header-row header-actions">
          <div className="toolbar-group" role="group" aria-label="Simulate">
            <Btn label={s.isSimulating ? "Running…" : "Run"} onClick={() => { void s.runSimulation(); }}
              disabled={s.isSimulating || panelUnavailable("trace")}
              title={panelState("trace").message} />
          </div>
          <div className="toolbar-group" role="group" aria-label="Analyse">
            {s.sourceMode === "model" && (
              <Btn label="Characterize" onClick={s.runCharacterize}
                disabled={s.isSimulating || panelUnavailable("characterize")}
                title={panelState("characterize").message} outline />
            )}
            <Btn label="Measure frequency response" onClick={() => { void s.runFreqResponse(); }}
              disabled={s.isSimulating || panelUnavailable("freq")}
              title={panelState("freq").message} outline />
            <Btn label="Compute STA" onClick={s.computeSTA}
              disabled={!s.result || s.result.spikes.length < 3}
              title="Spike-triggered average of the input over the current run; needs at least three spikes."
              outline />
            <Btn label="Run E-I network" onClick={() => { void s.runNetwork(); }}
              disabled={s.isSimulating || panelUnavailable("network")}
              title={panelState("network").message} outline />
            {s.sourceMode === "ode" && s.equations.length >= 2 && (
              <Btn label="Nullclines" onClick={() => { void s.runNullclines(); }}
                disabled={s.isSimulating || panelUnavailable("sensitivity")}
                title={panelState("sensitivity").message} outline />
            )}
          </div>
          {paramKeys.length > 0 && (
            <div className="toolbar-group sweep-axes" role="group" aria-label="Sweep parameters">
              <label className="toolbar-field">
                <span>Sweep X</span>
                <select value={s.sweepParam} onChange={(e) => { s.setSweepParam(e.target.value); }}
                  title={panelState("bifurcation").message}>
                  <option value="">choose…</option>
                  {paramKeys.map((k) => <option key={k} value={k}>{k}</option>)}
                </select>
              </label>
              <label className="toolbar-field">
                <span>Sweep Y</span>
                <select value={s.sweepParamY} onChange={(e) => { s.setSweepParamY(e.target.value); }}
                  title={panelState("heatmap").message}>
                  <option value="">choose…</option>
                  {paramKeys.filter((k) => k !== s.sweepParam).map((k) => <option key={k} value={k}>{k}</option>)}
                </select>
              </label>
            </div>
          )}
          <div className="toolbar-group" data-testid="analysis-job-host" title={panelState(analysisPanel).message}>
            <AnalysisJobControl busy={analysisJob.busy} canSubmit={analysisJob.canSubmit}
              request={analysisJob.request} startJob={analysisJob.startJob} state={analysisJob.state}
              selectedAnalysisLabel={analysisJob.selectedAnalysisLabel ?? "analysis"} />
          </div>
          <div className="toolbar-group" role="group" aria-label="Code and hardware">
            <Btn label="Generate code" onClick={() => { void s.runCodegen(); }}
              disabled={panelUnavailable("code") || (s.sourceMode === "model" && s.modelDetail?.name !== s.selectedModelName)}
              title={panelState("code").message}
              testId="run-codegen" outline />
            <Btn label="Generate RTL" onClick={() => { void s.runCompile(); }}
              disabled={s.isSimulating || panelUnavailable("verilog") || (
                s.sourceMode === "model" && s.modelDetail?.compile_configuration == null
              )}
              title={s.sourceMode === "model" && s.modelDetail?.compile_configuration == null
                ? "Selected model has no canonical schema-backed RTL path."
                : panelState("verilog").message}
              outline />
            {s.sourceMode === "ode" && (
              <>
                <Btn label={`Check ${precisionFormat(s.modelQFormat)} precision`} onClick={() => { void s.runPrecision(); }}
                  disabled={s.isSimulating || panelUnavailable("precision")}
                  title={panelState("precision").message} outline />
                <Btn label="Build IR" onClick={() => { void s.runBuildIR(); }}
                  disabled={s.isSimulating || panelUnavailable("ir")}
                  title={panelState("ir").message} outline />
                <Btn label="Emit SystemVerilog" onClick={() => { void s.runEmitSV(); }}
                  disabled={s.isSimulating || panelUnavailable("ir")}
                  title={panelState("ir").message} outline />
              </>
            )}
          </div>
          <div className="header-spacer" />
          <div className="toolbar-group" role="group" aria-label="Import and export">
            <Btn label="Import trace" onClick={() => {
              askText({
                title: "Import trace", label: "Voltage trace (one value per line, or CSV with time in ms)",
                confirmLabel: "Import", multiline: true,
                onSubmit: (csv) => { void s.importCSV(csv); },
              });
            }} ghost />
            <Btn label="Share link" onClick={s.shareURL} ghost />
            <Btn label="Reset" onClick={s.resetDefaults} ghost
              title="Restore the model's default parameters and protocol" />
            <Btn label="JSON" onClick={s.exportData} disabled={!canExportData} ghost
              title={frequencyView ? "Download the frequency response as JSON" : "Download the current run as JSON"} />
            <Btn label="CSV" onClick={s.exportCSV} disabled={!canExportData} ghost
              title={frequencyView ? "Download the frequency response as CSV" : "Download the current trace as CSV"} />
            <Btn label="SVG" onClick={s.exportSVG} disabled={!canExportSvg} ghost
              title={frequencyView ? "Download the frequency response as JSON or CSV"
                : characterisationView ? "Download the characterisation plot as SVG"
                  : "Download the time trace as SVG"} />
            <Btn label="Replay pack" onClick={() => { void s.exportReplayPack(); }}
              disabled={panelUnavailable("code") || (s.sourceMode === "model" && s.modelDetail?.name !== s.selectedModelName)}
              title="Download a sealed pack another installation can run and compare"
              testId="export-replay-pack" ghost />
            <Btn label="Notebook" onClick={() => { void s.exportReplayNotebook(); }}
              disabled={panelUnavailable("code") || (s.sourceMode === "model" && s.modelDetail?.name !== s.selectedModelName)}
              title="Download a Jupyter notebook that cites the model and replays the sealed pack"
              testId="export-replay-notebook" ghost />
          </div>
        </div>

        <ViewTabs
          active={s.activeTab}
          availability={(view) => ({ available: !panelUnavailable(view), message: panelState(view).message })}
          groups={viewTabGroups({ sourceMode: s.sourceMode, hasPhase, hasIsi: hasISI })}
          onSelect={activatePanel}
        />
        {standaloneRecordings && (
          <button type="button" aria-pressed={recordingsOpen}
            onClick={() => { setRecordingsOpen(open => !open); }}>Recordings</button>
        )}
      </header>

      {s.capabilitiesError !== null && (
        // Without the registry every server-backed control is disabled; a small
        // "capability check failed" with the reason in a tooltip left a reader
        // looking at a Studio that silently did nothing.
        <div className="error-banner" role="alert" data-testid="api-unreachable">
          The Studio could not read its capability registry from the server
          ({s.capabilitiesError}). Controls that need the server stay disabled
          until it answers.{" "}
          <button type="button" className="btn-simulate btn btn--ghost"
            onClick={() => { void loadCapabilities(); void loadOperatorStatus(); void s.loadModels(); void loadPresets(); }}>
            Retry
          </button>
        </div>
      )}
      {[
        { label: "Model library", error: s.modelsError, retry: s.loadModels },
        { label: "Experiment library", error: s.presetsError, retry: loadPresets },
      ].map(({ label, error, retry }) => error !== null && (
        <div className="error-banner" role="alert" key={label}>
          {label} could not be initialized ({error}). Previously loaded entries may be out of date.{" "}
          <button type="button" className="btn-simulate btn btn--ghost"
            aria-label={`Retry ${label.toLowerCase()}`} onClick={() => { void retry(); }}>
            Retry
          </button>
        </div>
      ))}
      {s.linkNotice !== null && (
        <div className="error-banner" role="alert" data-testid="link-notice">
          {s.linkNotice}{" "}
          <button type="button" className="btn-simulate btn btn--ghost"
            onClick={() => { useStudioStore.setState({ linkNotice: null }); }}>
            Dismiss
          </button>
        </div>
      )}
      {(["projectSaveNotice", "error", "shareNotice"] as const).map(field => {
        const message = field === "projectSaveNotice" ? s.projectSaveNotice?.message : s[field];
        if (field === "error" && s.stageFailure?.message === message && currentStudioStageFailure(s) === null) return null;
        return message && (
          <div className="error-banner" role="alert" key={field}>
            {message}{" "}
            <button type="button" className="btn-simulate btn btn--ghost"
              onClick={() => { useStudioStore.setState({ [field]: null }); }}>
              Dismiss
            </button>
          </div>
        );
      })}

      <RefusedProjectEdit />

      {s.isSimulating && s.progressMsg && (
        <div style={{
          padding: "4px 16px", borderBottom: "1px solid var(--border)",
          background: "var(--bg-secondary)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", fontSize: "var(--fs-body)", marginBottom: 2 }}>
            <span style={{ color: "var(--text-secondary)" }}>{s.progressMsg}</span>
            <span style={{ color: "var(--text-muted)", fontFamily: "var(--font-mono)" }}>{s.progressPct}%</span>
          </div>
          <div style={{ height: 4, background: "var(--bg-tertiary)", borderRadius: 2, overflow: "hidden" }}>
            <div style={{
              height: "100%", width: `${s.progressPct}%`, background: "var(--accent)",
              borderRadius: 2, transition: "width 0.3s",
            }} />
          </div>
        </div>
      )}

      {s.codeOneliner && (
        <button type="button" style={{
          display: "block", width: "100%", textAlign: "left", border: 0,
          padding: "4px 16px", fontSize: "var(--fs-body)", fontFamily: "var(--font-mono)",
          background: "var(--bg-secondary)", borderBottom: "1px solid var(--border)",
          color: "var(--text-muted)", cursor: "pointer", overflow: "hidden", whiteSpace: "nowrap",
          textOverflow: "ellipsis",
        }} onClick={() => { void navigator.clipboard.writeText(s.codeOneliner); }}
          title="Copy to the clipboard" aria-label={`Copy the Python one-liner: ${s.codeOneliner}`}>
          {s.codeOneliner}
        </button>
      )}

      <div className="main-content">
        <div className="left-panel">
          <div className="panel-section">
            <EvidenceCartStrip
              cart={evidenceSession.cart}
              error={evidenceSession.error}
              lastExport={evidenceSession.exportBundle}
              onExport={() => {
                void evidenceSession.exportSessionCart().catch(() => undefined);
              }}
            />
          </div>
          <div className="panel-section">
            <OperatorWorkbenchPanel
              onExportEvidence={operateWorkbenchEvidenceBundle}
              onOpenAdmin={() => { activatePanel("admin"); }}
              onOpenCompiler={() => { activatePanel("verilog"); }}
              onOpenSynthesis={() => { activatePanel("synth"); }}
              onOpenProjects={() => { focusSection("projects-heading"); }}
              onSaveProject={promptSaveProject}
              onShowSource={() => { focusSection(s.sourceMode === "model" ? "model-search" : "equations-heading"); }}
              onRunSimulation={() => {
                if (s.isSimulating) focusSection("studio-run-status");
                else if (s.result !== null) activatePanel("trace");
                else if (!panelUnavailable("trace")) void evidenceSession.runSimulationIntoCart();
              }}
              state={operatorWorkbench}
            />
          </div>
          <div className="panel-section">
            <StudioReadinessPanel
              model={studioReadiness}
              onOpenAdmin={() => { activatePanel("admin"); }}
              onRefresh={refreshStudioReadiness}
            />
          </div>
          <div className="panel-section">
            <GuidedFlowPanel controller={guidedRun} state={guidedFlow} workspaceBusy={s.isSimulating} />
          </div>
          {s.sourceMode === "model" ? (
            <>
              <div className="panel-section">
                <h2 className="panel-header">Model library ({s.models.length})</h2>
                <ModelBrowser />
              </div>
              <MultiModelPicker />
              <ModelComparison />
            </>
          ) : (
            <div className="panel-section">
              <h2 className="panel-header" id="equations-heading" tabIndex={-1}>Equations</h2>
              <EquationEditor />
            </div>
          )}

          {s.presets.length > 0 && (
            <div className="panel-section">
              <h2 className="panel-header">Experiments ({s.presets.length})</h2>
              <div style={{ maxHeight: 100, overflowY: "auto" }}>
                {s.presets.map((p) => (
                  <button type="button" className="pointer-target-row" key={p.id} onClick={() => { void s.loadPreset(p.id); }} style={{
                    ...projectListControl, display: "block", width: "100%",
                    padding: "2px 6px", borderRadius: 3,
                  }} title={p.description} aria-label={`Load experiment ${p.title}`}>
                    {p.title}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div className="panel-section">
            <h2 className="panel-header" id="projects-heading" tabIndex={-1}>Projects</h2>
            <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
              <button aria-label="Save project" onClick={promptSaveProject} style={{
                fontSize: "var(--fs-body)", padding: "2px 6px", background: "var(--bg-tertiary)",
                color: "var(--text-secondary)", border: "1px solid var(--control-border)",
                borderRadius: 3, cursor: "pointer",
              }}>Save</button>
              <button aria-label="Refresh projects" onClick={() => { void s.listServerProjects(); }} style={{
                fontSize: "var(--fs-body)", padding: "2px 6px", background: "var(--bg-tertiary)",
                color: "var(--text-secondary)", border: "1px solid var(--control-border)",
                borderRadius: 3, cursor: "pointer",
              }}>Refresh</button>
              <button aria-label="Show deleted projects"
                onClick={() => void s.listDeletedServerProjects()} style={{
                fontSize: "var(--fs-body)", padding: "2px 6px", background: "var(--bg-tertiary)",
                color: "var(--text-secondary)", border: "1px solid var(--control-border)",
                borderRadius: 3, cursor: "pointer",
              }}>Deleted</button>
            </div>
            {s.serverProjects.length > 0 && (
              <div style={{ maxHeight: 60, overflowY: "auto" }}>
                {s.serverProjects.map((p) => {
                  const label = p.revision === null ? p.name : `${p.name} r${p.revision}`;
                  return (
                    <div key={p.name} style={{
                      display: "flex", justifyContent: "space-between", fontSize: "var(--fs-body)",
                      padding: "1px 4px", color: "var(--text-secondary)",
                    }}>
                      {/* Buttons, not clickable text: a project has to be opened and
                          deleted by keyboard too, and each control names its project. */}
                      <button type="button" style={projectListControl}
                        aria-label={`Open project ${label}`}
                        onClick={() => { void s.loadProjectFromServer(p.name); }}>
                        {label}
                      </button>
                      <button type="button" style={{ ...projectListControl, color: "var(--text-muted)" }}
                        aria-label={`Delete project ${p.name}`}
                        onClick={() => { void s.deleteServerProject(p.name); }}>x</button>
                    </div>
                  );
                })}
              </div>
            )}
            {s.deletedProjects.length > 0 && (
              <div style={{ maxHeight: 60, overflowY: "auto", marginTop: 4 }}>
                <div style={{ fontSize: "var(--fs-meta)", color: "var(--text-muted)" }}>Deleted (restorable)</div>
                {s.deletedProjects.map((entry) => (
                  <div key={entry.token} style={{
                    display: "flex", justifyContent: "space-between", fontSize: "var(--fs-body)",
                    padding: "1px 4px", color: "var(--text-secondary)",
                  }}>
                    <span>{entry.name}</span>
                    <button type="button" aria-label={`Restore ${entry.name}`}
                      style={{ ...projectListControl, color: "var(--text-muted)" }}
                      onClick={() => void s.restoreDeletedServerProject(entry.token)}>restore</button>
                  </div>
                ))}
              </div>
            )}
            {s.projectSaveResult && (
              <ProjectEvidenceStrip
                artifacts={projectEvidenceBundle?.artifacts ?? []}
                evidence={buildProjectEvidenceModel(s.projectSaveResult)}
                exportBundleId={projectEvidenceBundle?.bundle_id ?? null}
                exportError={s.projectEvidenceBundleError}
                exportJobId={projectEvidenceBundle?.job_id ?? null}
                loading={s.projectEvidenceBundleLoading}
                onDownloadArtifact={(relativePath) => void s.downloadEvidenceBundleArtifactForSurface("project", relativePath)}
                onExportBundle={exportProjectEvidenceBundle}
              />
            )}
          </div>

          <div className="panel-section">
            <h2 className="panel-header">Sessions</h2>
            <div style={{ display: "flex", gap: 4, marginBottom: 4 }}>
              <button aria-label="Save session" onClick={() => {
                askText({
                  title: "Save session", label: "Session name", confirmLabel: "Save",
                  onSubmit: (name) => { s.saveSession(name); },
                });
              }} style={{
                fontSize: "var(--fs-body)", padding: "2px 6px", background: "var(--bg-tertiary)",
                color: "var(--text-secondary)", border: "1px solid var(--control-border)",
                borderRadius: 3, cursor: "pointer",
              }}>Save</button>
            </div>
            <SessionStorageStatus result={s.sessionWriteResult} />
            {s.savedSessions.length > 0 && (
              <div style={{ maxHeight: 60, overflowY: "auto" }}>
                {s.savedSessions.map((ss) => (
                  <div key={ss.name} style={{
                    display: "flex", justifyContent: "space-between", fontSize: "var(--fs-body)",
                    padding: "1px 4px", color: "var(--text-secondary)",
                  }}>
                    {/* Buttons, as for projects: a session is opened and deleted
                        by keyboard too, and each control names its session. */}
                    <button type="button" style={projectListControl}
                      aria-label={`Open session ${ss.name}`}
                      onClick={() => { s.loadSession(ss.name); }}>{ss.name}</button>
                    <button type="button" style={{ ...projectListControl, color: "var(--text-muted)" }}
                      aria-label={`Delete session ${ss.name}`}
                      onClick={() => { s.deleteSession(ss.name); }}>x</button>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="panel-section">
            <h2 className="panel-header">Info</h2>
            <ModelInfo />
            {pattern && (
              <div style={{
                marginTop: 4, fontSize: "var(--fs-body)",
                color: pattern.pattern === "tonic" ? "var(--success)" :
                       pattern.pattern === "bursting" ? "var(--warning)" :
                       pattern.pattern === "silent" ? "var(--text-muted)" : "var(--text-primary)",
              }}>
                {pattern.description}
              </div>
            )}
          </div>

          {s.sourceMode === "model" && s.modelDetail && (
            <BackendMatrix backends={s.modelDetail.backends} />
          )}

          <ModelDocViewer />

          {s.result && (
            <div className="panel-section">
              <h2 className="panel-header">Spike statistics</h2>
              <SpikeStats />
            </div>
          )}

          <ComparePanel />
          <NetworkControls />
          <ParameterSliders />
        </div>

        <main className="right-panel" id={VIEW_PANEL_ID} role={recordingsOpen ? "region" : "tabpanel"}
          aria-labelledby={recordingsOpen ? "recordings-heading" : viewTabId(s.activeTab)} tabIndex={-1}>
          {recordingsOpen ? (
            <RecordingsPanel />
          ) : !activePanelState.available ? (
            <CapabilityUnavailable state={activePanelState} />
          ) : s.activeTab === "canvas" ? (
            <NetworkCanvas />
          ) : s.activeTab === "train" ? (
            <TrainingMonitor />
          ) : s.activeTab === "admin" ? (
            <AdminPanel />
          ) : s.activeTab === "synth" ? (
            <SynthesisDashboard />
          ) : s.activeTab === "ir" ? (
            <CompilerInspector />
          ) : s.activeTab === "verilog" ? (
            <VerilogPreview />
          ) : s.activeTab === "delays" ? (
            <DclsPanel />
          ) : s.activeTab === "candidate" ? (
            <CandidatePanel />
          ) : s.activeTab === "fit" ? (
            <FitPanel />
          ) : s.activeTab === "review" ? (
            <ReviewPanel />
          ) : s.activeTab === "code" ? (
            <div style={{ flex: 1, padding: 8, display: "flex", flexDirection: "column", minHeight: 0 }}>
              {showCode ? (
                <pre style={{
                  fontSize: "var(--fs-body)", fontFamily: "var(--font-mono)",
                  color: "var(--text-primary)", background: "var(--bg-secondary)",
                  padding: 12, borderRadius: "var(--radius)",
                  overflow: "auto", flex: 1, minHeight: 0, whiteSpace: "pre-wrap",
                }} data-testid="codegen-script">
                  {s.codeScript}
                </pre>
              ) : null}
              {showCode ? (
                <div style={{ fontSize: "var(--fs-body)", color: "var(--text-muted)", paddingTop: 8 }} data-testid="codegen-experiment">
                  experiment {s.codeExperimentSha256.slice(0, 16)} — "Replay pack" saves the sealed
                  experiment; run it with{" "}
                  <code>python -m sc_neurocore.studio.replay_pack &lt;pack.json&gt;</code>
                </div>
              ) : (
                <div style={{ color: "var(--text-muted)", padding: 20 }}>
                  Choose "Generate code" to create a Python script for the current experiment.
                </div>
              )}
            </div>
          ) : (
            <SimulationPlot />
          )}
        </main>
      </div>
      <StatusBar />
      <KeyboardHelp />
      {hardwareCatalogueOpen && <HardwareCatalogueDialog selectedTarget={s.synthTarget}
        modelMode={s.sourceMode === "model"} onSelectTarget={s.setSynthTarget}
        onClose={() => { setHardwareCatalogueOpen(false); }} />}
      <TextPromptDialog request={textPrompt} requestKey={textPromptKey}
        onClose={() => { setTextPrompt(null); }} />
      <OnboardingOverlay modelCount={modelCount} />
    </div>
  );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Inspector controls with real supervised native compiler jobs
// @vitest-environment happy-dom

import { resolveObjectURL } from "node:buffer";
import { createHash } from "node:crypto";
import type { Window } from "happy-dom";
import { act } from "react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { deleteProject, emitSVDirect, fetchCosimDetail, fetchModelDetail, fetchStudioJobArtifact, saveProject } from "../src/api/client";
import { defaultEquationIrConfiguration } from "../src/equationIrConfig";
import { readModelCompilerChoices } from "../src/modelCompilerPersistence";
import { useStudioStore } from "../src/stores/studio";
import { studioBundleIsCurrent } from "../src/studioBundleContext";
import { container, openWorkbench } from "./compilerInspectorFixture";

/** The files that the page has handed to the browser in a case. */
const saved: NonNullable<ReturnType<typeof resolveObjectURL>>[] = [];
/**
 * Keep a file while its address still holds.
 *
 * @param event - A click on the page.
 */
function keep({ target }: Event): void {
  if (!(target instanceof HTMLAnchorElement)) return;
  const file = resolveObjectURL(target.href);
  if (file === undefined) throw new Error(`Nothing stands behind ${target.download}.`);
  saved.push(file);
}
beforeEach(() => { saved.length = 0; window.addEventListener("click", keep, true); });
afterEach(() => { window.removeEventListener("click", keep, true); });

/**
 * Click the rendered control and wait for its actual store operation to settle.
 *
 * @param label - Visible button text.
 * @param busy - Public loading flag owned by the operation.
 * @param scope - Where to find the action when the toolbar shares its name with the Inspector.
 */
async function click(
  label: string, busy: "isSimulating" | "compileEvidenceBundleLoading" = "isSimulating", scope: Element = container,
): Promise<void> {
  const button = [...scope.querySelectorAll("button")].find((item) => item.textContent === label);
  if (button === undefined || button.disabled) throw new Error(`Unavailable Inspector action: ${label}`);
  await act(async () => {
    button.click();
    await expect.poll(() => useStudioStore.getState()[busy]).toBe(false);
  });
  expect(useStudioStore.getState().error).toBeNull();
}

it("emits native RTL with every authored equation and initial state through the real store", async () => {
  act(() => { useStudioStore.setState({
    equations: ["dv/dt = -v + w + I", "dw/dt = -w"], odeInit: { v: 2, w: 3 },
  }); });
  await act(async () => { await useStudioStore.getState().runEmitSV(); });
  const state = useStudioStore.getState();
  expect(state.error).toBeNull();
  expect(state.isSimulating).toBe(false);
  expect(state.irResult?.operation).toBe("emit-sv");
  expect(state.irResult?.source_replay).toBe("passed");
  expect(state.irResult?.output_widths).toEqual([
    { name: "v_out", width: 16 }, { name: "w_out", width: 16 },
    { name: "spike_out", width: 1 },
  ]);
  const payload = /payload=([0-9a-f]+)/.exec(state.irText)?.[1];
  if (payload === undefined) throw new Error("The native graph has no bound equation source");
  const source: unknown = JSON.parse(Buffer.from(payload, "hex").toString("utf-8"));
  expect(source).toMatchObject({ model: {
    equations: [["v", "-v + w + I"], ["w", "-w"]], initial_state: [["v", 2], ["w", 3]],
  } });
  expect(state.svSource).toContain("module sc_equation_neuron");
});

it("compiles partial initial and held state through the visible Inspector controls", async () => {
  const configuration = defaultEquationIrConfiguration();
  configuration.model.method = "map";
  configuration.profile.function_lowering = "v2";
  act(() => { useStudioStore.setState({
    equations: ["dv/dt = I**1.5+clip(I,.25,1)**clip(w,-1,1)"],
    odeInit: { w: 0.5 }, dt: 1, equationIrConfig: configuration,
  }); });
  await click("Build IR");
  const built = useStudioStore.getState().irResult;
  expect(built?.output_widths).toEqual([
    { name: "v_out", width: 16 }, { name: "w_out", width: 16 },
    { name: "spike_out", width: 1 },
  ]);
  await click("Replay source");
  expect(useStudioStore.getState().irResult?.source_replay).toBe("passed");
  await click("Emit SV");
  expect(useStudioStore.getState().svSource).toContain("w_out");
  expect(useStudioStore.getState().irResult?.source_graph_sha256).toBe(built?.source_graph_sha256);
});

it("downloads the graph and SystemVerilog built from the same equations on the main toolbar", async () => {
  await openWorkbench();
  const get = useStudioStore.getState;
  await act(async () => {
    await expect.poll(() => get().capabilities.length).toBeGreaterThan(0);
    await expect.poll(() => get().isSimulating).toBe(false);
  });
  const toolbar = container.querySelector('[role="group"][aria-label="Code and hardware"]');
  if (!toolbar) throw new Error("No compiler controls on the toolbar.");
  await click("Build IR", "isSimulating", toolbar);
  const graph = get().irResult;
  if (!graph) throw new Error("No native graph from the toolbar.");
  expect(get().activeTab).toBe("ir");
  expect(graph).toMatchObject({ operation: "build", valid: true, systemverilog: null });
  expect(graph.source_graph_sha256).toMatch(/^[0-9a-f]{64}$/);
  await click("Download IR");
  expect(await saved[0]?.text()).toBe(graph.ir_text);

  await click("Emit SystemVerilog", "isSimulating", toolbar);
  const emitted = get().irResult;
  expect(emitted).toMatchObject({
    operation: "emit-sv", source_replay: "passed", source_graph_sha256: graph.source_graph_sha256,
  });
  expect(emitted?.studio_job_receipt.job_id).not.toBe(graph.studio_job_receipt.job_id);
  expect(emitted?.systemverilog).toContain("module sc_equation_neuron");
  await click("Download SystemVerilog");
  expect(saved).toHaveLength(2);
  expect(await saved[1]?.text()).toBe(emitted?.systemverilog);
});

it("compiles, checks, replays and exports the authored source through Inspector controls", async () => {
  await click("Build IR");
  const built = useStudioStore.getState().irResult;
  expect(built?.valid).toBe(true);
  expect(built?.studio_job_receipt.job_id).toMatch(/^sj_/);
  expect(built?.source_replay).toBe("not_requested");
  await click("Check graph structure");
  expect(useStudioStore.getState().irResult?.source_sha256).toBe(built?.source_sha256);
  await click("Replay source");
  expect(useStudioStore.getState().irResult?.source_replay).toBe("passed");
  await click("Emit SV");
  const state = useStudioStore.getState();
  expect(state.svSource).toContain("module sc_equation_neuron");
  expect(state.irResult?.source_graph_sha256).toBe(built?.source_graph_sha256);

  const downloads: [string, string | null][] = [
    ["Download IR", state.irText], ["Download SystemVerilog", state.svSource],
    ["Download compiler request", state.irRequestKey],
  ];
  for (const [label, expected] of downloads) {
    await click(label);
    expect(await saved.at(-1)?.text()).toBe(expected);
  }
  await click("Export compile evidence bundle", "compileEvidenceBundleLoading");
  const exported = useStudioStore.getState();
  expect(exported.compileEvidenceBundleError).toBeNull();
  expect(studioBundleIsCurrent("compile", exported)).toBe(true);
  expect(studioBundleIsCurrent("compile", { ...exported, irText: exported.irText + "\ud800" })).toBe(false);
  const bundle = exported.compileEvidenceBundle;
  expect(bundle?.summary.source_job_count).toBe(1);
  expect(container.textContent).toContain(`bundle ${String(bundle?.bundle_id)}`);
  const artifact = container.querySelector<HTMLButtonElement>('[aria-label="Download compile evidence artefact evidence/manifest.json"]');
  if (artifact === null) throw new Error("Exported manifest control absent");
  await act(async () => {
    artifact.click();
    await expect.poll(() => saved.length).toBe(4);
  });
  const manifestFile = saved.at(-1);
  if (manifestFile === undefined || bundle === null) throw new Error("Manifest download absent");
  const bytes = Buffer.from(await manifestFile.arrayBuffer());
  const manifest: unknown = JSON.parse(bytes.toString("utf-8"));
  const { manifest_artifact: artifactReceipt, ...sealed } = bundle.manifest;
  expect(manifest).toEqual(sealed);
  expect(artifactReceipt).toMatchObject({ sha256: createHash("sha256").update(bytes).digest("hex"), size_bytes: bytes.length });
  await act(async () => {
    await useStudioStore.getState().createEvidenceBundleForSurface("compile", {
      audit_limit: 100, analysis_results: [], command_replay: null,
      default_flow_attestations: [], default_flow_runs: [], include_audit: true,
      job_ids: ["sj_missing_inspector_export"], model_scan_results: [], project_name: null,
      simulation_results: [], weight_restore_results: [], weight_restore_attach_results: [],
    });
  });
  const failed = useStudioStore.getState();
  expect(failed.compileEvidenceBundle).toBeNull();
  expect(failed.compileEvidenceBundleError).toBeTruthy();
  expect(container.textContent).toContain(failed.compileEvidenceBundleError);
});

it.each(["ode", "model"] as const)("retains a reproducible %s compile export alongside native equation authoring", async (sourceMode) => {
  const hardwareSeed = 6547;
  if (sourceMode === "model") {
    const detail = await fetchModelDetail("PoissonNeuron");
    act(() => { useStudioStore.setState({ sourceMode, selectedModelName: detail.name,
      modelDetail: detail, modelParams: { seed: hardwareSeed }, modelIntegrator: "", dt: detail.dt,
      modelQFormat: "" }); });
  }
  await act(async () => { await useStudioStore.getState().runCompile(); });
  const compiled = useStudioStore.getState();
  expect(compiled.error).toBeNull();
  expect(compiled.verilogSrc).toContain("module ");
  expect(compiled.compileTraceability?.source).toBe(sourceMode);
  expect(container.textContent).toContain("Generated source; native graph validation unavailable.");
  await click("Export compile evidence bundle", "compileEvidenceBundleLoading");
  const exported = useStudioStore.getState();
  expect(exported.compileEvidenceBundleError).toBeNull();
  const bundle = exported.compileEvidenceBundle;
  if (bundle === null) throw new Error("Compile evidence export absent");
  const command = await fetchStudioJobArtifact(bundle.job_id, "evidence/command-replay.json");
  const replay: unknown = JSON.parse(await command.text());
  const trace = compiled.compileTraceability;
  if (trace === null) throw new Error("Compile source trace absent");
  expect(replay).toMatchObject({ method: "POST", route: sourceMode === "ode" ? "/api/compile" : "/api/models/compile",
    source_payload_sha256: trace.input_sha256, expected_rtl_sha256: trace.output.rtl_sha256 });
  if (sourceMode === "model") {
    expect(trace.source_payload).toMatchObject({ rng_seed: hardwareSeed });
    expect(replay).toMatchObject({ body: { params: { seed: hardwareSeed } } });
  }
  if (typeof replay !== "object" || replay === null || !("route" in replay)
    || typeof replay.route !== "string" || !("body" in replay)) throw new Error("Replay request absent");
  const reproduced = await fetch(replay.route, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(replay.body) });
  const reproducedText = await reproduced.text();
  expect(reproduced.ok, reproducedText).toBe(true);
  const reproducedResult: unknown = JSON.parse(reproducedText);
  expect(reproducedResult).toMatchObject({ verilog: compiled.verilogSrc,
    compile_traceability: { input_sha256: trace.input_sha256, output: { module_name: trace.output.module_name } } });
});

it("keeps a real guided compile refusal with the configuration it failed under", async () => {
  const detail = await fetchModelDetail("PerfectIntegratorNeuron");
  const state = useStudioStore.getState();
  await act(async () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
      modelParams: { v_threshold: 128 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt });
    await state.runSimulation();
    await state.runFICurve();
  });
  expect(useStudioStore.getState().result?.model_name).toBe(detail.name);
  expect(useStudioStore.getState().fiResult).not.toBeNull();
  await openWorkbench();
  await act(async () => {
    await expect.poll(() => useStudioStore.getState().capabilities.length)
      .toBeGreaterThan(0);
  });
  const action = container.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
  expect(action).not.toBeNull();
  expect(action?.textContent).toContain("Skip training");
  await act(async () => { action?.click(); });
  expect(action?.textContent).toContain("Compile RTL");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().stageFailure?.message)
      .toContain("Q8.8 cannot hold this neuron");
  });
  expect(action?.textContent).toContain("Retry: Compile RTL");
  const format = container.querySelector<HTMLSelectElement>('select[aria-label="Q-format"]');
  if (format === null) throw new Error("Compiler Q-format choice absent");
  await act(async () => {
    format.value = "Q16.16";
    format.dispatchEvent(new Event("change", { bubbles: true }));
  });
  expect(action?.textContent).toBe("Run next step: Compile RTL");
  expect(container.querySelector('[data-step="compile"]')?.getAttribute("data-status")).toBe("current");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().compileTraceability)
      .toMatchObject({ source_payload: { q_format: "Q16.16", params: { v_threshold: 128 } } });
  });
  expect(action?.textContent).toContain("Run RTL co-sim");
  // Edit the compiler settings while the submitted request still owns the old RTL.
  await act(async () => {
    action?.click();
    expect(useStudioStore.getState().isSimulating).toBe(true);
    format.value = "Q8.8";
    format.dispatchEvent(new Event("change", { bubbles: true }));
    await expect.poll(() => useStudioStore.getState().isSimulating).toBe(false);
  });
  expect(useStudioStore.getState().stageFailure).toBeNull();
  expect(useStudioStore.getState().cosimResult).toBeNull();
  expect(action?.textContent).toBe("Run next step: Compile RTL");
  act(() => {
    format.value = "Q16.16";
    format.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().compileTraceability)
      .toMatchObject({ source_payload: { q_format: "Q16.16" } });
  });
  expect(action?.textContent).toBe("Run next step: Run RTL co-sim");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().cosimResult?.bit_exact).toBe(true);
  });
  const reported = useStudioStore.getState().cosimResult;
  expect(reported?.rtl.trace_sha256).toBe(reported?.reference.trace_sha256);
  expect(container.querySelector('[data-step="cosim"]')?.getAttribute("data-status")).toBe("completed");
});

it("reports a guided compile that a saved format it cannot identify has stopped", async () => {
  const detail = await fetchModelDetail("PerfectIntegratorNeuron");
  await act(async () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
      modelParams: { v_threshold: 1 }, modelIntegrator: "map", dt: detail.dt,
      ...readModelCompilerChoices(JSON.parse('{"modelQFormat":"Q8.8\\ud800"}') as Record<string, unknown>) });
    await useStudioStore.getState().runSimulation();
    await useStudioStore.getState().runFICurve();
  });
  expect(useStudioStore.getState().error).toBeNull();
  await openWorkbench();
  await act(async () => {
    await expect.poll(() => useStudioStore.getState().capabilities.length)
      .toBeGreaterThan(0);
  });
  const action = container.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
  expect(action?.textContent).toContain("Skip training");
  await act(async () => { action?.click(); });
  expect(action?.textContent).toContain("Compile RTL");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().stageFailure).not.toBeNull();
  });
  const { error, isSimulating, stageFailure, compileTraceability } = useStudioStore.getState();
  expect(isSimulating).toBe(false);
  expect(compileTraceability).toBeNull();
  expect(stageFailure).toEqual({ stage: "compile", message: error, experimentKey: null });
  expect(error).toContain("Q-format");
  expect(container.querySelector(".error-banner")?.textContent).toContain(error);
  expect(action?.textContent).toContain("Compile RTL");
});

it.each(["native", "ode", "model"] as const)("opens the live workbench's %s compiler export and downloads its replay", async (compiler) => {
  const state = useStudioStore.getState();
  await state.exportCompileEvidenceBundle();
  expect(useStudioStore.getState().compileEvidenceBundleLoading).toBe(false);
  expect(useStudioStore.getState().compileEvidenceBundle).toBeNull();
  await act(async () => {
    if (compiler === "model") {
      const detail = await fetchModelDetail("AdaptiveThresholdIFNeuron");
      useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name,
        modelDetail: detail, modelParams: {}, modelIntegrator: "map", dt: detail.dt,
        modelQFormat: "Q8.8" });
    }
    if (compiler === "native") {
      await state.runBuildIR();
    } else {
      await state.runCompile();
    }
  });
  expect(useStudioStore.getState().error).toBeNull();
  await openWorkbench();
  const action = container.querySelector<HTMLButtonElement>('[data-card="export"] button');
  expect(action).not.toBeNull();
  expect(action?.textContent).toBe("Export compile bundle");
  await act(async () => {
    action?.click();
    await expect.poll(() => useStudioStore.getState().compileEvidenceBundleLoading).toBe(false);
  });
  expect(useStudioStore.getState().compileEvidenceBundleError).toBeNull();
  expect(action?.textContent).toBe("Open compile bundle");
  await act(async () => { action?.click(); });
  expect(useStudioStore.getState().activeTab).toBe(compiler === "native" ? "ir" : "verilog");

  const path = "evidence/command-replay.json";
  const artifact = container.querySelector<HTMLButtonElement>(`[aria-label="Download compile evidence artefact ${path}"]`);
  if (artifact === null) throw new Error("The workbench did not open the compile evidence controls");
  await act(async () => {
    artifact.click();
    await expect.poll(() => saved.length).toBe(1);
  });
  const [downloaded] = saved;
  if (downloaded === undefined) throw new Error("Replay download absent");
  const bytes = Buffer.from(await downloaded.arrayBuffer());
  const bundle = useStudioStore.getState().compileEvidenceBundle;
  expect(bundle?.artifacts.find(({ relative_path }) => relative_path === path)?.sha256)
    .toBe(createHash("sha256").update(bytes).digest("hex"));
  expect(JSON.parse(bytes.toString("utf8")) as unknown).toMatchObject({
    method: "POST",
    route: { native: "/api/ir/replay", ode: "/api/compile", model: "/api/models/compile" }[compiler],
  });
});

it("keeps project and hardware evidence reachable before and after compilation", async () => {
  const state = useStudioStore.getState();
  await act(async () => { await state.saveProjectToServer("workbench-compiler-evidence"); });
  const saved = useStudioStore.getState().projectSaveResult;
  expect(saved?.name).toBe("workbench-compiler-evidence");
  await openWorkbench();

  const clickWorkbenchExport = async (label: string) => {
    const action = container.querySelector<HTMLButtonElement>('[data-card="export"] button');
    expect(action?.textContent).toBe(label);
    await act(async () => { action?.click(); });
  };
  await clickWorkbenchExport("Export project bundle");
  await act(async () => {
    await expect.poll(() => useStudioStore.getState().projectEvidenceBundleLoading).toBe(false);
  });
  const projectBundle = useStudioStore.getState().projectEvidenceBundle;
  if (projectBundle === null) throw new Error("Workbench project evidence absent");
  const project = await fetchStudioJobArtifact(projectBundle.job_id, "evidence/project.json");
  expect(JSON.parse(await project.text()) as unknown).toMatchObject({
    name: saved?.name, revision: saved?.revision,
  });
  await clickWorkbenchExport("Open project bundle");
  expect(document.activeElement?.querySelector('[aria-label="Download project evidence artefact evidence/project.json"]')).not.toBeNull();

  await act(async () => { await state.runCompile(); });
  await act(async () => { await state.runSynthesis(); });
  const synthesized = useStudioStore.getState();
  expect(synthesized.error).toBeNull();
  expect(synthesized.synthResult?.success).toBe(true);
  const job = synthesized.latestSynthesisJobId;
  expect(job).toMatch(/^sj_/);
  await clickWorkbenchExport("Export synthesis bundle");
  await act(async () => {
    await expect.poll(() => useStudioStore.getState().synthesisEvidenceBundleLoading).toBe(false);
  });
  expect(useStudioStore.getState().synthesisEvidenceBundle?.artifact_paths)
    .toContain(`evidence/jobs/${String(job)}/record.json`);
  await clickWorkbenchExport("Open synthesis bundle");
  expect(useStudioStore.getState().activeTab).toBe("synth");
});

it("keeps direct equation RTL and actual fixed-point comparison available", async () => {
  const request = { equations: ["dv/dt = I"], init: { v: 7 }, params: {},
    threshold: "", reset: "", module_name: "inspector_direct" };
  const direct = await emitSVDirect(request);
  expect(direct.verilog).toContain("module inspector_direct");
  expect(direct.compile_traceability.source_payload).toMatchObject({ equations: request.equations, init: request.init });
  const comparison = await fetchCosimDetail({ equations: request.equations, init: request.init,
    dt: 0.5, duration: 1, current: 1, protocol: "constant", frequency_hz: 10,
    q_format: "Q8.8", overflow: "saturate", rounding: "truncate" });
  expect(comparison.float_result.states.v).toEqual([7.5, 8]);
  expect(comparison.fixed_result.states.v).toEqual(comparison.float_result.states.v);
  expect(comparison.error.max_error).toBe(0);
});

it("exports the saved receipt across another write and retires it on opening the new revision", async () => {
  await openWorkbench();
  const name = "concurrent-project-evidence";
  const store = useStudioStore.getState;
  const button = (label: string) => {
    const control = container.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);
    if (!control || control.disabled) throw new Error(`Unavailable project action: ${label}`);
    return control;
  };
  act(() => { button("Save project").click(); });
  const field = document.querySelector<HTMLInputElement>(".text-prompt-field input");
  if (!field) throw new Error("Project name prompt missing");
  act(() => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set?.call(field, name);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => {
    field.form?.querySelector<HTMLButtonElement>('button[type="submit"]')?.click();
    await expect.poll(() => store().projectSaveResult?.name).toBe(name);
    // The receipt arrives before saveProjectToServer refreshes the list.
    // Finish that read before the independent writer creates another revision.
    const revision = store().projectSaveResult?.revision;
    expect(revision).toBeDefined();
    await expect.poll(() => store().serverProjects.find(project => project.name === name)?.revision).toBe(revision);
  });
  const saved = store().projectSaveResult;
  if (!saved) throw new Error("Save receipt missing");
  const latest = await saveProject(name, {
    sourceMode: "ode", equations: ["dv/dt = I"], odeInit: { v: 7 }, threshold: "", reset: "",
    odeParams: {}, dt: 0.5, duration: 1, protocol: "constant", current: 93,
  }, saved.revision);
  expect(latest.parent_revision).toBe(saved.revision);
  await act(async () => {
    button(`Export ${name} project evidence bundle`).click();
    await expect.poll(() => store().projectEvidenceBundleLoading).toBe(false);
  });
  const bundle = store().projectEvidenceBundle;
  if (!bundle) throw new Error(store().projectEvidenceBundleError ?? "Missing saved revision");
  const artifact = await fetchStudioJobArtifact(bundle.job_id, "evidence/project.json");
  expect(JSON.parse(await artifact.text()) as unknown).toMatchObject({
    name, revision: saved.revision, state: { odeInit: { v: 7 } },
  });
  await act(async () => {
    button("Refresh projects").click();
    await expect.poll(() => store().serverProjects.find(p => p.name === name)?.revision).toBe(latest.revision);
  });
  const settings = (window as unknown as Window).happyDOM.settings.fetch;
  const previous = settings.interceptor;
  let release!: () => void;
  const delivery = new Promise<void>((resolve) => { release = resolve; });
  let status: number | undefined;
  const other = "late-save-receipt";
  await act(async () => {
    settings.interceptor = {
      afterAsyncResponse: async ({ request, response }) => {
        if (new URL(request.url).pathname === "/api/project/save") {
          status = response.status;
          await delivery;
        }
      },
    };
    const saving = store().saveProjectToServer(other);
    try {
      await expect.poll(() => status).toBe(200);
      button(`Open project ${name} r${String(latest.revision)}`).click();
      await expect.poll(() => store().projectRevision?.revision).toBe(latest.revision);
      await expect.poll(() => store().isSimulating).toBe(false);
      expect(store().projectSaveResult).toBeNull();
    } finally {
      release();
      settings.interceptor = previous;
      await saving;
    }
  });
  expect(store().current).toBe(93);
  expect(store().result?.states.v).toEqual([53.5, 100]);
  expect(store().projectRevision).toMatchObject({ name, revision: latest.revision });
  expect(store().projectSaveResult).toBeNull();
  expect(store().serverProjects.some(p => p.name === other)).toBe(true);
  expect(container.querySelector('button[aria-label$="project evidence bundle"]')).toBeNull();
});

it("exports no evidence of another project that has the name of the saved one", async () => {
  await openWorkbench();
  const name = "taken-project-evidence";
  const store = useStudioStore.getState;
  await act(async () => { await store().saveProjectToServer(name); });
  await deleteProject(name);
  await saveProject(name, { sourceMode: "ode", equations: ["dv/dt = 1"], duration: 5 });
  await act(async () => {
    container.querySelector<HTMLButtonElement>(`button[aria-label="Export ${name} project evidence bundle"]`)?.click();
    await expect.poll(() => store().projectEvidenceBundleError).toMatch(/no longer holds the project/);
  });
  expect(store().projectEvidenceBundle).toBeNull();
  expect(container.querySelector('#project-evidence [role="alert"]')?.textContent).toBe(store().projectEvidenceBundleError);
});

it("retries guided synthesis after selecting a routable target without repeating co-simulation", async () => {
  const detail = await fetchModelDetail("PerfectIntegratorNeuron");
  const read = useStudioStore.getState;
  await act(async () => {
    useStudioStore.setState({ sourceMode: "model", selectedModelName: detail.name, modelDetail: detail,
      modelParams: { v_threshold: 1 }, modelIntegrator: "map", modelQFormat: "Q8.8", dt: detail.dt,
      current: 0.5 });
    await read().runSimulation();
    await read().runFICurve();
    await read().runCompile();
    read().setSynthTarget("gowin");
  });
  await openWorkbench();
  await act(async () => {
    await expect.poll(() => read().capabilities.length).toBeGreaterThan(0);
  });
  const action = container.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
  expect(action?.textContent).toContain("Skip training");
  await act(async () => { action?.click(); });
  expect(action?.textContent).toContain("Run RTL co-sim");
  await act(async () => {
    action?.click();
    await expect.poll(() => read().isSimulating).toBe(false);
  });
  expect(read().error).toBeNull();
  const parity = read().cosimResult;
  expect(parity).not.toBeNull();
  expect(parity?.rtl.source_sha256).toBe(read().compileTraceability?.output.rtl_sha256);
  expect(action?.textContent).toContain("Run synthesis");
  await act(async () => { action?.click(); });
  expect(read().stageFailure?.message).toContain("Target gowin");
  expect(read().latestSynthesisJobId).toBeNull();
  act(() => { read().setSynthTarget("gowin"); });
  expect(action?.textContent).toContain("Retry: Run synthesis");
  act(() => { read().setSynthTarget("ice40"); });
  expect(action?.textContent).toBe("Run next step: Run synthesis");
  expect(read().error).toBeNull();
  await act(async () => {
    action?.click();
    expect(read().isSimulating).toBe(true);
    read().setSynthTarget("ecp5");
    await expect.poll(() => read().isSimulating).toBe(false);
  });
  expect(read().synthResult).toBeNull();
  expect(read().latestSynthesisJobId).toBeNull();
  expect(read().stageFailure).toBeNull();
  expect(action?.textContent).toBe("Run next step: Run synthesis");
  act(() => { read().setSynthTarget("ice40"); });
  await act(async () => {
    action?.click();
    await expect.poll(() => read().isSimulating).toBe(false);
  });
  expect(read().error).toBeNull();
  expect(read().cosimResult).toBe(parity);
  expect(read().synthResult?.silicon_terminal?.success).toBe(true);
  expect(read().synthResult?.silicon_terminal?.target).toBe("ice40");
  expect(read().synthResult?.silicon_terminal?.artifacts.routed_design_sha256).toMatch(/^[a-f0-9]{64}$/);
  expect(read().latestSynthesisJobId).toMatch(/^sj_/);
});

it("keeps a later project load error when changing the failed synthesis target", async () => {
  const read = useStudioStore.getState;
  await act(async () => {
    await read().runSynthesis();
    expect(read().stageFailure?.message).toBe("Generate Verilog first");
    await read().loadProjectFromServer("missing-after-synthesis");
  });
  const loadError = read().error;
  expect(loadError).toBeTruthy();
  expect(loadError).not.toBe("Generate Verilog first");
  act(() => { read().setSynthTarget("ecp5"); });
  expect(read().stageFailure).toBeNull();
  expect(read().error).toBe(loadError);
});

it("discards guided ODE synthesis after leaving and returning to its target", async () => {
  const read = useStudioStore.getState;
  await act(async () => {
    useStudioStore.setState({ threshold: "v > 8", reset: "v = 0", current: 1 });
    await read().runSimulation();
    await read().runFICurve();
    await read().runCompile();
  });
  expect(read().error).toBeNull();
  expect(read().compileTraceability).not.toBeNull();
  await openWorkbench();
  await act(async () => {
    await expect.poll(() => read().capabilities.length).toBeGreaterThan(0);
  });
  const action = container.querySelector<HTMLButtonElement>('button[aria-label="Run next guided step"]');
  expect(action?.textContent).toContain("Skip training");
  await act(async () => { action?.click(); });
  expect(action?.textContent).toContain("Run synthesis");
  act(() => { read().setSynthTarget("retired-device"); });
  await act(async () => {
    action?.click();
    await expect.poll(() => read().stageFailure?.message).toContain("unknown synthesis target");
  });
  expect(action?.textContent).toContain("Retry: Run synthesis");
  expect(read().latestSynthesisJobId).toBeNull();
  act(() => { read().setSynthTarget("ice40"); });
  expect(read().synthTarget).toBe("ice40");
  await act(async () => {
    action?.click();
    expect(read().isSimulating).toBe(true);
    read().setSynthTarget("ecp5");
    read().setSynthTarget("ice40");
    await expect.poll(() => read().isSimulating).toBe(false);
  });
  expect(read().latestSynthesisJobId).toBeNull();
  expect(read().synthResult).toBeNull();
  expect(read().stageFailure).toBeNull();
  expect(action?.textContent).toBe("Run next step: Run synthesis");
  await act(async () => {
    action?.click();
    await expect.poll(() => read().isSimulating).toBe(false);
  });
  expect(read().synthResult?.success).toBe(true);
  const job = read().latestSynthesisJobId;
  expect(job).toMatch(/^sj_/);
  expect(action?.textContent).toContain("Export evidence");
  await act(async () => {
    action?.click();
    await expect.poll(() => read().synthesisEvidenceBundleLoading).toBe(false);
  });
  const bundle = read().synthesisEvidenceBundle;
  if (!bundle) throw new Error("Missing synthesis evidence after guided export");
  const records = bundle.artifact_paths.filter(path => path.endsWith("/record.json"));
  const path = `evidence/jobs/${String(job)}/record.json`;
  expect(records).toEqual([path]);
  const record = await fetchStudioJobArtifact(bundle.job_id, path);
  expect(JSON.parse(await record.text()) as unknown).toMatchObject({ job_id: job, status: "completed" });
});

it.each(["ice40", "retired-device"])("retires the %s resource estimate and its errors on device changes", async (target) => {
  const read = useStudioStore.getState;
  await act(async () => {
    await read().runBuildIR();
    read().setSynthTarget(target);
    await read().runSynthEstimate();
  });
  expect(read().irText).toMatch(/^\s*%/m);
  if (target === "ice40") {
    expect(read().synthEstimate).toMatchObject({ target, estimated: true });
  } else {
    expect(read().error).toContain("target");
  }
  await act(async () => {
    read().setSynthTarget("ecp5");
    await read().runBuildIR();
    expect(read().error).toBeNull();
    read().setSynthTarget(target);
    const pending = read().runSynthEstimate();
    read().setSynthTarget("ecp5");
    read().setSynthTarget(target);
    await pending;
  });
  expect(read().synthEstimate).toBeNull();
  expect(read().error).toBeNull();
});

it("ignores a pending resource estimate after invalidating the compiled IR", async () => {
  const read = useStudioStore.getState;
  await act(async () => {
    await read().runBuildIR();
    expect(read().irText).toMatch(/^\s*%/m);
    const pending = read().runSynthEstimate();
    const config = defaultEquationIrConfiguration();
    config.model.method = "map";
    read().setEquationIrConfig(config);
    await pending;
  });
  expect(read().irText).toBe("");
  expect(read().synthEstimate).toBeNull();
  expect(read().error).toBeNull();
});

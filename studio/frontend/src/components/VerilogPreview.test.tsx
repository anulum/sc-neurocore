// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
// © Code 2020–2027 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Studio RTL preview model-mode tests

// @vitest-environment happy-dom

import { loader } from "@monaco-editor/react";
import type { Window } from "happy-dom";
import type * as Monaco from "monaco-editor";
import { execFile } from "node:child_process";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { act } from "react";
import { createRoot } from "react-dom/client";
import { renderToStaticMarkup } from "react-dom/server";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { compileModelVerilog, cosimModelVerilog } from "../api/compilerApi";
import { fetchModelDetail } from "../api/modelsApi";
import type { ModelCompileRequest, ModelCosimReport } from "../api/types";
import { startCandidateTestServer } from "../candidateTestServer";
import { hostTime } from "../hostTime";
import { useStudioStore } from "../stores/studio";
import VerilogPreview from "./VerilogPreview";

let monaco: typeof Monaco;
/** Subscription for editors in this layout-free DOM. */
let options: Monaco.IDisposable;

beforeAll(async () => {
  monaco = await import("monaco-editor");
  // This DOM has neither canvas rendering nor measured font widths. Exercise
  // Monaco's standard line renderer here and the normal viewer in Chromium.
  options = monaco.editor.onDidCreateEditor((editor) => {
    editor.updateOptions({ overviewRulerLanes: 0, disableMonospaceOptimizations: true });
  });
  // The page loads the installed editor from its own address; here it comes from the same package.
  loader.config({ monaco });
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
});

afterAll(() => {
  options.dispose();
});

/**
 * Run the generated C kernel against RTL with a different reset potential.
 * The HTTP route always generates both sides from the same configuration.
 *
 * @param model - Catalogue model compiled for the preview.
 * @returns A disagreement on the requested trace and one confined to stress.
 */
async function compareReset(model: ModelCompileRequest): Promise<[ModelCosimReport, ModelCosimReport]> {
  const repo = resolve(import.meta.dirname, "../../../..");
  const python = process.env.SC_NEUROCORE_STUDIO_CANDIDATE_PYTHON ?? "python";
  const { stdout, stderr } = await promisify(execFile)(python, ["-W", "error", "-c", `
import json, sys
from sc_neurocore.studio.model_compile_configuration import resolve_model_compile_configuration
from sc_neurocore.studio.model_cosim import run_equation_cosim

inputs = json.loads(sys.argv[1])
model = resolve_model_compile_configuration(inputs)
circuit = resolve_model_compile_configuration(dict(inputs, params={"v_reset": -64.5}))
reports = []
for current, steps in [(100.0, 128), (10.0, 16)]:
    result = run_equation_cosim(
        model.neuron.to_equation_neuron(), circuit.to_verilog,
        q_format=model.q_format, module_name=model.module_name,
        configuration=model.to_public_dict(), current=current, n_steps=steps,
    )
    reports.append(result.report)
print(json.dumps(reports, allow_nan=False))
`, JSON.stringify(model)], {
    cwd: repo, encoding: "utf8", timeout: hostTime(240_000),
    env: { ...process.env, PYTHONPATH: [join(repo, "src"), join(repo, "bridge"), repo].join(delimiter) },
  });
  expect(stderr).toBe("");
  return JSON.parse(stdout) as [ModelCosimReport, ModelCosimReport];
}

describe("VerilogPreview", () => {
  it("invites compilation of the selected catalogue model", () => {
    const html = renderToStaticMarkup(<VerilogPreview />);
    expect(html).toContain("selected model");
    expect(html).not.toContain("Switch to ODE mode");
  });

  it("names both ways from equations to RTL", () => {
    const { sourceMode } = useStudioStore.getState();
    useStudioStore.setState({ sourceMode: "ode" });
    try {
      // Drawn as the page draws it, from the state that a page keeps.
      const place = document.createElement("div");
      const page = createRoot(place);
      act(() => { page.render(<VerilogPreview />); });
      expect(place.textContent).toContain("“Generate RTL” or “Emit SystemVerilog” in the header to compile RTL from the equations.");
      act(() => { page.unmount(); });
    } finally { useStudioStore.setState({ sourceMode }); }
  });

  it("shows the compiled source under its name and the parity report of the real tools", async () => {
    const server = await startCandidateTestServer();
    const dom = window as unknown as Window;
    const previous = dom.location.href;
    const settings = dom.happyDOM.settings.fetch;
    const headers = settings.requestHeaders;
    const initial = useStudioStore.getState();
    const container = document.createElement("div");
    document.body.append(container);
    const root = createRoot(container);
    try {
      dom.happyDOM.setURL(server.origin);
      settings.requestHeaders = [{
        url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
        headers: { "sec-fetch-site": "same-origin" },
      }];
      const model = {
        model_name: "AdaptiveThresholdIFNeuron", integrator: "map",
        q_format: "Q8.8", params: {},
      };
      const detail = await fetchModelDetail(model.model_name);
      const compiled = await compileModelVerilog(model);
      const parity = await cosimModelVerilog({ ...model, current: 10, n_steps: 128 });
      const other = await cosimModelVerilog({ ...model, current: 1, n_steps: 128 });
      const [requested, stressOnly] = await compareReset(model);
      await act(async () => {
        useStudioStore.setState({
          sourceMode: "model", modelDetail: detail, modelIntegrator: "map",
          verilogSrc: compiled.verilog, compileTraceability: compiled.compile_traceability,
          cosimResult: null,
        });
        root.render(<VerilogPreview />);
      });
      expect(container.querySelector('[data-testid="cosim-verdict"]')).toBeNull();
      const controls = container.querySelector('[role="group"][aria-label="Selected model RTL co-simulation"]');
      expect(controls?.querySelector("button")?.textContent).toBe("Run RTL co-sim");
      // The viewer comes a moment later. It says what it shows, and nobody can write into it.
      await expect.poll(async () => {
        await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
        return monaco.editor.getEditors().length;
      }).toBe(1);
      const [viewer] = monaco.editor.getEditors();
      expect(viewer?.getModel()?.getLanguageId()).toBe("systemverilog");
      expect(viewer?.getValue()).toBe(compiled.verilog);
      const named = container.querySelector(".monaco-editor [role=textbox], .monaco-editor textarea");
      expect(named?.getAttribute("aria-label")).toBe("Generated RTL");
      expect(named).toHaveProperty("readOnly", true);
      act(() => { viewer?.trigger("keyboard", "type", { text: "x" }); });
      expect(viewer?.getValue()).toBe(compiled.verilog);
      await act(async () => { useStudioStore.setState({ cosimResult: parity }); });
      const text = container.textContent;
      expect(text).toContain("RTL = bit-true C kernel");
      expect(text).not.toContain("BIT-EXACT PASS");
      expect(text).toContain(`128 requested + ${String(parity.stress?.sample_count)} stress steps`);
      expect(text).toContain("GCC + Icarus/VVP");
      expect(text).toContain(parity.rtl.trace_sha256.slice(0, 12));
      expect(text).toContain("compiled RTL match");
      expect(text).toContain("Export compile evidence bundle");
      await act(async () => {
        useStudioStore.setState({ cosimResult: { ...parity, rtl: other.rtl } });
      });
      expect(container.textContent).toContain("Inconsistent co-simulation evidence");
      expect(container.textContent).not.toContain("RTL = bit-true C kernel");
      expect(requested.first_mismatch).toEqual({
        cycle: 21, signals: ["v_out"],
        reference: { spike_out: 1, v_out: -65 * 256, theta_out: -45 * 256 },
        rtl: { spike_out: 1, v_out: -64.5 * 256, theta_out: -45 * 256 },
      });
      await act(async () => { useStudioStore.setState({ cosimResult: requested }); });
      expect(controls?.textContent).toContain("step 21: v_out");
      expect(controls?.textContent).toContain("RTL ≠ bit-true C kernel");
      expect(controls?.textContent).toContain("compiled RTL mismatch");

      expect(stressOnly.first_mismatch).toBeNull();
      expect(stressOnly.stress?.first_mismatch).toMatchObject({ cycle: 17, signals: ["v_out"] });
      await act(async () => { useStudioStore.setState({ cosimResult: stressOnly }); });
      expect(controls?.textContent).toContain("stress step 17: v_out");
      expect(controls?.textContent).not.toContain("step 21:");
      expect(controls?.textContent).toContain("RTL ≠ bit-true C kernel");
    } finally {
      await act(async () => { root.unmount(); });
      container.remove();
      useStudioStore.setState(initial, true);
      settings.requestHeaders = headers;
      dom.happyDOM.setURL(previous);
      await server.stop();
    }
  });
});

describe("the co-simulation the panel starts", () => {
  it("runs from its button, belongs to the RTL it was made for, and is not offered without a path", async () => {
    const server = await startCandidateTestServer();
    const dom = window as unknown as Window;
    const previous = dom.location.href;
    const settings = dom.happyDOM.settings.fetch;
    const headers = settings.requestHeaders;
    const initial = useStudioStore.getState();
    const container = document.createElement("div");
    document.body.append(container);
    const root = createRoot(container);
    const button = () => container.querySelector<HTMLButtonElement>('[aria-label="Run selected model RTL co-simulation"]');
    try {
      dom.happyDOM.setURL(server.origin);
      settings.requestHeaders = [{
        url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
        headers: { "sec-fetch-site": "same-origin" },
      }];
      useStudioStore.setState({ sourceMode: "model" });
      await useStudioStore.getState().selectModel("AdaptiveThresholdIFNeuron");
      await useStudioStore.getState().runCompile();
      expect(useStudioStore.getState()).toMatchObject({ cosimResult: null, error: null });
      await act(async () => { root.render(<VerilogPreview />); });

      await act(async () => { button()?.click(); });
      expect(button()).toMatchObject({ disabled: true, textContent: "Running co-sim" });
      await act(async () => {
        await vi.waitFor(() => { expect(useStudioStore.getState().isSimulating).toBe(false); }, hostTime(120_000));
      });
      expect(useStudioStore.getState().error).toBeNull();
      expect(button()).toMatchObject({ disabled: false, textContent: "Run RTL co-sim" });
      expect(container.textContent).toContain("RTL = bit-true C kernel");
      expect(container.textContent).toContain("compiled RTL match");

      // The same model at another width is other RTL, and the finished run says nothing of it.
      const wider = await compileModelVerilog({
        model_name: "AdaptiveThresholdIFNeuron", integrator: "map", q_format: "Q16.16", params: {},
      });
      await act(async () => {
        useStudioStore.setState({ verilogSrc: wider.verilog, compileTraceability: wider.compile_traceability });
      });
      expect(container.textContent).toContain("compiled RTL mismatch");
      expect(container.textContent).not.toContain("compiled RTL match");

      const withoutPath = await fetchModelDetail("GammaRenewalNeuron");
      expect(withoutPath.compile_configuration).toBeNull();
      await act(async () => { useStudioStore.setState({ modelDetail: withoutPath, cosimResult: null }); });
      expect(button()?.disabled).toBe(true);
      expect(container.textContent).toContain("has no bit-exact co-simulation path");
    } finally {
      await act(async () => { root.unmount(); });
      container.remove();
      useStudioStore.setState(initial, true);
      settings.requestHeaders = headers;
      dom.happyDOM.setURL(previous);
      await server.stop();
    }
  });
});

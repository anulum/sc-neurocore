// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Compiler Inspector rendering against the real Studio store
// @vitest-environment happy-dom

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { verifyIR } from "../api/compilerApi";
import { StudioRequestError } from "../api/http";
import { compilerIRLoadedState } from "../compilerStoreState";
import { compilerTestPage } from "../../e2e/compilerTestPage";
import { canonicalSealText } from "../evidenceSeal";
import { useStudioStore } from "../stores/studio";
import CompilerInspector from "./CompilerInspector";

const get = useStudioStore.getState;
const page = compilerTestPage();
const actSetting = "IS_REACT_ACT_ENVIRONMENT";
const previous = Object.getOwnPropertyDescriptor(globalThis, actSetting);
let root: Root;
let container: HTMLDivElement;
beforeAll(page.connect);
beforeAll(() => { Object.assign(globalThis, { [actSetting]: true }); });
beforeEach(page.newDraft);
beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  act(() => {
    root = createRoot(container);
    root.render(<CompilerInspector />);
  });
});
afterEach(() => {
  act(() => { root.unmount(); });
  container.remove();
});
afterAll(() => {
  if (previous) Object.defineProperty(globalThis, actSetting, previous);
  else Reflect.deleteProperty(globalThis, actSetting);
});

/**
 * Locate a required action by its visible label.
 *
 * @param label - The complete text of the action.
 * @returns The rendered button.
 */
function button(label: string): HTMLButtonElement {
  const action = [...container.querySelectorAll("button")].find((item) => item.textContent === label);
  if (!action) throw new Error(`Inspector action absent: ${label}`);
  return action;
}

/**
 * Use the Inspector to compile through the connected service.
 *
 * @param label - The enabled compiler action to run.
 */
async function compile(label: string): Promise<void> {
  const action = button(label);
  expect(action.disabled).toBe(false);
  await act(async () => {
    action.click();
    await expect.poll(() => get().isSimulating).toBe(false);
  });
  expect(get().error).toBeNull();
}

/**
 * Read complete labels so a plural ending cannot pass a singular assertion.
 *
 * @returns The individual facts on the rendered graph.
 */
function graphLabels(): string[] {
  return [...container.querySelectorAll('[aria-label="Native graph validation"] span')]
    .map((item) => item.textContent);
}

describe("CompilerInspector", () => {
  it("separates graph structure, source replay and hardware qualification", async () => {
    expect(container.textContent).toContain("hardware validation are separate results");
    await compile("Build IR");
    const built = get().irResult;
    if (!built) throw new Error("The Inspector did not receive a graph.");
    expect(built.operation).toBe("build");
    expect(container.textContent).toContain(`job ${built.studio_job_receipt.job_id}`);
    expect(container.textContent).toContain("Graph structure valid");
    expect(container.textContent).toContain("Source replay not run");
    expect(built).toMatchObject({
      n_ops: 30, n_inputs: 1, n_outputs: 2, clocks_per_timestep: 1, pipeline_registers: 0,
      output_widths: [{ name: "v_out", width: 16 }, { name: "spike_out", width: 1 }],
    });
    const labels = graphLabels();
    expect(labels).toContain("30 operations · 1 input · 2 outputs");
    expect(labels).toContain("1 clock per timestep");
    expect(labels).toContain("0 product registers");
    expect(labels).toContain("Output widths: v_out: 16 bits, spike_out: 1 bit");
    await compile("Emit SV");
    expect(page.requests).toEqual(["POST /api/ir/build", "POST /api/ir/emit-sv"]);
    expect(get().irResult?.source_graph_sha256).toBe(built.source_graph_sha256);
    expect(get().irResult?.studio_job_receipt.job_id).not.toBe(built.studio_job_receipt.job_id);
    expect(container.textContent).toContain("Source replay passed");
    expect(container.querySelector('[aria-label="Generated SystemVerilog"]')?.textContent)
      .toContain("module sc_equation_neuron");
    const source = container.querySelector('[aria-label="Native intermediate representation"]')?.textContent;
    expect(source).toContain("sc.graph @sc_equation_neuron");
    expect(source).toBe(built.ir_text);
    expect(get().synthResult).toBeNull();
  });

  it("reports the clock cadence and register count for a pipelined product", async () => {
    const draft = get().equationIrConfig;
    act(() => { get().setEquationIrConfig({ ...draft, profile: { ...draft.profile, pipeline_stages: "1" } }); });
    await compile("Build IR");
    expect(get().irResult).toMatchObject({ clocks_per_timestep: 2, pipeline_registers: 1 });
    const labels = graphLabels();
    expect(labels).toContain("2 clocks per timestep");
    expect(labels).toContain("1 product register");
  });

  it("withdraws native validation and export eligibility after settings change", async () => {
    await compile("Emit SV");
    expect(container.textContent).toContain("Source replay passed");
    expect(button("Replay source").disabled).toBe(false);
    expect(button("Export compile evidence bundle").disabled).toBe(false);
    const input = container.querySelector<HTMLInputElement>('input[aria-label="Fractional bits"]');
    const descriptor = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
    if (!input || !descriptor) throw new Error("The fractional precision control is missing.");
    act(() => {
      if (!descriptor.set) throw new Error("The fractional precision control is read-only.");
      descriptor.set.call(input, "7");
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(get().equationIrConfig.profile.fraction).toBe("7");
    expect(container.textContent).not.toContain("Source replay passed");
    expect(button("Replay source").disabled).toBe(true);
    expect(container.querySelector('[aria-label="Native graph validation"]')).toBeNull();
    expect(container.textContent).not.toContain("Export compile evidence bundle");
    expect(get().svSource).toBe("");
    expect(get().irResult).toBeNull();
  });

  it("prevents ODE compilation in catalogue mode and honours running work", async () => {
    act(() => { useStudioStore.setState({ sourceMode: "model" }); });
    for (const label of ["Build IR", "Emit SV"]) {
      expect(button(label).disabled).toBe(true);
      button(label).click();
    }
    expect(page.requests).toEqual([]);
    act(() => { useStudioStore.setState({ sourceMode: "ode" }); });
    expect(button("Build IR").disabled).toBe(false);
    const answer = page.holdAnswer("POST /api/ir/build");
    try {
      await act(async () => {
        button("Build IR").click();
        await answer.answered;
      });
      expect(container.textContent).toContain("Compiling");
      for (const label of ["Build IR", "Emit SV", "Check graph structure", "Replay source"]) {
        expect(button(label).disabled).toBe(true);
      }
    } finally {
      await act(async () => {
        answer.release();
        await expect.poll(() => get().isSimulating).toBe(false);
      });
    }
    expect(page.requests).toEqual(["POST /api/ir/build"]);
    expect(container.textContent).not.toContain("Compiling");
    expect(button("Build IR").disabled).toBe(false);
    expect(button("Replay source").disabled).toBe(false);
  });

  it("shows native structural diagnostics without claiming source replay or an output contract", async () => {
    // Standalone graphs enter through the API. There is no raw graph editor on this page.
    const graph = 'sc.graph @invalid_clock_port {\n  %0 = sc.input "clk" : bool\n  sc.output "value" %0\n}\n';
    const rejected = await verifyIR(graph);
    expect(rejected).toMatchObject({
      operation: "verify", valid: false, source_present: false, source_replay: "unavailable",
      clocks_per_timestep: null, output_widths: null, ir_text: graph,
    });
    act(() => { useStudioStore.setState(compilerIRLoadedState(rejected, canonicalSealText({ ir_text: graph }))); });
    expect(container.textContent).toContain("Graph structure invalid");
    expect(container.textContent).toContain("Source replay unavailable");
    const alert = container.querySelector('[role="alert"]')?.textContent;
    expect(alert).toContain("reserved generated namespace");
    expect(alert).toContain('"clk"');
    expect(container.textContent).not.toMatch(/clocks? per timestep/u);
    expect(container.textContent).not.toContain("Output widths:");
    expect(button("Export compile evidence bundle").disabled).toBe(true);
    await compile("Build IR");
    expect(container.querySelector('[role="alert"]')).toBeNull();
    expect(container.textContent).toContain("Graph structure valid");
  });

  it("keeps the Inspector on the built graph when the API refuses an edited copy", async () => {
    await compile("Build IR");
    const graph = get().irText;
    const edited = graph.replace('sc.input "I_t"', 'sc.input "clk"');
    expect(edited).not.toBe(graph);
    const refusal: unknown = await verifyIR(edited).catch((error: unknown) => error);
    expect(refusal).toBeInstanceOf(StudioRequestError);
    expect(refusal).toMatchObject({ status: 422, detail: { stage: "structure", code: "invalid_input" } });
    expect(get().irText).toBe(graph);
    expect(container.querySelector('[aria-label="Native intermediate representation"]')?.textContent).toBe(graph);
    await compile("Replay source");
    expect(get().irResult).toMatchObject({ operation: "replay", source_replay: "passed", ir_text: graph });
    expect(container.textContent).toContain("Source replay passed");
    expect(page.requests).toEqual(["POST /api/ir/build", "POST /api/ir/verify", "POST /api/ir/replay"]);
  });
});

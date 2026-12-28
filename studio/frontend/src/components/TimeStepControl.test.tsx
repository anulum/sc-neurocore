// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Native intervals from the live catalogue
// @vitest-environment happy-dom

import type { Window } from "happy-dom";
import { act, useState } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterAll, afterEach, beforeAll, beforeEach, expect, it, vi } from "vitest";

import type { ModelDetail } from "../api/client";
import { startCandidateTestServer, type CandidateTestServer } from "../candidateTestServer";
import { modelDetailLoadedState } from "../modelSelectionStoreState";
import { useStudioStore } from "../stores/studio";
import ParameterSliders from "./ParameterSliders";
import TimeStepControl from "./TimeStepControl";
import { hostTime } from "../hostTime";

/** Keep the committed step visible even when the editor holds an invalid draft. */
function Editor({ detail, initial }: { detail: ModelDetail; initial: number }) {
  const [step, setStep] = useState(initial);
  return <>
    <TimeStepControl detail={detail} value={step} onChange={setStep} />
    <output>{step}</output>
  </>;
}

const dom = window as unknown as Window;
const previous = dom.location.href;
const settings = dom.happyDOM.settings.fetch;
const initialHeaders = settings.requestHeaders;
const initial = useStudioStore.getState();
let server: CandidateTestServer;
let stopServer: CandidateTestServer["stop"] | undefined;
let container: HTMLDivElement;
let root: Root;

beforeAll(async () => {
  server = await startCandidateTestServer();
  stopServer = server.stop;
  dom.happyDOM.setURL(server.origin);
  settings.requestHeaders = [{
    url: /^http:\/\/127\.0\.0\.1:[0-9]+\/api(?:\/|$)/u,
    headers: { "sec-fetch-site": "same-origin" },
  }];
});

beforeEach(() => {
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
});

afterEach(async () => {
  await act(async () => { root.unmount(); });
  useStudioStore.setState(initial, true);
  container.remove();
  vi.unstubAllGlobals();
});

afterAll(async () => {
  settings.requestHeaders = initialHeaders;
  dom.happyDOM.setURL(previous);
  await stopServer?.();
});

/** Fetch the same definition used by model selection. */
async function select(name: string, initial?: number) {
  const response = await fetch(`${server.origin}/api/models/${name}`);
  expect(response.status).toBe(200);
  const detail = await response.json() as ModelDetail;
  await act(async () => {
    root.render(<Editor key={name} detail={detail} initial={initial ?? detail.dt} />);
  });
  return detail;
}
/** Drive a controlled input through its browser input event. */
async function enter(text: string, selector = 'input[type="text"]') {
  const field = container.querySelector(selector);
  const descriptor = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
  if (!(field instanceof HTMLInputElement) || !descriptor?.set) throw new Error("Missing clock input");
  await act(async () => {
    Reflect.set(HTMLInputElement.prototype, "value", text, field);
    field.dispatchEvent(new Event("input", { bubbles: true }));
  });
  return field;
}
/** Send a submit even when a disabled button would prevent a click. */
async function submit() {
  await act(async () => {
    container.querySelector("form")?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  });
}
const committed = () => container.querySelector("output")?.textContent;

it("commits native seconds only on valid submission and keeps the slider in sync", async () => {
  await select("JansenRitUnit");
  expect(committed()).toBe("0.0001");
  expect(container.textContent).toContain("0.1 ms per sample");
  const slider = container.querySelector('[data-testid="slider-dt"]');
  expect(slider?.getAttribute("aria-label")).toBe("dt (s)");
  expect(slider?.getAttribute("aria-valuetext")).toBe("0.0001 s");
  await submit();
  for (const invalid of ["", "0", "-2", "1e307", "0xF", "1e-"]) {
    const field = await enter(invalid);
    expect(field.getAttribute("aria-invalid"), invalid).toBe("true");
    await submit();
    expect(committed()).toBe("0.0001");
    expect(container.querySelector('[role="alert"]')?.textContent).toContain("positive step");
  }
  const input = await enter("5e-5");
  await act(async () => { input.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true })); });
  expect(input.value).toBe("5e-5");
  expect(committed()).toBe("0.0001");
  await act(async () => { input.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true })); });
  expect(input.value).toBe("0.0001");
  await enter("5e-5");
  await submit();
  expect(committed()).toBe("0.00005");
  expect(container.textContent).toContain("0.05 ms per sample");
  await enter("9e-6");
  await submit();
  expect(committed()).toBe("0.000009");
  expect(container.textContent).toContain("0.009 ms per sample");
  await enter("0.0002", 'input[type="range"]');
  expect(input.value).toBe("0.0002");
  await act(async () => { container.querySelector<HTMLButtonElement>('button[type="button"]')?.click(); });
  expect(committed()).toBe("0.0001");
});

it("enforces the two declared Poisson bin-width boundaries", async () => {
  const poisson = await select("PoissonNeuron");
  const bounds = poisson.params.find((p) => p.name === "dt_ms")?.range;
  if (!bounds) throw new Error("Missing Poisson interval bounds");
  await enter(String(bounds[1] * 2));
  await submit();
  expect(committed()).toBe(String(poisson.dt));
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("between");
  for (const boundary of bounds) {
    await enter(String(boundary));
    await submit();
    expect(committed()).toBe(String(boundary));
  }
});

it("repairs an out-of-range saved step without expanding the slider", async () => {
  await select("AstrocyteModel", -1);
  expect(container.querySelector('input[type="range"]')).toBeNull();
  expect(container.textContent).toContain("outside the model range");
  await enter("0.01");
  await submit();
  expect(committed()).toBe("0.01");
  expect(container.querySelector('input[type="range"]')).not.toBeNull();
});

it("restores the fixed integer step and keeps map timing read-only", async () => {
  await select("IntegerQIFNeuron", 0.1);
  expect(container.textContent).toContain("Fixed step");
  await act(async () => { container.querySelector("button")?.click(); });
  expect(committed()).toBe("1");
  expect(container.querySelector("button")).toBeNull();
  await select("AiharaMapNeuron");
  expect(container.textContent).toContain("Display interval");
  expect(container.querySelector("input")).toBeNull();
});

it("keeps a browsable model with no clock metadata read-only", async () => {
  const untimed = await select("GLMNeuron");
  expect(untimed.parameter_kinds).toBeNull();
  expect(untimed.timestep_parameter).toBeNull();
  expect(untimed.clock).toBeUndefined();
  expect(container.textContent).toContain("metadata unavailable");
  expect(container.querySelector("input")).toBeNull();
});

it("withholds the clock until metadata arrives and reruns a repaired macro step", async () => {
  await act(async () => {
    useStudioStore.setState({ sourceMode: "model", modelDetail: null });
    root.render(<ParameterSliders />);
  });
  expect(container.textContent).toContain("Time step metadata unavailable");
  expect(container.querySelector('[data-testid="slider-dt"]')).toBeNull();
  const response = await fetch(`${server.origin}/api/models/HodgkinHuxleyNeuron`);
  const macro = await response.json() as ModelDetail;
  await act(async () => {
    useStudioStore.setState({ ...modelDetailLoadedState(macro), dt: 0.1, selectedModelName: macro.name });
  });
  expect(container.textContent).toContain("Saved step 0.1 ms is incompatible");
  const restore = container.querySelector<HTMLButtonElement>('[role="alert"] button');
  if (!restore) throw new Error("Missing macro-step repair");
  await act(async () => {
    restore.click();
    await vi.waitFor(() => {
      const { result, error } = useStudioStore.getState();
      expect(result, error ?? "Waiting for the repaired simulation").toMatchObject({ dt: 1, n_steps: 100 });
    }, { timeout: hostTime(120_000) });
  });
  expect(useStudioStore.getState().dt).toBe(0.01);
  expect(container.textContent).not.toContain("incompatible");
});

it("uses the edited bin width and rate together when driving a Poisson step protocol", async () => {
  const response = await fetch(`${server.origin}/api/models/PoissonNeuron`);
  expect(response.status).toBe(200);
  const model = await response.json() as ModelDetail;
  await act(async () => {
    useStudioStore.setState({ ...modelDetailLoadedState(model), current: 10, selectedModelName: model.name });
    root.render(<ParameterSliders />);
  });
  const protocol = container.querySelector<HTMLSelectElement>('[aria-label="Current protocol"]');
  if (!protocol) throw new Error("Missing protocol control");
  const width = await enter("0.5", '[aria-label="Exact time step (ms)"]');
  await act(async () => {
    protocol.value = "step";
    protocol.dispatchEvent(new Event("change", { bubbles: true }));
    const rate = container.querySelector<HTMLInputElement>('[data-testid="slider-rate_hz"]');
    if (!rate) throw new Error("Missing Poisson rate control");
    Reflect.set(HTMLInputElement.prototype, "value", "75", rate);
    rate.dispatchEvent(new Event("input", { bubbles: true }));
    width.form?.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await vi.waitFor(() => {
      const { result, error } = useStudioStore.getState();
      expect(result, error ?? "Waiting for the edited run").toMatchObject({
        n_steps: 200, dt: 0.5,
        effective_inputs: { dt: 0.5, step_ms: 0.5, protocol: "step", parameters: { rate_hz: 75 } },
      });
    }, { timeout: hostTime(120_000) });
  });
  const { modelParams, result } = useStudioStore.getState();
  expect(modelParams).not.toHaveProperty("dt_ms");
  expect(result?.raw?.drive?.slice(39, 41)).toEqual([0, 10]);
  expect(result?.raw?.drive?.slice(159, 161)).toEqual([10, 0]);
});

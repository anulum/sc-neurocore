// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Training configuration interaction tests
// @vitest-environment happy-dom

import { act, useState } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { useStudioStore } from "../stores/studio";
import eventData from "../studioEventTrainingData.fixture.json";
import { PREREGISTRATION_RATIONALE_MAX } from "../trainingPreregistration";
import TrainingConfiguration from "./TrainingConfiguration";

beforeAll(() => { Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true }); });

const original = useStudioStore.getState();
afterEach(() => { useStudioStore.setState(original, true); });

/** Render real store-backed settings with a submission readiness consumer. */
function Harness({ surrogates = [] }: { surrogates?: { name: string }[] }) {
  const state = useStudioStore();
  const [ready, setReady] = useState(false);
  return <><TrainingConfiguration config={state.trainingConfig} surrogates={surrogates}
    targetProfiles={[{ name: "loihi2", q_format: "Q11.12" }]}
    setConfig={state.setTrainingConfig} onReadyChange={setReady} />
    <button disabled={!ready}>Submit training</button></>;
}

/**
 * Find a labelled control in the rendered public configuration form.
 *
 * @param host - Rendered form root.
 * @param name - Visible label text.
 * @returns The corresponding editable control.
 * @throws {Error} If the control is missing.
 */
function control(host: HTMLElement, name: string): HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement {
  for (const label of host.querySelectorAll("label")) {
    if (label.firstChild?.textContent?.trim() === name) {
      const input = label.querySelector("input,select,textarea");
      if (input instanceof HTMLInputElement || input instanceof HTMLSelectElement || input instanceof HTMLTextAreaElement) return input;
    }
  }
  throw new Error(`Control ${name} missing`);
}

/**
 * Enter a value through the browser event surface, not the component's callbacks.
 *
 * @param element - Rendered editable control.
 * @param value - New value.
 */
async function enter(element: HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement, value: string) {
  const prototype = element instanceof HTMLSelectElement ? HTMLSelectElement.prototype
    : element instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  await act(async () => {
    Reflect.set(prototype, "value", value, element);
    element.dispatchEvent(new Event(element instanceof HTMLSelectElement ? "change" : "input", { bubbles: true }));
  });
}

describe("event training configuration", () => {
  it("imports the declared window, rejects drafts, clears inputs and returns to static training", async () => {
    const host = document.createElement("div");
    const root = createRoot(host);
    try {
      await act(async () => { root.render(<Harness />); });
      const submit = host.querySelector<HTMLButtonElement>("button:last-child");
      expect(submit?.disabled).toBe(false);
      await enter(control(host, "Dataset"), "nmnist");
      expect(submit?.disabled).toBe(true);
      const textarea = control(host, "Event input JSON");
      await enter(textarea, JSON.stringify(eventData));
      await act(async () => { host.querySelectorAll("button")[0]?.click(); });
      expect(useStudioStore.getState().trainingConfig.event_data).toEqual(eventData);
      expect(useStudioStore.getState().trainingConfig.timesteps).toBe(4);
      expect(submit?.disabled).toBe(false);
      await act(async () => { host.querySelectorAll("button")[1]?.click(); });
      expect(useStudioStore.getState().trainingConfig.event_data).toBeUndefined();
      expect(submit?.disabled).toBe(true);
      await enter(textarea, JSON.stringify(eventData));
      await act(async () => { host.querySelectorAll("button")[0]?.click(); });
      await enter(textarea, "{bad json");
      expect(submit?.disabled).toBe(true);
      await act(async () => { host.querySelectorAll("button")[0]?.click(); });
      expect(host.querySelector('[role="alert"]')).not.toBeNull();
      expect(useStudioStore.getState().trainingConfig.event_data).toEqual(eventData);
      await enter(control(host, "Dataset"), "synthetic");
      expect(useStudioStore.getState().trainingConfig.event_data).toBeUndefined();
      expect(submit?.disabled).toBe(false);
    } finally {
      await act(async () => { root.unmount(); });
    }
  });

  it("preserves zero replay settings and refuses empty numerical input without invented defaults", async () => {
    const host = document.createElement("div");
    const root = createRoot(host);
    try {
      await act(async () => { root.render(<Harness />); });
      await enter(control(host, "Seed"), "0");
      await enter(control(host, "Gradient norm limit"), "0");
      expect(useStudioStore.getState().trainingConfig).toMatchObject({ seed: 0, max_grad_norm: 0 });
      // Emptied, both go back to the default of the service, which is no number of the page.
      await enter(control(host, "Seed"), "");
      await enter(control(host, "Gradient norm limit"), "");
      const { seed, max_grad_norm } = useStudioStore.getState().trainingConfig;
      expect([seed, max_grad_norm]).toEqual([undefined, undefined]);
      await enter(control(host, "Batch Size"), "3");
      expect(useStudioStore.getState().trainingConfig.batch_size).toBe(3);
      await enter(control(host, "Epochs"), "");
      expect(useStudioStore.getState().trainingConfig.epochs).toBe(0);
      expect(host.querySelector<HTMLButtonElement>("button:last-child")?.disabled).toBe(true);
    } finally {
      await act(async () => { root.unmount(); });
    }
  });
});

describe("the settings of a cell", () => {
  it("offer the surrogates of the service, or the usual ones until it has named them, and what is learned", async () => {
    const host = document.createElement("div");
    const root = createRoot(host);
    const surrogate = () => {
      const choice = control(host, "Surrogate") as HTMLSelectElement;
      return [...choice.options].map((option) => option.textContent);
    };
    try {
      await act(async () => { root.render(<Harness />); });
      expect(surrogate()).toEqual(["atan surrogate", "fast sigmoid", "superspike", "sigmoid surrogate", "straight through", "triangular"]);
      await act(async () => { root.render(<Harness surrogates={[{ name: "atan_surrogate" }, { name: "fast_sigmoid" }]} />); });
      expect(surrogate()).toEqual(["atan surrogate", "fast sigmoid"]);
      await enter(control(host, "Surrogate"), "fast_sigmoid");
      const learned = () => {
        const { surrogate: chosen, learn_beta, learn_threshold } = useStudioStore.getState().trainingConfig;
        return [chosen, learn_beta, learn_threshold];
      };
      expect(learned()).toEqual(["fast_sigmoid", false, false]);
      const [beta, threshold] = ["Learn beta", "Learn threshold"].map((name) =>
        [...host.querySelectorAll("label")].find((label) => label.textContent.trim() === name)?.querySelector("input"));
      await act(async () => { beta?.click(); });
      expect([...learned(), beta?.checked, threshold?.checked]).toEqual(["fast_sigmoid", true, false, true, false]);
      await act(async () => { threshold?.click(); });
      await act(async () => { beta?.click(); });
      expect([...learned(), beta?.checked, threshold?.checked]).toEqual(["fast_sigmoid", false, true, false, true]);
    } finally {
      await act(async () => { root.unmount(); });
    }
  });
});

describe("a number of the settings", () => {
  it("is taken as it is typed, and holds the run back until it is one", async () => {
    const host = document.createElement("div");
    const root = createRoot(host);
    try {
      await act(async () => { root.render(<Harness />); });
      const submit = host.querySelector<HTMLButtonElement>("button:last-child");
      const settings = () => useStudioStore.getState().trainingConfig;
      for (const [name, key, text, number] of [
        ["Epochs", "epochs", "1e1", 10], ["Batch Size", "batch_size", "1e1", 10],
        ["Learning Rate", "lr", "1e-3", 0.001], ["Timesteps", "timesteps", "2e1", 20],
      ] as const) {
        const field = control(host, name);
        await enter(field, "");
        expect([field.value, submit?.disabled], name).toEqual(["", true]);
        await enter(field, text.slice(0, 1));
        // Half an exponent is no number: a browser gives an empty value for it, and must be left the text.
        await enter(field, text.slice(0, 2));
        expect([field.value, submit?.disabled], name).toEqual(["", true]);
        await enter(field, text);
        expect([field.value, settings()[key], submit?.disabled], name).toEqual([text, number, false]);
        // What a project or another control sets takes the place of the typed text.
        await act(async () => { useStudioStore.getState().setTrainingConfig(key, 7); });
        expect(field.value, name).toBe("7");
      }
    } finally {
      await act(async () => { root.unmount(); });
    }
  });
});

describe("conversion route", () => {
  it("moves off an event dataset, hides cell settings and offers the accuracy-drop criterion", async () => {
    const host = document.createElement("div");
    const root = createRoot(host);
    try {
      await act(async () => { root.render(<Harness />); });
      const submit = host.querySelector<HTMLButtonElement>("button:last-child");
      await enter(control(host, "Dataset"), "shd");
      expect(submit?.disabled).toBe(true);
      await enter(control(host, "Model"), "qcfs_conversion");
      const state = useStudioStore.getState().trainingConfig;
      expect(state.model_kind).toBe("qcfs_conversion");
      expect(state.dataset).toBe("synthetic");
      expect(state.event_data).toBeUndefined();
      expect(submit?.disabled).toBe(false);
      expect([...(control(host, "Dataset") as HTMLSelectElement).options].map((option) => option.value))
        .toEqual(["synthetic", "mnist"]);
      expect(() => control(host, "Surrogate")).toThrow("Control Surrogate missing");
      expect(host.textContent).toContain("converts it to an");
      const declare = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')]
        .find((box) => box.parentElement?.textContent.includes("Judge this run"));
      await act(async () => { declare?.click(); });
      await enter(control(host, "Metric"), "conversion_accuracy_drop");
      await enter(control(host, "Threshold"), "0.05");
      expect(submit?.disabled).toBe(false);
      await enter(control(host, "Timesteps"), String(2 ** 32));
      expect(submit?.disabled).toBe(true);
      expect(host.textContent).toContain("timestep budget is at most");
      await enter(control(host, "Timesteps"), "8");
      expect([...(control(host, "Target") as HTMLSelectElement).options].map((option) => option.textContent))
        .toEqual(["No target calibration", "loihi2 (Q11.12)"]);
      await enter(control(host, "Target"), "loihi2");
      expect(useStudioStore.getState().trainingConfig.target_profile).toBe("loihi2");
      await enter(control(host, "Target"), "");
      expect(useStudioStore.getState().trainingConfig.target_profile).toBeUndefined();
      await act(async () => { useStudioStore.getState().setTrainingConfig("target_profile", "ecp5"); });
      expect((control(host, "Target") as HTMLSelectElement).value).toBe("ecp5");
      await enter(control(host, "Model"), "spiking");
      expect(() => control(host, "Target")).toThrow("Control Target missing");
      expect(useStudioStore.getState().trainingConfig.model_kind).toBeUndefined();
      expect(control(host, "Surrogate")).toBeDefined();
      expect(submit?.disabled).toBe(true);
      expect(host.querySelector('[role="alert"]')?.textContent)
        .toBe("The accuracy-drop criterion judges a conversion run only.");
      await enter(control(host, "Model"), "qcfs_conversion");
      await enter(control(host, "Dataset"), "mnist");
      expect(useStudioStore.getState().trainingConfig.dataset).toBe("mnist");
      await enter(control(host, "Model"), "qcfs_conversion");
      expect(useStudioStore.getState().trainingConfig.dataset).toBe("mnist");
    } finally {
      await act(async () => { root.unmount(); });
    }
  });
});

describe("preregistered acceptance criterion", () => {
  it("declares, edits, refuses an unjudgeable bound and withdraws the criterion through the form", async () => {
    const host = document.createElement("div");
    const root = createRoot(host);
    try {
      await act(async () => { root.render(<Harness />); });
      const submit = host.querySelector<HTMLButtonElement>("button:last-child");
      const declare = [...host.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')]
        .find((box) => box.parentElement?.textContent.includes("Judge this run"));
      expect(declare).toBeDefined();
      expect(declare?.closest("fieldset")?.querySelector("legend")?.textContent).toBe("Preregistered acceptance criterion");
      await act(async () => { declare?.click(); });
      expect(useStudioStore.getState().trainingConfig.preregistration).toEqual({
        metric: "val_accuracy", threshold: 0.5, rationale: "",
      });
      // The accuracy drop judges a conversion, which this run is not.
      expect([...(control(host, "Metric") as HTMLSelectElement).options].map((option) => option.value)).toEqual(["val_accuracy", "val_loss"]);
      expect((control(host, "Rationale") as HTMLTextAreaElement).maxLength).toBe(PREREGISTRATION_RATIONALE_MAX);
      expect(submit?.disabled).toBe(false);
      await enter(control(host, "Threshold"), "2");
      expect(submit?.disabled).toBe(true);
      expect(host.querySelector('[role="alert"]')?.textContent).toBe("An accuracy threshold lies between 0 and 1.");
      await enter(control(host, "Metric"), "val_loss");
      expect(control(host, "Threshold").value).toBe("2");
      expect(submit?.disabled).toBe(false);
      expect(host.querySelector('[role="alert"]')).toBeNull();
      await enter(control(host, "Threshold"), "");
      expect(submit?.disabled).toBe(true);
      expect(host.querySelector('[role="alert"]')?.textContent).toBe("A loss threshold is a finite number at or above 0.");
      expect(control(host, "Threshold").value).toBe("");
      await enter(control(host, "Threshold"), "8e-1");
      expect([control(host, "Threshold").value, useStudioStore.getState().trainingConfig.preregistration?.threshold]).toEqual(["8e-1", 0.8]);
      await enter(control(host, "Rationale"), "loss below 0.8 after one epoch");
      expect(useStudioStore.getState().trainingConfig.preregistration).toEqual({
        metric: "val_loss", threshold: 0.8, rationale: "loss below 0.8 after one epoch",
      });
      // Another bound leaves the reason that was written.
      await enter(control(host, "Threshold"), "0.9");
      expect(useStudioStore.getState().trainingConfig.preregistration).toEqual({
        metric: "val_loss", threshold: 0.9, rationale: "loss below 0.8 after one epoch",
      });
      expect(submit?.disabled).toBe(false);
      await act(async () => { declare?.click(); });
      expect(useStudioStore.getState().trainingConfig.preregistration).toBeUndefined();
      expect(control(host, "Dataset")).toBeDefined();
      expect(() => control(host, "Metric")).toThrow("Control Metric missing");
    } finally {
      await act(async () => { root.unmount(); });
    }
  });
});

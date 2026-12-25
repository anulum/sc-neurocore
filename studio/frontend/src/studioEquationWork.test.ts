// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Tests of the equations of an experiment and of when a reader's own stand unsaved

import { describe, expect, it } from "vitest";

import { defaultEquationIrConfiguration, readEquationIrConfiguration } from "./equationIrConfig";
import { freshEquationWork, settledEquationsState, studioEquationsUnsaved, studioEquationWork } from "./studioEquationWork";

const units = defaultEquationIrConfiguration();
units.model.units = "strict";

describe("the equations on the page", () => {
  it("are taken out of a wider source with what belongs to them, and with nothing else", () => {
    const work = freshEquationWork();
    expect(studioEquationWork({ ...work, ...{ dt: 0.5, sourceMode: "ode" } })).toEqual(work);
  });

  it("are none of the reader's own as they come, nor as a copy that was stored and read again", () => {
    const page = settledEquationsState(freshEquationWork());
    expect(studioEquationsUnsaved(page)).toBe(false);
    const read = { ...structuredClone(studioEquationWork(page)), equationIrConfig: readEquationIrConfiguration(page.equationIrConfig) };
    expect(studioEquationsUnsaved({ ...read, settledEquations: page.settledEquations })).toBe(false);
  });

  it.each([
    ["an equation", { equations: ["dv/dt = I"] }],
    ["the threshold", { threshold: "v > -49" }],
    ["the reset", { reset: "" }],
    ["a parameter", { odeParams: { E_L: -65, tau_m: 21, C: 10 } }],
    ["an initial value", { odeInit: { v: -64 } }],
    ["a setting of the compiler", { equationIrConfig: units }],
  ])("stand unsaved while %s differs, until it is taken back or saved", (_, edit) => {
    const page = settledEquationsState(freshEquationWork());
    const edited = { ...page, ...edit };
    expect(studioEquationsUnsaved(edited)).toBe(true);
    expect(studioEquationsUnsaved({ ...edited, ...freshEquationWork() })).toBe(false);
    expect(studioEquationsUnsaved({ ...edited, ...settledEquationsState(edited) })).toBe(false);
  });
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — The equations of an experiment, those of a fresh page, and whether a reader's own stand unsaved

import type { StudioProjectSnapshotInput } from "./studioProjectState";
import { defaultEquationIrConfiguration } from "./equationIrConfig";

/** The equations of an experiment with all that belongs to them alone. */
export type StudioEquationWork = Pick<StudioProjectSnapshotInput,
  "equations" | "threshold" | "reset" | "detection" | "odeParams" | "odeInit" | "equationIrConfig">;

/** What the page holds to tell a reader's own unsaved equations from all others. */
export interface StudioSettledEquations {
  /** The equations as they came to the page or were saved last. */
  settledEquations: StudioEquationWork;
}

/**
 * Take the equations out of a wider source.
 *
 * @param source - The store, or a stored workspace.
 * @returns The equations with what belongs to them, by reference.
 */
export function studioEquationWork(source: StudioEquationWork): StudioEquationWork {
  const { equations, threshold, reset, detection, odeParams, odeInit, equationIrConfig } = source;
  return { equations, threshold, reset, detection, odeParams, odeInit, equationIrConfig };
}

/**
 * Give the equations a fresh page begins with.
 *
 * It is a small high-resistance cell: tau_m 20 ms, C 10 pF (R = 2 GΩ), I in pA. Its rheobase is 7.5 pA, and the
 * Studio's default of 10 pA fires it at about 36 Hz.
 *
 * @returns The equations.
 */
export function freshEquationWork(): StudioEquationWork {
  return {
    equations: ["dv/dt = -(v - E_L) / tau_m + I / C"], threshold: "v > -50", reset: "v = -65",
    detection: "level",
    odeParams: { E_L: -65, tau_m: 20, C: 10 }, odeInit: { v: -65 }, equationIrConfig: defaultEquationIrConfiguration(),
  };
}

/**
 * Put equations on the page that no reader has to save: they stand in the library, in a project or in a session.
 *
 * @param source - The equations.
 * @returns The patch.
 */
export function settledEquationsState(source: StudioEquationWork): StudioEquationWork & StudioSettledEquations {
  const work = studioEquationWork(source);
  return { ...work, settledEquations: work };
}

/**
 * Whether the reader's own equations stand on the page and nowhere else. An edit that was taken back is none.
 *
 * @param page - The equations on the page and those they are held against.
 * @returns Whether something of them differs, compared as it would be stored.
 */
export function studioEquationsUnsaved(page: StudioEquationWork & StudioSettledEquations): boolean {
  return JSON.stringify(studioEquationWork(page)) !== JSON.stringify(studioEquationWork(page.settledEquations));
}

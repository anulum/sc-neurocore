// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — carries a typed equation text into the store and remembers what it was handed over as

import type { StudioState } from "./stores/studioTypes";
import { type EventDetection, readEquationText } from "./studioEquationText";

/** The last text a person typed, and what the store holds since. */
export interface TypedEquations {
  text: string;
  /** The store's own list of the lines, or null while they are being handed over. */
  equations: readonly string[] | null;
  threshold: string;
  reset: string;
  detection: EventDetection;
}

/**
 * Carry an edited text into the store, and remember it as the text on view.
 *
 * It is remembered before the store changes, so that whoever draws the page
 * in between already finds it. A rule the text does not state stays as it is.
 *
 * @param typed - Where the typed text is remembered.
 * @param value - The editor's contents, absent while it is loading.
 * @param get - Reads the store.
 */
export function carryTypedEquations(
  typed: { current: TypedEquations | null }, value: string | undefined, get: () => StudioState,
): void {
  if (value === undefined) return;
  const read = readEquationText(value), before = get();
  const next = {
    text: value, threshold: read.threshold ?? before.threshold, reset: read.reset ?? before.reset,
    detection: read.detection ?? before.detection,
  };
  typed.current = { ...next, equations: null };
  before.setEquations(read.equations);
  before.setThreshold(next.threshold);
  before.setReset(next.reset);
  before.setDetection(next.detection);
  typed.current = { ...next, equations: get().equations };
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — short model labels that never make two models look alike

/**
 * Short labels for catalogue class names.
 *
 * Lists drop the `Neuron` or `Model` suffix to save width. Two models
 * differing only in that suffix, `AstrocyteModel` and `AstrocyteNeuron`,
 * then both read "Astrocyte" and could not be told apart; the library also
 * removed the first "Neuron" or "Model" anywhere in a name, not only at its
 * end. A label is shortened only where the short form is unique.
 */

const SUFFIX = /(?:Neuron|Model)$/;

/**
 * Map every name to the label a list shows for it.
 *
 * @param names - Every class name the list can show, so a label is unique
 *   across the whole catalogue rather than within one filtered view.
 * @returns The label for each name: the name without a trailing `Neuron` or
 *   `Model`, or the full name if shortening would leave an empty label,
 *   repeat a short label or match a name another model must keep in full.
 */
export function shortModelLabels(names: readonly string[]): Map<string, string> {
  const labels = new Map<string, string>();
  const firstOwner = new Map<string, string>();
  const keepFull = new Set<string>();
  for (const name of new Set(names)) {
    const proposed = name.replace(SUFFIX, "") || name;
    labels.set(name, proposed);
    const owner = firstOwner.get(proposed);
    if (owner === undefined) {
      firstOwner.set(proposed, name);
    } else {
      keepFull.add(owner);
      keepFull.add(name);
    }
  }

  // A full name can itself be another model's proposed label. The set also
  // visits names added during the walk, once each, even for long chains.
  for (const name of keepFull) {
    labels.set(name, name);
    const owner = firstOwner.get(name);
    if (owner !== undefined) keepFull.add(owner);
  }
  return labels;
}

/**
 * Look up the label a list shows in one of its rows.
 *
 * A list that takes its labels and its rows from the same names finds a label
 * for every row. The full name stands in for one that is missing, so that no
 * row is ever empty.
 *
 * @param labels - The labels made by {@link shortModelLabels}.
 * @param name - The class name of the row's model.
 * @returns The label, or the full name when the labels hold none for it.
 */
export function modelLabel(labels: ReadonlyMap<string, string>, name: string): string {
  return labels.get(name) ?? name;
}

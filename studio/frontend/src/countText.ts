// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a count in words

/**
 * Write a count with the right form of its noun: "1 spike", "3 spikes".
 *
 * @param count - The count; the records of a file are counted in text, which holds any number exactly.
 * @param one - The noun for one.
 * @returns The count and the noun.
 */
export function countText(count: number | string, one: string): string {
  return `${String(count)} ${one}${String(count) === "1" ? "" : "s"}`;
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — reading a whole number that a reader has entered

/** What an entry says: a number, nothing, or something that is no number above zero. */
export type WholeNumberEntry = number | "empty" | "unusable";

const DECIMAL = /^\+?(?=\.?\d)(\d*)(?:\.(\d*))?(?:e([+-]?\d+))?$/i;

/**
 * Read a whole number above zero in any of its spellings, such as `8000`, `8e3` or `8000.0`.
 *
 * An entry counts only as the number it states: one that a computer would round to a whole number is refused.
 *
 * @param text - The entry as it stands in its field.
 * @returns The number, `empty` for a field without an entry, or `unusable`.
 */
export function wholeNumberEntry(text: string): WholeNumberEntry {
  const entry = text.trim();
  if (entry === "") return "empty";
  const [, whole = "", fraction = "", exponent = "0"] = DECIMAL.exec(entry) ?? [];
  const digits = whole + fraction;
  const point = Math.max(0, whole.length + Number(exponent));
  const value = Number(entry);
  return digits !== "" && /^0*$/.test(digits.slice(point)) && Number.isSafeInteger(value) && value > 0 ? value : "unusable";
}

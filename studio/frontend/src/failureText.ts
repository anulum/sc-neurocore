// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the text shown for a caught failure

/**
 * The text to show for a caught failure.
 *
 * JavaScript can throw or reject with any value, not only an Error. An Error
 * shows its message, without the internal name of its class; any other value
 * shows its string form. An Error without a message, and a value with no
 * string form, such as an object without a prototype, still get a sentence:
 * a failure is never shown as nothing, and describing one never throws inside
 * the handler that caught it.
 *
 * @param failure - What was thrown or rejected.
 * @returns The Error's message, the value's string form, or a fixed sentence.
 */
export function failureText(failure: unknown): string {
  const undescribed = "The failure has no printable description.";
  if (failure instanceof Error) return failure.message.length > 0 ? failure.message : undescribed;
  try {
    return String(failure);
  } catch {
    return undescribed;
  }
}

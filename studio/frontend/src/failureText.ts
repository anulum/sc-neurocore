// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the text shown for a caught failure

/**
 * Whether a text shows a reader anything: not only blanks, line breaks and invisible characters.
 *
 * @param text - The text.
 * @returns Whether it does.
 */
function visible(text: string): boolean {
  return /[^\s\p{Cc}\p{Cf}]/u.test(text);
}

/**
 * The text to show for a failed piece of work that has a sentence of its own.
 *
 * @param failure - What was thrown or rejected.
 * @param sentence - Names the work that failed, for a failure that says nothing itself.
 * @returns The Error's message as it stands, or the sentence for an Error without one and for any other value.
 */
export function errorText(failure: unknown, sentence: string): string {
  return failure instanceof Error && visible(failure.message) ? failure.message : sentence;
}

/**
 * The text to show for a caught failure.
 *
 * JavaScript can throw or reject with any value, not only an Error. An Error
 * shows its message, without the internal name of its class; any other value
 * shows its string form. A text that holds nothing to see (empty, or only
 * blanks, line breaks and invisible characters), and a value with no string
 * form, such as an object without a prototype, still get a sentence: a failure
 * is never shown as nothing, and describing one never throws inside the
 * handler that caught it.
 *
 * @param failure - What was thrown or rejected.
 * @returns The Error's message or the value's string form as it stands, or a fixed sentence.
 */
export function failureText(failure: unknown): string {
  const undescribed = "The failure has no printable description.";
  try {
    const text = failure instanceof Error ? failure.message : String(failure);
    return visible(text) ? text : undescribed;
  } catch {
    return undescribed;
  }
}

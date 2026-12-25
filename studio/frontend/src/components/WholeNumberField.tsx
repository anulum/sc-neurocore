// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a field for a whole number that says when its entry is none

import { useId } from "react";
import { wholeNumberEntry } from "../wholeNumberEntry";

/** One whole number a reader enters. */
interface WholeNumberFieldProps {
  /** The name of the field. */
  label: string;
  /** Its entry, as typed. */
  text: string;
  /** Whether the field may stay empty. */
  optional?: boolean;
  /** Called with the entry on every change. */
  onText: (text: string) => void;
}

/**
 * Show a whole number's field, and beside it why its entry cannot be used.
 *
 * A number field of the browser gives an empty value for an entry that it cannot read, which would look like
 * no entry at all. This one keeps the text, so that the two stay apart.
 *
 * @param props - The field's name, its entry, whether it may stay empty, and who hears of a change.
 * @returns The labelled field with its message.
 */
export default function WholeNumberField({ label, text, optional = false, onText }: WholeNumberFieldProps) {
  const message = useId();
  const unusable = wholeNumberEntry(text) === "unusable";
  return <>
    <label>{label} <input type="text" inputMode="numeric" value={text} aria-invalid={unusable}
      aria-describedby={unusable ? message : undefined} onChange={(event) => { onText(event.target.value); }} /></label>
    {unusable && <p id={message} role="alert">
      {label}: enter a whole number above zero{optional ? ", or leave the field empty" : ""}.
    </p>}
  </>;
}

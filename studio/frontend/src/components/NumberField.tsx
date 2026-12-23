// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — a field for one number of a setting

import { useState, type ComponentProps } from "react";

/** One number of a setting, and what the setting holds while the field has none. */
interface NumberFieldProps extends Omit<ComponentProps<"input">, "onChange" | "type" | "value"> {
  /** The number the setting holds. */
  value: number;
  /** What the setting holds while the field is empty or its text is not a number yet. */
  without: number;
  /** Called with the number typed, or with `without`. */
  onChange: (value: number) => void;
}

/**
 * Write a number as a field shows it.
 *
 * @param value - The number; not-a-number stands for a setting without one.
 * @returns Its text, empty where there is no number.
 */
const numberText = (value: number) => Number.isNaN(value) ? "" : String(value);

/**
 * A field for a number, which can be typed key by key.
 *
 * On its way to `1e-3` a field holds `1e`, which is no number. Whatever is
 * written back into the field at that moment replaces the text under the hands
 * that type it, and the rest of the keys make another number. The field
 * therefore shows its own text for as long as the setting holds the number
 * that text stands for, and the setting's number once another one was set.
 *
 * @param props - The number, what stands for none, the change handler, and what an input takes besides.
 * @returns The field.
 */
export default function NumberField({ value, without, onChange, ...input }: NumberFieldProps) {
  const [typed, setTyped] = useState({ text: numberText(value), value });
  return <input {...input} type="number" value={typed.value === value ? typed.text : numberText(value)}
    onChange={(event) => {
      const text = event.target.value;
      const next = text === "" ? without : Number(text);
      setTyped({ text, value: next });
      onChange(next);
    }} />;
}

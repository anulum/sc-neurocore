// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — the text typed into the fields of a network editor

import { useEffect, useState } from "react";

/** What was typed into a field, and what the network holds for it. */
export interface FieldDraft {
  /** The text as typed: half a number, or a number written in another way than the network gives it back. */
  text: string;
  /** Why the text is no value, or `null` when the network took it. */
  reason: string | null;
  /** The value the network has for the field with this text in it. */
  value: string | undefined;
}

/** The drafts of one editor. */
export interface FieldDrafts {
  /**
   * The draft of a field, or `undefined` when the field shows the network's own value.
   *
   * @param field - The field.
   * @param value - What the network holds for it now.
   */
  draftOf: (field: string, value: string) => FieldDraft | undefined;
  /**
   * Keep what was typed into a field.
   *
   * @param field - The field.
   * @param draft - Its text, and what came of it.
   */
  keep: (field: string, draft: FieldDraft) => void;
}

/**
 * Keep the text typed into the fields of one population or projection.
 *
 * A field shows the reader's own text, so that nobody loses half a number
 * under their hands. It does so only while the network holds the value that
 * text belongs to. Once another edit gives the field another value, the field
 * shows that one, because that is what runs.
 *
 * @param subject - What the fields belong to. Another subject starts without drafts.
 * @returns How to read a draft and how to keep one.
 */
export function useFieldDrafts(subject: string): FieldDrafts {
  const [drafts, setDrafts] = useState<Record<string, FieldDraft>>({});
  useEffect(() => { setDrafts({}); }, [subject]);
  return {
    draftOf: (field, value) => drafts[field]?.value === value ? drafts[field] : undefined,
    keep: (field, draft) => { setDrafts((current) => ({ ...current, [field]: draft })); },
  };
}
